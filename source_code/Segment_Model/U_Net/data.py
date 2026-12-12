"""SPIDER data: fetching, patient-level split, preprocessing, and the grading tables (EXPERIMENTS.md sections 1-2).

Array convention everywhere: volumes are oriented to LPS and stored as (L, S, P) =
(sagittal slice index, superior axis, posterior axis). Index along S increases towards the head,
so "bottom-up" means increasing S.
"""
import json, shutil, urllib.request, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from . import config as C


# ---------------------------------------------------------------- fetching
def _download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print("downloading", url)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    tmp.rename(dest)


def fetch_raw():
    """Make RAW_DIR/{images,masks}/*.mha and the two CSVs available on fast local disk.

    Looks for the Zenodo files in shared_data/raw/SPIDER, then in our workspace copy; downloads them into the
    workspace copy (never into shared_data, which is read-only for us) only if neither has them.
    """
    src = next((d for d in C.RAW_ZIP_DIRS if all((d / f).exists() for f in C.ZENODO_FILES)), None)
    if src is None:
        src = C.RAW_ZIP_DIRS[-1]
        for f in C.ZENODO_FILES:
            if not (src / f).exists():
                _download(C.ZENODO + f, src / f)
    print("raw SPIDER files from", src)
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for f in ["overview.csv", "radiological_gradings.csv"]:
        shutil.copy(src / f, C.RAW_DIR / f)
    for kind in ["images", "masks"]:
        out = C.RAW_DIR / kind
        if out.exists() and any(out.glob("*.mha")):
            continue
        local_zip = C.LOCAL / f"{kind}.zip"
        if not local_zip.exists():
            print("copying", kind, "zip to local disk")
            shutil.copy(src / f"{kind}.zip", local_zip)
        tmp = C.LOCAL / f"_{kind}_unzip"
        with zipfile.ZipFile(local_zip) as z:
            z.extractall(tmp)
        out.mkdir(parents=True, exist_ok=True)
        for p in tmp.rglob("*.mha"):          # zips may nest a folder level; flatten
            shutil.move(str(p), out / p.name)
        shutil.rmtree(tmp)
        local_zip.unlink()
    print({k: len(list((C.RAW_DIR / k).glob("*.mha"))) for k in ["images", "masks"]}, "series on local disk")


# ---------------------------------------------------------------- series table and split
def series_table(raw_dir=None):
    raw_dir = Path(raw_dir or C.RAW_DIR)
    o = pd.read_csv(raw_dir / "overview.csv")
    t = pd.DataFrame({"series": o.new_file_name, "subset": o.subset})
    t["patient"] = t.series.str.split("_").str[0].astype(int)
    t["sequence"] = t.series.str.split("_", n=1).str[1]
    if not C.USE_SPACE:
        t = t[t.sequence != "t2_SPACE"]
    return t.reset_index(drop=True)


def make_split(raw_dir=None, path=None):
    """Patient-level split, created once. An existing split file is never overwritten."""
    path = Path(path or C.SPLIT_FILE)
    if path.exists():
        return json.loads(path.read_text())
    t = series_table(raw_dir)
    train_pat = sorted(t[t.subset == "training"].patient.unique().tolist())
    test_pat = sorted(t[t.subset == "validation"].patient.unique().tolist())
    rng = np.random.default_rng(C.SPLIT_SEED)
    val_pat = sorted(rng.choice(train_pat, size=round(C.VAL_FRACTION * len(train_pat)), replace=False).tolist())
    split = {"train": [p for p in train_pat if p not in val_pat], "val": val_pat, "test": test_pat,
             "rule": f"patient-level; val = {C.VAL_FRACTION:.0%} of SPIDER training patients (seed {C.SPLIT_SEED}); "
                     "test = SPIDER released validation set; T2 SPACE excluded"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1))
    return split


def split_series(split, part, raw_dir=None):
    t = series_table(raw_dir)
    return t[t.patient.isin(split[part])].series.tolist()


# ---------------------------------------------------------------- reading and preprocessing
def read_lps(path):
    """Read a .mha and reorient to LPS (a pure axis permutation/flip, no interpolation)."""
    return sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")


def to_array(img):
    """sitk image (LPS) -> numpy (L, S, P)."""
    return sitk.GetArrayFromImage(img).transpose(2, 0, 1)


def from_array(arr, like):
    """numpy (L, S, P) -> sitk image with the geometry of `like`."""
    img = sitk.GetImageFromArray(np.ascontiguousarray(arr.transpose(1, 2, 0)))
    img.CopyInformation(like)
    return img


def resample_inplane(img, interp, mm=C.INPLANE_MM, pixel_type=None):
    """Resample the P and S axes to `mm`; keep the slice (L) spacing and the origin/direction."""
    sx, sy, sz = img.GetSpacing()
    size = img.GetSize()
    new_sp = (sx, mm, mm)
    new_size = (size[0], max(1, round(size[1] * sy / mm)), max(1, round(size[2] * sz / mm)))
    f = sitk.ResampleImageFilter()
    f.SetOutputSpacing(new_sp); f.SetSize(new_size)
    f.SetOutputOrigin(img.GetOrigin()); f.SetOutputDirection(img.GetDirection())
    f.SetInterpolator(interp)
    f.SetOutputPixelType(pixel_type if pixel_type is not None else img.GetPixelID())
    return f.Execute(img)


def normalize(arr):
    lo, hi = np.percentile(arr, C.CLIP_PCT)
    a = np.clip(arr, lo, hi).astype(np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)


def semantic(inst):
    """SPIDER instance ids -> training classes. Partially visible vertebrae (101-199) count as vertebra."""
    s = np.zeros(inst.shape, np.uint8)
    s[(inst >= 1) & (inst < 100)] = C.VERT
    s[(inst > 100) & (inst < 200)] = C.VERT
    s[inst >= 200] = C.DISC
    s[inst == 100] = C.CANAL
    return s


def preprocess_series(series, raw_dir=None, cache_dir=None):
    raw_dir, cache_dir = Path(raw_dir or C.RAW_DIR), Path(cache_dir or C.CACHE_DIR)
    out = cache_dir / f"{series}.npz"
    if out.exists():
        return out
    img = read_lps(raw_dir / "images" / f"{series}.mha")
    msk = read_lps(raw_dir / "masks" / f"{series}.mha")
    img_r = resample_inplane(sitk.Cast(img, sitk.sitkFloat32), sitk.sitkLinear)
    msk_r = resample_inplane(sitk.Cast(msk, sitk.sitkInt16), sitk.sitkNearestNeighbor)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, image=normalize(to_array(img_r)).astype(np.float16),
                        label=semantic(to_array(msk_r)),
                        spacing=np.array(img_r.GetSpacing()), origin=np.array(img_r.GetOrigin()),
                        direction=np.array(img_r.GetDirection()))
    return out


def load_cached(series, cache_dir=None):
    d = np.load(Path(cache_dir or C.CACHE_DIR) / f"{series}.npz")
    return d["image"].astype(np.float32), d["label"], d


def resampled_reference(d):
    """Empty sitk image with the geometry of a cached (resampled) series, for mapping predictions back."""
    L, S, P = d["image"].shape                               # sitk size order is (x=L, y=P, z=S)
    img = sitk.Image([int(L), int(P), int(S)], sitk.sitkFloat32)
    img.SetSpacing(tuple(d["spacing"])); img.SetOrigin(tuple(d["origin"])); img.SetDirection(tuple(d["direction"]))
    return img


# ---------------------------------------------------------------- grading tables (EXPERIMENTS.md section 2)
def disc_table(raw_dir=None):
    """One row per graded disc: patient, disc_id (SPIDER mask id 200+k), and the radiologist's grades."""
    g = pd.read_csv(Path(raw_dir or C.RAW_DIR) / "radiological_gradings.csv")
    g = g[g["IVD label"] > 0].copy()                       # 'IVD label = 0' has no mask counterpart
    g = g.rename(columns={"Patient": "patient", "Pfirrman grade": "pfirrmann", "Disc narrowing": "narrowing",
                          "Modic": "modic", "UP endplate": "up_endplate", "LOW endplate": "low_endplate",
                          "Spondylolisthesis": "listhesis", "Disc herniation": "herniation", "Disc bulging": "bulging"})
    g["disc_id"] = 200 + g["IVD label"]
    g["pf_ge4"] = (g.pfirrmann >= 4).astype(int)
    g["endplate_disease"] = ((g.modic > 0) | (g.up_endplate > 0) | (g.low_endplate > 0)).astype(int)
    return g[["patient", "disc_id", "pfirrmann", "pf_ge4", "narrowing", "modic", "up_endplate", "low_endplate",
              "endplate_disease", "listhesis", "herniation", "bulging"]]


def vertebra_disease(discs, patient, k):
    """Vertebra k (bottom-up) touches discs 200+k (below) and 200+k+1 (above); use whichever are graded."""
    d = discs[(discs.patient == patient) & discs.disc_id.isin([200 + k, 201 + k])]
    if d.empty:
        return {"endplate_disease": np.nan, "adj_pf_ge4": np.nan, "n_adjacent_graded": 0}
    return {"endplate_disease": int(d.endplate_disease.max()), "adj_pf_ge4": int(d.pf_ge4.max()),
            "n_adjacent_graded": len(d)}
