"""B0 recipe re-trained on Key's 5 folds, so segmentation and V6 hold out the same patients.

python seg_folds.py prep                 copy T1+T2 .mha (all 210 patients) to local disk + B0 preprocessing cache
python seg_folds.py smoke                1 epoch on fold 1 (timing only; deleted afterwards)
python seg_folds.py train <k> <epochs>   train fold k (1..5) with B0's train() unchanged
python seg_folds.py predict <k>          last-epoch model -> SPIDER-format masks for fold k's validation + test T2 scans

Rules fixed before results:
  * recipe = B0 config (seed 0, same loss/optimizer/patch/augmentation); only the training patients change.
  * training series = T1 + T2 (no SPACE) of fold k's "training" patients, exactly as B0 used T1 + T2.
  * the model used is the LAST epoch (last.pt), never best.pt: the validation Dice printed during training
    (5 validation T2 scans, every 5 epochs) is for monitoring only.
  * fold k predicts its own validation patients (dev) and all 19 test patients (paired with V6 fold k).
"""
import json, shutil, sys, time
from pathlib import Path

import numpy as np, pandas as pd, SimpleITK as sitk, torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from spineseg.train import B0, train, predict_volume          # noqa: E402
from spineseg.data import preprocess_series, load_cached, read_lps, from_array   # noqa: E402
from spineseg.predict import to_original_grid, spacing_lsp     # noqa: E402
from spineseg.instances import cc_instances                    # noqa: E402
from spineseg.model import UNet2D                              # noqa: E402

DRIVE = Path(r"G:\.shortcut-targets-by-id\1w14HarmQjWlyXbriE_ek9fn1iQ6zUGsL\COMVI_Project")
RAW = DRIVE / "shared_data" / "raw" / "Spider_Dataset"
OUT = Path(__import__("os").environ.get("E2E_OUT", r"D:\spine-runs\e2e_b0_v6"))   # E2E_OUT: run in another root
# E2E_SEG_CKPT=best: predict with best.pt (validation-Dice checkpoint, as the team's nnU-Net and RF-DETR do)
SEG_CKPT = __import__("os").environ.get("E2E_SEG_CKPT", "last")
# E2E_SEG_SEQS=t2: train on T2 series only (as the team's nnU-Net and RF-DETR); default T1+T2 (B0 recipe)
TRAIN_SEQS = tuple(__import__("os").environ.get("E2E_SEG_SEQS", "t1,t2").split(","))
FOLDS = ["1_fold", "2_fold", "3_fold", "4_fold", "5_fold"]


def folds():
    k = pd.read_csv(DRIVE / "workspaces" / "phai" / "Classifier" / "merged_5fold.csv")   # moved by Phai, Dec 2026
    k["p"] = k.Patient.astype(int)
    return k


def have(seq):
    return {int(f.name.split("_")[0]) for f in (OUT / "raw" / "images").glob(f"*_{seq}.mha")}


def series_for(pts, seqs=("t1", "t2")):
    return [f"{p}_{s}" for p in sorted(pts) for s in seqs if p in have(s)]


def step_prep():
    k = folds()
    for kind in ["images", "masks"]:
        (OUT / "raw" / kind).mkdir(parents=True, exist_ok=True)
        for p in k.p:
            for s in ["t1", "t2"]:
                src, dst = RAW / kind / kind / f"{p}_{s}.mha", OUT / "raw" / kind / f"{p}_{s}.mha"
                if src.exists() and not dst.exists():
                    shutil.copy(src, dst)
    ser = series_for(k.p)
    for i, s in enumerate(ser):
        preprocess_series(s, OUT / "raw", OUT / "b0_cache")
        if i % 50 == 0:
            print(i, "/", len(ser), flush=True)
    print(len(ser), "series cached")


def fold_sets(kk):
    k = folds(); f = FOLDS[kk - 1]
    return set(k.p[k[f] == "training"]), set(k.p[k[f] == "validation"]), set(k.p[k[f] == "test"])


def step_train(kk, epochs, run_dir=None, smoke=False):
    tr, va, te = fold_sets(kk)
    assert not (tr & va) and not (tr & te) and not (va & te)
    cfg = dict(B0, run_name=f"SEG_fold{kk}", epochs=int(epochs), val_select=5)
    run_dir = Path(run_dir or OUT / "seg" / f"fold_{kk}")
    t0 = time.time()
    tr_ser = series_for(tr, TRAIN_SEQS)
    train(cfg, tr_ser, series_for(va, ("t2",)), run_dir, OUT / "b0_cache")
    print(f"fold {kk}: {len(tr_ser)} training series ({'+'.join(TRAIN_SEQS)}), {time.time() - t0:.0f} s", flush=True)


def step_predict(kk):
    _, va, te = fold_sets(kk)
    dev = torch.device("cuda")
    cfg = json.loads((OUT / "seg" / f"fold_{kk}" / "config.json").read_text())
    model = UNet2D(base=cfg["base_ch"], levels=cfg["levels"]).to(dev)
    st = torch.load(OUT / "seg" / f"fold_{kk}" / "last.pt", map_location=dev, weights_only=False)
    assert st["epoch"] == cfg["epochs"] - 1, "training not finished"
    if SEG_CKPT == "best":
        model.load_state_dict(torch.load(OUT / "seg" / f"fold_{kk}" / "best.pt", map_location=dev, weights_only=False))
        print(f"fold {kk}: best.pt", flush=True)
    else:
        model.load_state_dict(st["model"])
    for part, pts in [("dev", va), (f"test_fold{kk}", te)]:
        od = OUT / "pred_masks_5fold" / part; od.mkdir(parents=True, exist_ok=True)
        for s in series_for(pts, ("t2",)):
            image, _, d = load_cached(s, OUT / "b0_cache")
            ref_img = read_lps(OUT / "raw" / "masks" / f"{s}.mha")            # geometry only
            sem = to_original_grid(predict_volume(model, image, dev), d, ref_img)
            inst = cc_instances(sem, spacing_lsp(ref_img), attach="level")
            sitk.WriteImage(from_array(inst.astype(np.int16), ref_img), str(od / f"{s}.mha"), True)
    print(f"fold {kk}: predicted {len(series_for(va, ('t2',)))} dev + {len(series_for(te, ('t2',)))} test scans")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep":
        step_prep()
    elif a[0] == "smoke":
        step_train(1, 1, OUT / "seg_smoke", smoke=True)
    elif a[0] == "train":
        step_train(int(a[1]), int(a[2]))
    elif a[0] == "predict":
        step_predict(int(a[1]))
