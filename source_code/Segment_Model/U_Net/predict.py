"""Inference on the resampled grid, mapping back to the original grid, instance extraction, evaluation."""
import csv, datetime, json
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

from . import config as C
from .data import load_cached, read_lps, resampled_reference, to_array, from_array, series_table
from .instances import cc_instances
from .metrics import evaluate_series
from .model import UNet2D
from .train import predict_volume


def spacing_lsp(img):
    """sitk spacing is (x=L, y=P, z=S); our arrays are (L, S, P)."""
    sx, sy, sz = img.GetSpacing()
    return (sx, sz, sy)


def to_original_grid(probs, d, ref_img):
    """Resample class probabilities (C, L, S, P) from the cached grid onto the original grid, then argmax."""
    like = resampled_reference(d)
    out = []
    for c in range(probs.shape[0]):
        src = from_array(probs[c].astype(np.float32), like)
        out.append(to_array(sitk.Resample(src, ref_img, sitk.Transform(), sitk.sitkLinear, 0.0)))
    return np.stack(out).argmax(0).astype(np.uint8)


def load_model(run_dir, cfg=None, device=None):
    run_dir = Path(run_dir)
    cfg = cfg or json.loads((run_dir / "config.json").read_text())
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = UNet2D(base=cfg["base_ch"], levels=cfg["levels"]).to(device)
    m.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    return m, device


def _majority(vals):
    v = vals[vals > 0]
    return int(np.bincount(v).argmax()) if len(v) else 0


def _attachment_rows(log, ref, pred, series):
    """One row per re-attached fragment: the reference structure it lies in (ref_label, 0 = background) and the
    reference structure of the vertebra it joined (target_ref_label). wrong_target = it joined a different
    vertebra. Reporting only; the extraction never sees the reference."""
    rows, flat, pflat = [], ref.ravel(), pred.ravel()
    for e in log:
        target_ref = _majority(flat[pflat == e["pred_id"]]) if e["pred_id"] else 0
        r = flat[e["vox"]]
        lab = int(np.bincount(r[r > 0]).argmax()) if (r > 0).any() else 0
        rows.append({"series": series, "kind": e["kind"], "pred_id": e["pred_id"], "mm3": e["mm3"],
                     "dist_mm": e["dist_mm"], "ref_label": lab,                       # 0 = background (spurious)
                     "ref_frac": float((r == lab).mean()) if lab else float((r == 0).mean()),
                     "target_ref_label": target_ref, "wrong_target": bool(lab and lab != target_ref)})
    return rows


def _extract_and_score(sem, ref_img, s, meta, min_mm3, attach):
    sp = spacing_lsp(ref_img)
    ref = to_array(ref_img).astype(np.int16)
    log = []
    pred = cc_instances(sem, sp, min_mm3, attach=attach, log=log)
    df, ser = evaluate_series(ref, pred, sp, s, int(meta.loc[s, "patient"]), meta.loc[s, "sequence"])
    att = _attachment_rows(log, ref, pred, s)
    ser["n_attached"] = len(att)
    ser["n_attached_spurious"] = sum(a["ref_label"] == 0 for a in att)
    ser["n_attached_wrong"] = sum(a["wrong_target"] for a in att)
    return pred, df, ser, att


def _write(run_dir, tag, inst_rows, ser_rows, att_rows):
    inst, ser = pd.concat(inst_rows, ignore_index=True), pd.DataFrame(ser_rows)
    inst.to_csv(run_dir / f"instances_{tag}.csv", index=False)
    ser.to_csv(run_dir / f"series_{tag}.csv", index=False)
    pd.DataFrame(att_rows, columns=["series", "kind", "pred_id", "mm3", "dist_mm", "ref_label", "ref_frac",
                                    "target_ref_label", "wrong_target"]
                 ).to_csv(run_dir / f"attachments_{tag}.csv", index=False)
    return inst, ser


def evaluate_run(run_dir, series_list, part, raw_dir=None, cache_dir=None, min_mm3=None, save_pred=True,
                 attach="level", log=print):
    """Predict + evaluate a list of series. Writes instances_<part>.csv, series_<part>.csv and
    attachments_<part>.csv (fragments the extraction re-attached) into run_dir."""
    run_dir, raw_dir = Path(run_dir), Path(raw_dir or C.RAW_DIR)
    model, device = load_model(run_dir)
    meta = series_table(raw_dir).set_index("series")
    inst_rows, ser_rows, att_rows = [], [], []
    pred_dir = run_dir / f"pred_{part}"; pred_dir.mkdir(exist_ok=True)
    for k, s in enumerate(series_list):
        image, _, d = load_cached(s, cache_dir)
        ref_img = read_lps(raw_dir / "masks" / f"{s}.mha")
        sem = to_original_grid(predict_volume(model, image, device), d, ref_img)
        pred, df, ser, att = _extract_and_score(sem, ref_img, s, meta, min_mm3, attach)
        if save_pred:
            np.savez_compressed(pred_dir / f"{s}.npz", sem=sem, inst=pred)
        inst_rows.append(df); ser_rows.append(ser); att_rows += att
        counts = {f"{c}/{o}": int(n) for (c, o), n in df.groupby(["cls", "outcome"]).size().items()}
        log(f"[{k + 1}/{len(series_list)}] {s}: {counts}, attached {len(att)}")
    return _write(run_dir, part, inst_rows, ser_rows, att_rows)


def reextract_run(run_dir, part, attach=False, raw_dir=None, min_mm3=None, log=print):
    """Sensitivity check: re-run extraction + evaluation on the saved semantic predictions (pred_<part>/*.npz,
    no GPU needed) with a different extraction setting. Writes *_<part>_noattach.csv (or _nearest, _level)."""
    run_dir, raw_dir = Path(run_dir), Path(raw_dir or C.RAW_DIR)
    meta = series_table(raw_dir).set_index("series")
    tag = f"{part}_{attach or 'noattach'}"
    inst_rows, ser_rows, att_rows = [], [], []
    files = sorted((run_dir / f"pred_{part}").glob("*.npz"))
    for k, f in enumerate(files):
        s = f.stem
        sem = np.load(f)["sem"]
        _, df, ser, att = _extract_and_score(sem, read_lps(raw_dir / "masks" / f"{s}.mha"), s, meta, min_mm3, attach)
        inst_rows.append(df); ser_rows.append(ser); att_rows += att
        log(f"[{k + 1}/{len(files)}] {s}")
    return _write(run_dir, tag, inst_rows, ser_rows, att_rows)


def log_experiment(notebook, parameters, metric_name, metric_value, notes=""):
    """Append one row to the team's root experiments_log.csv (the only file outside workspaces/karn we write)."""
    if C.EXPERIMENTS_LOG is None or not C.EXPERIMENTS_LOG.exists():
        print("experiments_log.csv not found; skipped"); return
    with open(C.EXPERIMENTS_LOG, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.datetime.now().isoformat(timespec="seconds"), C.MEMBER, "Claude Code",
                                notebook, json.dumps(parameters), metric_name, metric_value, notes])
