"""Instance-level evaluation (EXPERIMENTS.md section 3). One function, used for every run.

Inputs are instance maps on the same (original, LPS-oriented) grid, shaped (L, S, P), with SPIDER ids:
vertebrae 1-99 (bottom-up), partially visible vertebrae 101-199 (ignored), canal 100, discs 200+.
"""
from collections import Counter

import numpy as np
import pandas as pd
from scipy import ndimage

from . import config as C

CLASSES = {"vertebra": (1, 99, 0), "disc": (201, 299, 200)}   # id range and offset (index = id - offset)


def _stats(ids_map, ids, spacing):
    """voxel count and centroid (mm, axes L,S,P) per id; works on labelled voxels only (fast)."""
    if len(ids) == 0:
        return np.zeros(0), np.zeros((0, 3))
    flat = np.flatnonzero(ids_map)
    k = np.searchsorted(ids, ids_map.ravel()[flat])
    n = np.bincount(k, minlength=len(ids)).astype(float)
    coords = np.unravel_index(flat, ids_map.shape)
    cent = np.stack([np.bincount(k, weights=c, minlength=len(ids)) for c in coords], 1) / np.maximum(n, 1)[:, None]
    return n, cent * np.asarray(spacing)


def evaluate_series(ref, pred, spacing, series="", patient=None, sequence=""):
    """Returns (per-instance DataFrame, per-series dict)."""
    rows, series_out = [], {"series": series, "patient": patient, "sequence": sequence}
    ignore = (ref > 100) & (ref < 200)
    for cname, (lo, hi, off) in CLASSES.items():
        r = np.where((ref >= lo) & (ref <= hi), ref, 0)
        p = np.where((pred >= lo) & (pred <= hi), pred, 0)
        rid, pid = np.unique(r[r > 0]), np.unique(p[p > 0])
        n_r, c_r = _stats(r, rid, spacing)
        n_p, c_p = _stats(p, pid, spacing)
        # joint voxel counts ref x pred (index 0 = background)
        ri = np.searchsorted(rid, r) + 1; ri[r == 0] = 0
        pi = np.searchsorted(pid, p) + 1; pi[p == 0] = 0
        sel = (ri > 0) | (pi > 0)
        joint = np.bincount(ri[sel] * (len(pid) + 1) + pi[sel], minlength=(len(rid) + 1) * (len(pid) + 1))
        joint = joint.reshape(len(rid) + 1, len(pid) + 1)[1:, 1:].astype(float)   # (n_ref, n_pred)
        cov = joint / np.maximum(n_r[:, None], 1)
        pur = joint / np.maximum(n_p[None, :], 1)
        iou = joint / np.maximum(n_r[:, None] + n_p[None, :] - joint, 1)

        # extra predictions: not mostly inside any reference instance, not covering one (a merged blob covers two,
        # so it is a merge, not an extra), and not inside the ignore region
        pur_ignore = (np.array([np.logical_and(p == q, ignore).sum() for q in pid]) / np.maximum(n_p, 1)
                      if cname == "vertebra" and ignore.any() else np.zeros(len(pid)))
        extra = ((pur.max(0, initial=0) < C.PUR_SPLIT) & (cov.max(0, initial=0) < C.COV_MERGE) & (pur_ignore < 0.5)
                 if len(pid) else np.zeros(0, bool))

        for i, g in enumerate(rid):
            merged = any(cov[i, j] >= C.COV_MERGE and (cov[:, j] >= C.COV_MERGE).sum() >= 2 for j in range(len(pid)))
            n_frag = int(((pur[i] >= C.PUR_SPLIT) & (cov[i] >= C.COV_SPLIT)).sum()) if len(pid) else 0
            j_best = int(np.argmax(iou[i])) if len(pid) else -1
            best_iou = float(iou[i, j_best]) if len(pid) else 0.0
            if merged:
                outcome = "merged"
            elif n_frag >= 2:
                outcome = "split"
            elif not len(pid) or cov[i].max() < C.COV_FOUND:
                outcome = "missed"
            elif best_iou >= C.IOU_MATCH:
                outcome = "correct"
            else:
                outcome = "poor"        # found (cov >= 0.5) but badly delineated (IoU < 0.5)
            j_ov = int(np.argmax(joint[i])) if len(pid) and joint[i].max() > 0 else -1
            spider_dice = 2 * joint[i, j_ov] / (n_r[i] + n_p[j_ov]) if j_ov >= 0 else 0.0
            idx = int(g) - off
            # numbering
            same = np.where(pid - off == idx)[0]
            strict_ok = outcome == "correct" and int(pid[j_best]) - off == idx
            if len(same):
                d_same = float(np.linalg.norm(c_p[same[0]] - c_r[i]))
                nearest_ref = int(np.argmin(np.linalg.norm(c_r - c_p[same[0]], axis=1)))
                verse_ok = d_same <= C.VERSE_MM and nearest_ref == i
            else:
                d_same, verse_ok = np.nan, False
            if len(pid):
                dists = np.linalg.norm(c_p - c_r[i], axis=1)
                jn = int(np.argmin(dists))
                shift = int(pid[jn]) - off - idx if dists[jn] <= C.VERSE_MM else np.nan
            else:
                shift = np.nan
            rows.append({"series": series, "patient": patient, "sequence": sequence, "cls": cname,
                         "ref_id": int(g), "index": idx, "n_vox": int(n_r[i]), "outcome": outcome,
                         "iou": best_iou, "dice": 2 * best_iou / (1 + best_iou) if outcome == "correct" else np.nan,
                         "spider_dice": spider_dice, "strict_ok": strict_ok, "verse_ok": verse_ok,
                         "loc_err_mm": d_same, "shift": shift, "cent_s_mm": float(c_r[i, 1])})
        series_out[f"{cname}_n_ref"] = len(rid)
        series_out[f"{cname}_n_pred"] = len(pid)
        series_out[f"{cname}_n_extra"] = int(extra.sum())
        series_out[f"{cname}_extra_below_s_mm"] = (float(c_p[extra, 1].min()) if extra.any() else np.nan)

    df = pd.DataFrame(rows)
    series_out.update(_shift_summary(df[df.cls == "vertebra"] if len(df) else df, series_out))
    return df, series_out


def _shift_summary(v, s):
    """Series index shift, onset, and the error that caused it (vertebrae)."""
    shifts = v["shift"].dropna().astype(int).tolist() if len(v) else []
    out = {"series_shift": Counter(shifts).most_common(1)[0][0] if shifts else np.nan,
           "shift_onset": np.nan, "shift_cause": "none"}
    bad = v[v["shift"].notna() & (v["shift"] != 0)] if len(v) else v
    if len(bad) == 0:
        return out
    onset = int(bad["index"].min())
    out["shift_onset"] = onset
    below = v[(v["index"] <= onset) & v.outcome.isin(["merged", "split", "missed"])].sort_values("index")
    lowest_ref_s = v["cent_s_mm"].min()
    extra_s = s.get("vertebra_extra_below_s_mm", np.nan)
    if len(below):
        out["shift_cause"] = below.iloc[0].outcome
    elif not np.isnan(extra_s) and extra_s < lowest_ref_s:
        out["shift_cause"] = "extra_bottom"        # e.g. the unlabelled sacrum segmented as vertebra 1
    elif not np.isnan(extra_s):
        out["shift_cause"] = "extra"
    else:
        out["shift_cause"] = "other"
    return out


def dice_per_class(sem_ref, sem_pred):
    """Semantic 3D Dice per class (for model selection on val)."""
    out = {}
    for c, name in C.CLASS_NAMES.items():
        a, b = sem_ref == c, sem_pred == c
        out[name] = 2 * np.logical_and(a, b).sum() / max(a.sum() + b.sum(), 1)
    return out
