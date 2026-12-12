"""V5 copy of level_oracle.py (2026-12-07): same correction rule, V5 checkpoints instead of V6.

How much do wrong disc-level numbers from the U-Net cost the grader? (2026-11-30)

End-to-end A (5-fold U-Net masks -> Phai's V6 checkpoints) gives V6 the level from the U-Net's own numbering.
Here we re-run V6 on the same crops with the level corrected, and compare.

Correction (fixed before results): per (mask source, patient), offset = most common (predicted number - matched
reference label) over matched discs; corrected number = predicted number - offset. Only patients with offset != 0
change (the Seq stage works per patient, so other patients' outputs are identical and are copied as is).
Both the level input (ivd_level_idx) and the ordering label (ivd_label) are corrected. Crops, masks, TAB features
unchanged. Read-out, matching and bootstrap as in run_e2e_5fold.

python level_oracle.py
"""
import json, sys
from pathlib import Path

import numpy as np, pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "code"))
import run_e2e_v5 as V  # sets E.PHAI to Phai's Classifier folder
import run_e2e as E                                            # noqa: E402

OUT, FOLDS, GR = E.OUT, E.FOLDS, E.GR


def offsets(part):
    m = pd.read_csv(OUT / f"matching_{part}_5fold.csv"); m = m[m.pred_id > 0]
    m["off"] = (m.pred_id - 200) - m.ivd_label
    return m.groupby(["src", "patient_id"]).off.agg(lambda s: int(s.mode().iloc[0])).reset_index()


def corrected_probs(part):
    import v5_port
    off = offsets(part); man = E.manifest(); res = []
    shifted = off[off.off != 0]
    print(part, "shifted (source, patient):", list(map(tuple, shifted[["src", "patient_id", "off"]].to_numpy())), flush=True)
    for src in sorted(off.src.unique()):
        base = pd.read_csv(OUT / f"probs5_v5_pred_{part}_{src}.csv")
        sh = shifted[shifted.src == src]
        if sh.empty:
            res.append(base); continue
        cdir = OUT / f"v6cache5_pred_{part}_{src}"
        ns = v5_port.load(cdir); df = pd.read_csv(cdir / "manifest.csv")
        df = df[df.patient_id.isin(sh.patient_id)].merge(sh[["patient_id", "off"]], on="patient_id")
        df["ivd_label"] = df.ivd_label - df.off
        df["ivd_level_idx"] = df.ivd_label.clip(0, 9)
        df = df.drop(columns="off")
        new = []
        for k in range(5):
            sub = df[df[FOLDS[k]] == "validation"] if part == "dev" else (df if src == k + 1 else df.iloc[0:0])
            if sub.empty:
                continue
            sub = sub.reset_index(drop=True)
            p_ft, p_seq = V.infer_fold(ns, k, sub, cdir, man)
            o = sub[["sample_id", "patient_id", "mask_id"]].copy(); o["fold"] = k + 1; o["src"] = src
            for g in range(5):
                o[f"ft_g{g + 1}"] = p_ft[:, g]; o[f"seq_g{g + 1}"] = p_seq[:, g]
            new.append(o)
        new = pd.concat(new)
        keep = base[~base.patient_id.isin(sh.patient_id)]
        new["ivd_label"] = new.mask_id - 200                    # column kept for shape only; matching uses mask_id
        res.append(pd.concat([keep, new[keep.columns]], ignore_index=True))
    return pd.concat(res, ignore_index=True), shifted


def per_disc(part, probs, stage):
    cols = [f"{stage}_g{g}" for g in GR]
    m = pd.read_csv(OUT / f"matching_{part}_5fold.csv"); m = m[m.pred_id > 0]
    pm = m.merge(probs[["src", "patient_id", "mask_id"] + cols].rename(columns={"mask_id": "pred_id"}), on=["src", "patient_id", "pred_id"])
    pm = pm.groupby(["patient_id", "ivd_label"], as_index=False)[cols].mean()
    pm["e"] = pm[cols].to_numpy() @ GR
    gr = pd.read_csv(E.RAW / "radiological_gradings.csv").rename(columns={"Patient": "patient_id", "IVD label": "ivd_label"})
    pm = pm.merge(gr[["patient_id", "ivd_label", "Pfirrman grade"]], on=["patient_id", "ivd_label"])
    pm["y"] = pm["Pfirrman grade"].astype(int); pm["g"] = np.clip(np.rint(pm.e), 1, 5).astype(int)
    return pm[["patient_id", "ivd_label", "y", "e", "g"]]


def compare(a, b, n_boot=2000):
    d = a.merge(b, on=["patient_id", "ivd_label", "y"], suffixes=("_pred", "_fix"))
    q1, q2 = E.qwk(d.y, d.g_pred), E.qwk(d.y, d.g_fix)
    rng = np.random.default_rng(0); pts = d.patient_id.unique(); g = {p: d[d.patient_id == p] for p in pts}; diffs = []
    for _ in range(n_boot):
        s = pd.concat([g[p] for p in rng.choice(pts, len(pts))]); diffs.append(E.qwk(s.y, s.g_fix) - E.qwk(s.y, s.g_pred))
    lo, hi = np.percentile(diffs, [2.5, 97.5]); c = d[d.g_pred != d.g_fix]
    return {"discs": len(d), "QWK predicted levels": round(q1, 3), "QWK corrected levels": round(q2, 3),
            "corrected - predicted": round(q2 - q1, 3), "95% CI": [round(lo, 3), round(hi, 3)],
            "MAE predicted": round(float(np.abs(d.g_pred - d.y).mean()), 3), "MAE corrected": round(float(np.abs(d.g_fix - d.y).mean()), 3),
            "discs whose grade changed": len(c), "corrected closer": int((abs(c.g_fix - c.y) < abs(c.g_pred - c.y)).sum()),
            "predicted closer": int((abs(c.g_fix - c.y) > abs(c.g_pred - c.y)).sum())}


def main():
    res = {}
    for part in ["dev", "test"]:
        base = pd.concat([pd.read_csv(OUT / f"probs5_v5_pred_{part}_{s}.csv") for s in ([0] if part == "dev" else range(1, 6))])
        fixed, shifted = corrected_probs(part)
        fixed.to_csv(OUT / f"probs5_v5_pred_levelfix_{part}.csv", index=False)
        for stage in ["seq", "ft"]:
            a, b = per_disc(part, base, stage), per_disc(part, fixed, stage)
            res[f"{part} {stage} all discs"] = compare(a, b)
            sp = set(shifted.patient_id)
            res[f"{part} {stage} shifted patients only"] = compare(a[a.patient_id.isin(sp)], b[b.patient_id.isin(sp)])
            if part == "test":
                res[f"{part} {stage} without 234"] = compare(a[a.patient_id != 234], b[b.patient_id != 234])
    print(json.dumps(res, indent=1)); (OUT / "result_level_oracle_v5.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
