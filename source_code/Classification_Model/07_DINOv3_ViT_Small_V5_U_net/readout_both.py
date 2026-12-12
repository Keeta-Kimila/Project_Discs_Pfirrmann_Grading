"""Rounded expected grade vs argmax, from saved V5 probabilities (no inference).

python readout_both.py            # uses E2E_OUT (default e2e_b0_v6), all graders found there
Writes readout_both.json in E2E_OUT. Same disc matching and averaging as run_e2e_v5.step_eval.
Rounded expected grade stays the headline read-out (fixed on development data before test scoring);
argmax is reported alongside as a check.
"""
import json
import numpy as np
import pandas as pd
import run_e2e_v5 as M

E, R, GR, OUT = M.E, M.R, M.GR, M.OUT
GRADES = np.arange(1, 6)


def readouts(p):
    p = np.asarray(p, float)
    return np.clip(np.rint(p @ GR), 1, 5).astype(int), GRADES[p.argmax(1)]


def boot(dd, f, n=2000):
    rng = np.random.default_rng(0); pts = dd.patient_id.unique(); g = {q: dd[dd.patient_id == q] for q in pts}
    v = [f(pd.concat([g[q] for q in rng.choice(pts, len(pts))])) for _ in range(n)]
    return [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]


def one(suf, part, stage):
    gr = pd.read_csv(E.RAW / "radiological_gradings.csv").rename(columns={"Patient": "patient_id", "IVD label": "ivd_label"})
    m = pd.read_csv(OUT / f"matching_{part}_5fold.csv")
    ref = pd.read_csv(OUT / f"probs5{suf}_ref_{part}_0.csv")
    pred = pd.concat([pd.read_csv(OUT / f"probs5{suf}_pred_{part}_{s}.csv") for s in R.sources(part)])
    cols = [f"{stage}_g{g}" for g in GR]
    pm = m[m.pred_id > 0].merge(pred[["src", "patient_id", "mask_id"] + cols].rename(columns={"mask_id": "pred_id"}),
                                on=["src", "patient_id", "pred_id"])
    pm = pm.groupby(["patient_id", "ivd_label"], as_index=False)[cols].mean()
    d = gr[["patient_id", "ivd_label", "Pfirrman grade"]] \
        .merge(ref[["patient_id", "ivd_label"] + cols], on=["patient_id", "ivd_label"]) \
        .merge(pm, on=["patient_id", "ivd_label"], suffixes=("_r", "_p"))   # discs found on both mask types
    d["y"] = d["Pfirrman grade"].astype(int)
    d["ref_round"], d["ref_argmax"] = readouts(d[[c + "_r" for c in cols]])
    d["seg_round"], d["seg_argmax"] = readouts(d[[c + "_p" for c in cols]])
    q = lambda s, c: E.qwk(s.y, s[c])
    out = {"discs": len(d)}
    for k in ["ref_round", "ref_argmax", "seg_round", "seg_argmax"]:
        out[k] = round(q(d, k), 3)
    out["round - argmax, ref masks"] = round(out["ref_round"] - out["ref_argmax"], 3)
    out["round - argmax, ref masks, 95% CI"] = boot(d, lambda s: q(s, "ref_round") - q(s, "ref_argmax"))
    out["seg - ref, round"] = round(out["seg_round"] - out["ref_round"], 3)
    out["seg - ref, argmax"] = round(out["seg_argmax"] - out["ref_argmax"], 3)
    out["seg - ref, argmax, 95% CI"] = boot(d, lambda s: q(s, "seg_argmax") - q(s, "ref_argmax"))
    if part == "test":
        n2 = d[d.patient_id != 234]
        out["without 234"] = {k: round(q(n2, k), 3) for k in ["ref_round", "ref_argmax", "seg_round", "seg_argmax"]}
    return out


if __name__ == "__main__":
    res = {}
    for tag in ["", "b1_ref", "pred"]:
        suf = "_v5" + (f"_{tag}" if tag else "")
        if not (OUT / f"probs5{suf}_ref_dev_0.csv").exists():
            continue
        for part in ["dev", "test"]:
            for stage in ["ft", "seq"]:
                res[f"{tag or 'phai_v5'} {part} {stage}"] = one(suf, part, stage)
    (OUT / "readout_both.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k.endswith("seq")}, indent=1))
