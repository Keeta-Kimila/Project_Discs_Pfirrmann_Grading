"""End-to-end grading with segmentation trained on Key's folds (seg_folds.py) -> Phai's V6.

python run_e2e_5fold.py <step> <part>     step = cache | infer | eval, part = dev | test

Pairing (fixed before results):
  * dev: every development patient with a T2 scan. Its masks come from segmentation fold k and its grade from V6 fold k,
    where k is the fold that holds the patient out (both models never trained on it).
  * test: for each k, segmentation fold k masks -> V6 fold k; probabilities averaged over the 5 folds per reference disc
    (a fold whose masks miss that disc is left out of the average; missed in all 5 = "missed").
  * reference condition: V6 on reference masks, same discs (dev: fold k model; test: mean of 5 folds).
  * matching, read-out, bootstrap: as in run_e2e.py.
"""
import json, os, sys
from pathlib import Path

import numpy as np, pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "code"))
import run_e2e as E                                            # noqa: E402
from spineseg.data import read_lps, to_array                   # noqa: E402

OUT, FOLDS, GR = E.OUT, E.FOLDS, E.GR
PM = OUT / "pred_masks_5fold"
# E2E_TAG=<name>: use V6 retrained by v6_train.py (v6_retrain/<name>) instead of Phai's checkpoints; outputs get _<name>
TAG = os.environ.get("E2E_TAG", "")
SUF = f"_{TAG}" if TAG else ""
if TAG:
    E.V6 = OUT / "v6_retrain" / TAG / "cv_5fold"


def train_manifest():
    """Rows the Seq stage's feature scaler is fitted on (fold 'training' rows of the data V6 was trained on)."""
    return pd.read_csv(OUT / "v6_retrain" / TAG / "train_manifest.csv") if TAG else E.manifest()


def patients(part):
    k = pd.read_csv(E.PHAI / "merged_5fold.csv")
    sel = k["1_fold"] == "test" if part == "test" else k["1_fold"] != "test"
    have = {int(f.name.split("_")[0]) for f in (OUT / "raw" / "images").glob("*_t2.mha")}
    return sorted(p for p in k.Patient[sel].astype(int) if p in have)


def sources(part):
    """mask folder per source; dev has one (each patient predicted once), test has one per fold."""
    return {0: PM / "dev"} if part == "dev" else {k: PM / f"test_fold{k}" for k in range(1, 6)}


def match(part):
    gr = pd.read_csv(E.RAW / "radiological_gradings.csv")
    rows = []
    for src, mdir in sources(part).items():
        for p in patients(part):
            ref = to_array(read_lps(OUT / "raw" / "masks" / f"{p}_t2.mha"))
            pred = to_array(read_lps(mdir / f"{p}_t2.mha"))
            for _, r in gr[gr.Patient == p].iterrows():
                lab = 200 + int(r["IVD label"]); R = ref == lab
                if not R.any():
                    continue
                v = pred[R]; v = v[v > 200]
                pid = int(np.bincount(v).argmax()) if len(v) else 0
                dice = 2 * (R & (pred == pid)).sum() / (R.sum() + (pred == pid).sum()) if pid else 0.0
                rows.append({"src": src, "patient_id": p, "ivd_label": int(r["IVD label"]), "pred_id": pid, "dice": dice})
    m = pd.DataFrame(rows); m.to_csv(OUT / f"matching_{part}_5fold.csv", index=False)
    return m


def pred_rows(p, mdir):
    pf = pd.read_csv(E.PHAI / "merged_5fold.csv").set_index("Patient")
    ids = np.unique(to_array(read_lps(mdir / f"{p}_t2.mha")))
    rows = []
    for i in ids[ids > 200]:
        r = {"sample_id": f"{p}_t2_pred{int(i)}", "new_file_name": f"{p}_t2", "patient_id": p,
             "ivd_label": int(i) - 200, "ivd_level_idx": int(np.clip(int(i) - 200, 0, 9)), "mask_id": int(i),
             "pfirrmann_grade": 1, "target": 0, "mr_acq_type": str(pf.loc[p, "MRAcquisitionType"])}
        r.update({f: pf.loc[p, f] for f in FOLDS}); rows.append(r)
    return rows


def step_cache(part):
    import v6_port
    man = E.manifest(); match(part)
    jobs = [("ref", 0, man[man.patient_id.isin(patients(part))][
                ["sample_id", "new_file_name", "patient_id", "ivd_label", "ivd_level_idx", "mask_id",
                 "pfirrmann_grade", "target", "mr_acq_type"] + FOLDS].reset_index(drop=True), OUT / "raw" / "masks")]
    for src, mdir in sources(part).items():
        jobs.append(("pred", src, pd.DataFrame([r for p in patients(part) for r in pred_rows(p, mdir)]), mdir))
    for cond, src, rows, mdir in jobs:
        cdir = OUT / f"v6cache5_{cond}_{part}_{src}"
        ns = v6_port.load(cdir)
        mf, _ = ns["extract_and_cache_rois_v3"](rows, OUT / "raw" / "images", mdir, cdir)
        mf.to_csv(cdir / "manifest.csv", index=False)
        print(cond, part, src, len(rows), "rows ->", len(mf), "crops", flush=True)
    ours = pd.read_csv(OUT / f"v6cache5_ref_{part}_0" / "manifest.csv").set_index("sample_id")
    his = man.set_index("sample_id").loc[ours.index]; tc = ns["TAB_COLS"]
    print("max |ours - Phai| over the 7 numbers:", float(np.abs(ours[tc].to_numpy() - his[tc].to_numpy()).max()))


def step_infer(part):
    import v6_port
    man = train_manifest()
    jobs = [("ref", 0)] + [("pred", s) for s in sources(part)]
    for cond, src in jobs:
        cdir = OUT / f"v6cache5_{cond}_{part}_{src}"
        ns = v6_port.load(cdir); df = pd.read_csv(cdir / "manifest.csv")
        out = []
        for k in range(5):
            if part == "dev":
                sub = df[df[FOLDS[k]] == "validation"].reset_index(drop=True)
            elif cond == "ref" or src == k + 1:
                sub = df.copy()
            else:
                continue
            p_ft, p_seq = E.infer_fold(ns, k, sub, cdir, man)
            o = sub[["sample_id", "patient_id", "ivd_label", "mask_id"]].copy(); o["fold"] = k + 1; o["src"] = src
            for g in range(5):
                o[f"ft_g{g + 1}"] = p_ft[:, g]; o[f"seq_g{g + 1}"] = p_seq[:, g]
            out.append(o); print(cond, part, "src", src, "fold", k + 1, len(sub), "discs", flush=True)
        o = pd.concat(out)
        if part == "test" and cond == "ref":
            o = o.groupby(["sample_id", "patient_id", "ivd_label", "mask_id"], as_index=False).mean(numeric_only=True)
        o.to_csv(OUT / f"probs5{SUF}_{cond}_{part}_{src}.csv", index=False)


def step_eval(part, n_boot=2000):
    gr = pd.read_csv(E.RAW / "radiological_gradings.csv").rename(columns={"Patient": "patient_id", "IVD label": "ivd_label"})
    m = pd.read_csv(OUT / f"matching_{part}_5fold.csv")
    ref = pd.read_csv(OUT / f"probs5{SUF}_ref_{part}_0.csv")
    pred = pd.concat([pd.read_csv(OUT / f"probs5{SUF}_pred_{part}_{s}.csv") for s in sources(part)])
    res = {"V6 checkpoints": str(E.V6)}
    if not TAG:            # port check needs Phai's saved summary probs; retrained runs have no such file
        his = pd.read_csv(E.V6 / "summary" / ("ensemble_seq_dinov3_v6_last_test_predictions.csv" if part == "test"
                                              else "oof_seq_dinov3_v6_last_predictions.csv")).set_index("sample_id")
        h = his.loc[ref.sample_id, [f"prob_g{g}" for g in GR]].to_numpy(); o = ref[[f"seq_g{g}" for g in GR]].to_numpy()
        res["port check vs Phai saved probs"] = {"discs": len(ref), "max abs prob diff": round(float(np.abs(h - o).max()), 4),
                                                 "same rounded expected grade": round(float((np.rint(h @ GR) == np.rint(o @ GR)).mean()), 3)}
    for stage in ["ft", "seq"]:
        cols = [f"{stage}_g{g}" for g in GR]
        r = ref.assign(e_ref=ref[cols].to_numpy() @ GR)[["patient_id", "ivd_label", "e_ref"]]
        pm = m[m.pred_id > 0].merge(pred[["src", "patient_id", "mask_id"] + cols].rename(columns={"mask_id": "pred_id"}),
                                    on=["src", "patient_id", "pred_id"])
        pm = pm.groupby(["patient_id", "ivd_label"], as_index=False).agg(
            **{c: (c, "mean") for c in cols}, dice=("dice", "mean"), n_src=("src", "nunique"))
        pm["e_pred"] = pm[cols].to_numpy() @ GR
        d = gr[["patient_id", "ivd_label", "Pfirrman grade"]].merge(r, on=["patient_id", "ivd_label"]) \
              .merge(pm[["patient_id", "ivd_label", "e_pred", "dice", "n_src"]], on=["patient_id", "ivd_label"], how="left")
        d["y"] = d["Pfirrman grade"].astype(int); d["g_ref"] = np.clip(np.rint(d.e_ref), 1, 5).astype(int)
        hit = d.e_pred.notna(); dd = d[hit].copy(); dd["g_pred"] = np.clip(np.rint(dd.e_pred), 1, 5).astype(int)
        a, b = E.qwk(dd.y, dd.g_ref), E.qwk(dd.y, dd.g_pred)
        rng = np.random.default_rng(0); pts = dd.patient_id.unique(); groups = {q: dd[dd.patient_id == q] for q in pts}
        diffs = []
        for _ in range(n_boot):
            s = pd.concat([groups[q] for q in rng.choice(pts, len(pts))])
            diffs.append(E.qwk(s.y, s.g_pred) - E.qwk(s.y, s.g_ref))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        fold_of = pd.read_csv(E.PHAI / "merged_5fold.csv").set_index("Patient")
        res[stage] = {"discs graded": len(d), "missed": int((~hit).sum()), "matched": int(hit.sum()),
                      "median disc Dice": round(float(dd.dice.median()), 3),
                      "QWK ref masks": round(a, 3), "QWK seg masks": round(b, 3), "diff (seg - ref)": round(b - a, 3),
                      "95% CI": [round(lo, 3), round(hi, 3)],
                      "same grade ref vs seg": round(float((dd.g_ref == dd.g_pred).mean()), 3)}
        if part == "dev":
            dd["fold"] = [next(i + 1 for i, f in enumerate(FOLDS) if fold_of.loc[p, f] == "validation") for p in dd.patient_id]
            res[stage]["folds where seg >= ref"] = int(sum(E.qwk(g.y, g.g_pred) >= E.qwk(g.y, g.g_ref) for _, g in dd.groupby("fold")))
        d.to_csv(OUT / f"discs5{SUF}_{stage}_{part}.csv", index=False)
    print(json.dumps(res, indent=1))
    (OUT / f"result5{SUF}_{part}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"cache": step_cache, "infer": step_infer, "eval": step_eval}[sys.argv[1]](sys.argv[2])
