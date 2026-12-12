"""End-to-end grading with Phai's V5 grader: Karn's 5-fold U-Net masks -> V5 (FT + Seq).

python run_e2e_v5.py infer <part>      part = dev | test
python run_e2e_v5.py eval  <part>

Same protocol as run_e2e_5fold.py (fold pairing, matching, read-out, bootstrap), fixed before results:
  * crops/features: the caches already built by run_e2e_5fold.py (v6cache5_{ref,pred}_<part>_<src>). V5 and V6 share
    the cache builder verbatim (see v5_port.py), so these are exactly what V5 would build.
  * checkpoints: Phai's V5 fold models (best_ft_dinov5.pt, best_seq_dinov5.pt), or a retrained copy when
    E2E_V5_CKPT=<dir> is set (outputs then get the suffix _<E2E_V5_TAG>).
  * Seq output is always the Seq model's probabilities, as in Phai's saved oof_seq / ensemble_seq files
    (his "accepted" gate only labels the record).
  * test: each fold pair k (U-Net fold k masks -> V5 fold k) is graded, then averaged per disc; reference
    condition = mean of the 5 V5 folds on reference masks.
Outputs: D:\\spine-runs\\e2e_b0_v6\\probs5_v5*_*.csv, discs5_v5*_*.csv, result5_v5*_<part>.json
"""
import json, os, sys
from pathlib import Path

import numpy as np, pandas as pd, torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "code"))
import run_e2e as E                                            # noqa: E402

CLS = E.DRIVE / "workspaces" / "phai" / "Classifier"           # Phai's folders moved here (Dec 2026)
E.PHAI = CLS                                                   # merged_5fold.csv + shared_roi_cache_v3 live here now
import run_e2e_5fold as R                                      # noqa: E402  (uses E.PHAI at call time)

OUT, FOLDS, GR = E.OUT, E.FOLDS, E.GR
V5 = Path(os.environ.get("E2E_V5_CKPT", CLS / "07_DINOv3_ViT_Small_V5" / "cv_5fold"))
TAG = os.environ.get("E2E_V5_TAG", "")
SUF = "_v5" + (f"_{TAG}" if TAG else "")


def infer_fold(ns, k, df, cdir, man):
    from torch.utils.data import DataLoader
    fc = FOLDS[k]; ck = V5 / f"fold_{k + 1}" / "checkpoints"
    tc = ns["TAB_COLS"]; cfg = ns["CFG"]
    st = torch.load(ck / "best_ft_dinov5.pt", map_location="cpu", weights_only=False)
    t_mean = np.asarray(st["scaler_stats"]["tab_mean"], np.float32)
    t_std = np.asarray(st["scaler_stats"]["tab_std"], np.float32)
    model = ns["build_model_for_stage"]("ft").to(ns["DEVICE"])
    model.load_state_dict(st["model_state_dict"]); model.eval()
    df = df.reset_index(drop=True)
    ds = ns["SPIDERDiscV5Dataset"](df, cdir, (df[tc].to_numpy(np.float32) - t_mean) / t_std,
                                   ns["IMG_MEAN"], ns["IMG_STD"], False, None)
    ld = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    _, p_tta, _ = ns["predict_loader"](model, ld, use_tta=True)
    lg, h = ns["extract_backbone_stage_feats"](model, ld)
    tr = man[man[fc] == "training"]
    sc = ns["StandardScaler"]().fit(tr[tc].to_numpy(np.float32))
    x = np.hstack([lg, h, sc.transform(df[tc].to_numpy(np.float32)), ns["_spine_rel_features"](df)])
    anchor = np.log(np.clip(p_tta, 1e-6, 1.0)).astype(np.float32)
    seqs = ns["_build_patient_seq_list"](df, x, anchor, False, set())
    sq = torch.load(ck / "best_seq_dinov5.pt", map_location="cpu", weights_only=False)
    seq = ns["SpineSequenceRefiner"](in_dim=x.shape[1], d_model=int(cfg["seq_d_model"]), num_ivd=10, num_classes=5,
                                     dropout=float(cfg["seq_dropout"])).to(ns["DEVICE"])
    seq.load_state_dict(sq["model_state_dict"]); seq.eval()
    with torch.no_grad():
        xb, ib, lb, _, _, _, lens = ns["_pad_seq_batch"](seqs)
        pr = torch.softmax(seq(xb.to(ns["DEVICE"]), ib.to(ns["DEVICE"]), lb.to(ns["DEVICE"]), lens).float(), -1).cpu().numpy()
    p_seq = np.zeros((len(df), 5), np.float32)
    for b, itm in enumerate(seqs):
        p_seq[itm[0]] = pr[b, :len(itm[0])]
    del model; torch.cuda.empty_cache()
    return p_tta, p_seq


def step_infer(part):
    import v5_port
    # Seq-stage feature scaler is fitted on the fold's training rows of the data the checkpoints were trained on
    man = pd.read_csv(V5.parent / "train_manifest.csv") if TAG else E.manifest()
    jobs = [("ref", 0)] + [("pred", s) for s in R.sources(part)]
    for cond, src in jobs:
        cdir = OUT / f"v6cache5_{cond}_{part}_{src}"
        ns = v5_port.load(cdir); df = pd.read_csv(cdir / "manifest.csv")
        out = []
        for k in range(5):
            if part == "dev":
                sub = df[df[FOLDS[k]] == "validation"].reset_index(drop=True)
            elif cond == "ref" or src == k + 1:
                sub = df.copy()
            else:
                continue
            p_ft, p_seq = infer_fold(ns, k, sub, cdir, man)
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
    pred = pd.concat([pd.read_csv(OUT / f"probs5{SUF}_pred_{part}_{s}.csv") for s in R.sources(part)])
    res = {"V5 checkpoints": str(V5)}
    if not TAG:   # port check: our V5 inference on reference masks vs Phai's saved V5 probabilities
        for stage in ["ft", "seq"]:
            f = (f"ensemble_{stage}_dinov5_test_predictions.csv" if part == "test" else f"oof_{stage}_dinov5_predictions.csv")
            his = pd.read_csv(V5 / "summary" / f).set_index("sample_id")
            common = [s for s in ref.sample_id if s in his.index]
            h = his.loc[common, [f"prob_g{g}" for g in GR]].to_numpy()
            o = ref.set_index("sample_id").loc[common, [f"{stage}_g{g}" for g in GR]].to_numpy()
            res[f"port check {stage} vs Phai saved probs"] = {
                "discs": len(common), "max abs prob diff": round(float(np.abs(h - o).max()), 4),
                "same rounded expected grade": round(float((np.rint(h @ GR) == np.rint(o @ GR)).mean()), 3)}
    fold_of = pd.read_csv(E.PHAI / "merged_5fold.csv").set_index("Patient")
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
        res[stage] = {"discs graded": len(d), "missed": int((~hit).sum()), "matched": int(hit.sum()),
                      "median disc Dice": round(float(dd.dice.median()), 3),
                      "QWK ref masks": round(a, 3), "QWK seg masks": round(b, 3), "diff (seg - ref)": round(b - a, 3),
                      "95% CI": [round(lo, 3), round(hi, 3)],
                      "same grade ref vs seg": round(float((dd.g_ref == dd.g_pred).mean()), 3)}
        if part == "test":
            n2 = dd[dd.patient_id != 234]
            res[stage]["without 234"] = {"discs": len(n2), "QWK ref masks": round(E.qwk(n2.y, n2.g_ref), 3),
                                         "QWK seg masks": round(E.qwk(n2.y, n2.g_pred), 3)}
        if part == "dev":
            dd["fold"] = [next(i + 1 for i, f in enumerate(FOLDS) if fold_of.loc[p, f] == "validation") for p in dd.patient_id]
            res[stage]["folds where seg >= ref"] = int(sum(E.qwk(g.y, g.g_pred) >= E.qwk(g.y, g.g_ref) for _, g in dd.groupby("fold")))
        d.to_csv(OUT / f"discs5{SUF}_{stage}_{part}.csv", index=False)
    print(json.dumps(res, indent=1))
    (OUT / f"result5{SUF}_{part}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"infer": step_infer, "eval": step_eval}[sys.argv[1]](sys.argv[2])
