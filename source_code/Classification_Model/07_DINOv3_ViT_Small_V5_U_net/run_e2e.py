"""End-to-end Pfirrmann grading: B0 segmentation (seed 0) -> Phai's V6 grader (5 fold models, FT+TTA -> Seq).

Steps (python run_e2e.py <step> <part>), part = dev | test:
  prep   copy the T2 image + reference mask .mha files to local disk
  b0     B0 predicts masks; written in SPIDER label format (vertebrae 1.., canal 100, discs 201.. bottom-up)
  cache  V6 crops + 7 numbers with Phai's own builder, once from reference masks ("ref"), once from B0 masks ("pred")
  infer  V6 inference for both conditions (dev: the fold model that held the patient out; test: mean of 5 folds)
  eval   QWK ref-mask vs pred-mask on the same graded discs, paired patient bootstrap

Rules fixed before any result:
  * dev = B0's own validation patients (never trained on by B0; B0 checkpoint chosen on their mean Dice) that are in
    Key's development set; each graded with the V6 fold model that held that patient out -> both stages unseen.
  * test = Key's 19 test patients (B0 and V6 never trained on them). Scored once.
  * matching: each graded reference disc takes the predicted disc instance that covers most of its voxels; no
    predicted disc voxel inside it = "missed". QWK on matched discs; missed count reported separately.
  * the pipeline itself never sees the reference: V6's level input = predicted disc number (id - 200);
    the Seq stage runs over all predicted discs of the patient, matched or not.
  * read-out = expected grade, rounded (same as all earlier team comparisons).
"""
import json, shutil, sys
from pathlib import Path

import numpy as np, pandas as pd, SimpleITK as sitk, torch
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "code"))
DRIVE = Path(r"G:\.shortcut-targets-by-id\1w14HarmQjWlyXbriE_ek9fn1iQ6zUGsL\COMVI_Project")
RAW = DRIVE / "shared_data" / "raw" / "Spider_Dataset"
PHAI = DRIVE / "workspaces" / "phai"
V6 = PHAI / "08_DINOv3_ViT_Small_V6" / "cv_5fold"
B0_RUN = DRIVE / "workspaces" / "karn" / "runs" / "B0_seed0"
OUT = Path(__import__("os").environ.get("E2E_OUT", r"D:\spine-runs\e2e_b0_v6"))   # E2E_OUT: run in another root
FOLDS = ["1_fold", "2_fold", "3_fold", "4_fold", "5_fold"]
GR = np.arange(1, 6)


def patients(part):
    pdf = pd.read_csv(PHAI / "merged_5fold.csv")
    if part == "test":
        pts = sorted(pdf.Patient[pdf["1_fold"] == "test"].astype(int))
    else:
        b0val = json.loads((DRIVE / "workspaces" / "karn" / "split.json").read_text())["val"]
        dev = set(pdf.Patient[pdf["1_fold"] != "test"].astype(int))
        pts = sorted(int(p) for p in b0val if int(p) in dev)
    have = {int(f.name.split("_")[0]) for f in (RAW / "images" / "images").glob("*_t2.mha")}
    return [p for p in pts if p in have]


def manifest():
    m = pd.read_csv(PHAI / "shared_roi_cache_v3" / "roi_manifest.csv")
    pdf = pd.read_csv(PHAI / "merged_5fold.csv").set_index("new_file_name")
    for f in FOLDS:
        m[f] = m.new_file_name.map(pdf[f])
    m["ivd_level_idx"] = m.ivd_label.astype(int).clip(0, 9)
    return m


# ------------------------------------------------------------------ prep
def step_prep(part):
    for kind in ["images", "masks"]:
        (OUT / "raw" / kind).mkdir(parents=True, exist_ok=True)
        for p in patients(part):
            dst = OUT / "raw" / kind / f"{p}_t2.mha"
            if not dst.exists():
                shutil.copy(RAW / kind / kind / f"{p}_t2.mha", dst)
    print(part, len(patients(part)), "patients copied")


# ------------------------------------------------------------------ b0
def step_b0(part):
    from spineseg.data import preprocess_series, load_cached, read_lps, from_array
    from spineseg.predict import load_model, to_original_grid, spacing_lsp
    from spineseg.instances import cc_instances
    from spineseg.train import predict_volume
    model, dev = load_model(B0_RUN)
    (OUT / "pred_masks").mkdir(exist_ok=True)
    for p in patients(part):
        s = f"{p}_t2"; dst = OUT / "pred_masks" / f"{s}.mha"
        if dst.exists():
            continue
        preprocess_series(s, OUT / "raw", OUT / "b0_cache")
        image, _, d = load_cached(s, OUT / "b0_cache")
        ref_img = read_lps(OUT / "raw" / "masks" / f"{s}.mha")          # geometry only
        sem = to_original_grid(predict_volume(model, image, dev), d, ref_img)
        inst = cc_instances(sem, spacing_lsp(ref_img), attach="level")
        out = from_array(inst.astype(np.int16), ref_img)
        sitk.WriteImage(out, str(dst), True)
        ids = np.unique(inst)
        print(s, "vertebrae", int(((ids > 0) & (ids < 100)).sum()), "discs", int((ids > 200).sum()), flush=True)


# ------------------------------------------------------------------ matching
def match(part):
    from spineseg.data import read_lps, to_array
    gr = pd.read_csv(RAW / "radiological_gradings.csv")
    rows = []
    for p in patients(part):
        s = f"{p}_t2"
        ref = to_array(read_lps(OUT / "raw" / "masks" / f"{s}.mha"))
        pred = to_array(read_lps(OUT / "pred_masks" / f"{s}.mha"))
        for _, r in gr[gr.Patient == p].iterrows():
            lab = 200 + int(r["IVD label"]); R = ref == lab
            if not R.any():
                continue
            v = pred[R]; v = v[v > 200]
            if len(v) == 0:
                rows.append({"patient": p, "ivd_label": int(r["IVD label"]), "pred_id": 0, "dice": 0.0}); continue
            pid = int(np.bincount(v).argmax()); P = pred == pid
            rows.append({"patient": p, "ivd_label": int(r["IVD label"]), "pred_id": pid,
                         "dice": 2 * (R & P).sum() / (R.sum() + P.sum())})
    m = pd.DataFrame(rows); m.to_csv(OUT / f"matching_{part}.csv", index=False)
    return m


# ------------------------------------------------------------------ cache
def disc_rows_ref(part, man):
    d = man[man.patient_id.isin(patients(part))].copy()
    return d[["sample_id", "new_file_name", "patient_id", "ivd_label", "ivd_level_idx", "mask_id",
              "pfirrmann_grade", "target", "mr_acq_type"] + FOLDS].reset_index(drop=True)


def disc_rows_pred(part, man):
    from spineseg.data import read_lps, to_array
    pf = pd.read_csv(PHAI / "merged_5fold.csv").set_index("Patient")
    rows = []
    for p in patients(part):
        ids = np.unique(to_array(read_lps(OUT / "pred_masks" / f"{p}_t2.mha")))
        for i in ids[ids > 200]:
            r = {"sample_id": f"{p}_t2_pred{int(i)}", "new_file_name": f"{p}_t2", "patient_id": p,
                 "ivd_label": int(i) - 200, "ivd_level_idx": int(np.clip(int(i) - 200, 0, 9)), "mask_id": int(i),
                 "pfirrmann_grade": 1, "target": 0}                            # dummy target: never used to predict
            r.update({f: pf.loc[p, f] for f in FOLDS}); r["mr_acq_type"] = str(pf.loc[p, "MRAcquisitionType"])
            rows.append(r)
    return pd.DataFrame(rows)


def step_cache(part):
    import v6_port
    man = manifest()
    match(part)
    for cond, rows, mdir in [("ref", disc_rows_ref(part, man), OUT / "raw" / "masks"),
                             ("pred", disc_rows_pred(part, man), OUT / "pred_masks")]:
        cdir = OUT / f"v6cache_{cond}_{part}"
        ns = v6_port.load(cdir)
        mf, _ = ns["extract_and_cache_rois_v3"](rows, OUT / "raw" / "images", mdir, cdir)
        mf.to_csv(cdir / "manifest.csv", index=False)
        print(cond, part, len(rows), "rows ->", len(mf), "crops")
    # builder check: our reference rebuild vs Phai's manifest (same code, so these should agree)
    ours = pd.read_csv(OUT / f"v6cache_ref_{part}" / "manifest.csv").set_index("sample_id")
    his = man.set_index("sample_id").loc[ours.index]
    tc = ns["TAB_COLS"]
    print("max |ours - Phai| over the 7 numbers:", float(np.abs(ours[tc].to_numpy() - his[tc].to_numpy()).max()))


# ------------------------------------------------------------------ infer
def infer_fold(ns, k, df, cdir, man):
    from torch.utils.data import DataLoader
    fc = FOLDS[k]; ck = V6 / f"fold_{k + 1}" / "checkpoints"
    tc = ns["TAB_COLS"]; cfg = ns["CFG"]
    st = torch.load(ck / "best_ft_dinov3_v6_last.pt", map_location="cpu", weights_only=False)
    t_mean, t_std = np.asarray(st["scaler_stats"]["tab_mean"], np.float32), np.asarray(st["scaler_stats"]["tab_std"], np.float32)
    model = ns["build_model_for_stage"]("ft").to(ns["DEVICE"])
    model.load_state_dict(st["model_state_dict"]); model.eval()
    df = df.reset_index(drop=True)
    ds = ns["SPIDERDiscV6Dataset"](df, cdir, (df[tc].to_numpy(np.float32) - t_mean) / t_std,
                                   ns["IMG_MEAN"], ns["IMG_STD"], False, None)
    ld = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    _, p_tta, _ = ns["predict_loader"](model, ld, use_tta=True)
    lg, h = ns["extract_backbone_stage_feats"](model, ld)
    tr = man[man[fc] == "training"]
    sc = ns["StandardScaler"]().fit(tr[tc].to_numpy(np.float32))
    x = np.hstack([lg, h, sc.transform(df[tc].to_numpy(np.float32)), ns["_spine_rel_features"](df)])
    anchor = np.log(np.clip(p_tta, 1e-6, 1.0)).astype(np.float32)
    seqs = ns["_build_patient_seq_list"](df, x, anchor, False, set())
    sq = torch.load(ck / "best_seq_dinov3_v6_last.pt", map_location="cpu", weights_only=False)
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
    import v6_port
    man = manifest()
    for cond in ["ref", "pred"]:
        cdir = OUT / f"v6cache_{cond}_{part}"
        ns = v6_port.load(cdir)
        df = pd.read_csv(cdir / "manifest.csv")
        out = []
        for k in range(5):
            sub = df[df[FOLDS[k]] == ("test" if part == "test" else "validation")].reset_index(drop=True)
            if part == "test":
                sub = df.copy()
            if len(sub) == 0:
                continue
            p_ft, p_seq = infer_fold(ns, k, sub, cdir, man)
            o = sub[["sample_id", "patient_id", "ivd_label", "mask_id"]].copy(); o["fold"] = k + 1
            for g in range(5):
                o[f"ft_g{g + 1}"] = p_ft[:, g]; o[f"seq_g{g + 1}"] = p_seq[:, g]
            out.append(o); print(cond, part, "fold", k + 1, len(sub), "discs", flush=True)
        o = pd.concat(out)
        if part == "test":
            o = o.groupby(["sample_id", "patient_id", "ivd_label", "mask_id"], as_index=False).mean(numeric_only=True)
        o.to_csv(OUT / f"probs_{cond}_{part}.csv", index=False)


# ------------------------------------------------------------------ eval
def qwk(a, b):
    return cohen_kappa_score(a, b, weights="quadratic")


def step_eval(part, n_boot=2000):
    gr = pd.read_csv(RAW / "radiological_gradings.csv").rename(columns={"Patient": "patient_id", "IVD label": "ivd_label"})
    m = pd.read_csv(OUT / f"matching_{part}.csv").rename(columns={"patient": "patient_id"})
    ref = pd.read_csv(OUT / f"probs_ref_{part}.csv")
    pred = pd.read_csv(OUT / f"probs_pred_{part}.csv")
    # port check: our reference-mask run vs Phai's saved Seq probabilities for the same discs
    his = pd.read_csv(V6 / "summary" / ("ensemble_seq_dinov3_v6_last_test_predictions.csv" if part == "test"
                                        else "oof_seq_dinov3_v6_last_predictions.csv")).set_index("sample_id")
    h = his.loc[ref.sample_id, [f"prob_g{g}" for g in GR]].to_numpy()
    o = ref[[f"seq_g{g}" for g in GR]].to_numpy()
    res = {"port check vs Phai saved probs": {"max abs prob diff": round(float(np.abs(h - o).max()), 4),
                                              "same rounded expected grade": round(float(
                                                  (np.rint(h @ GR) == np.rint(o @ GR)).mean()), 3)}}
    for stage in ["ft", "seq"]:
        cols = [f"{stage}_g{g}" for g in GR]
        r = ref.assign(e_ref=ref[cols].to_numpy() @ GR)[["patient_id", "ivd_label", "e_ref"]]
        p = pred.assign(e_pred=pred[cols].to_numpy() @ GR)[["patient_id", "mask_id", "e_pred"]]
        d = m.merge(gr[["patient_id", "ivd_label", "Pfirrman grade"]], on=["patient_id", "ivd_label"]) \
             .merge(r, on=["patient_id", "ivd_label"]) \
             .merge(p.rename(columns={"mask_id": "pred_id"}), on=["patient_id", "pred_id"], how="left")
        d["y"] = d["Pfirrman grade"].astype(int)
        d["g_ref"] = np.clip(np.rint(d.e_ref), 1, 5).astype(int)
        hit = d.e_pred.notna()
        d.loc[hit, "g_pred"] = np.clip(np.rint(d.e_pred[hit]), 1, 5)
        dd = d[hit].copy(); dd["g_pred"] = dd.g_pred.astype(int)
        a, b = qwk(dd.y, dd.g_ref), qwk(dd.y, dd.g_pred)
        rng = np.random.default_rng(0); pts = dd.patient_id.unique(); diffs = []
        groups = {q: dd[dd.patient_id == q] for q in pts}
        for _ in range(n_boot):
            s = pd.concat([groups[q] for q in rng.choice(pts, len(pts))])
            diffs.append(qwk(s.y, s.g_pred) - qwk(s.y, s.g_ref))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        res[stage] = {"discs graded": len(d), "missed": int((~hit).sum()), "matched": int(hit.sum()),
                      "median disc Dice": round(float(dd.dice.median()), 3),
                      "QWK ref masks": round(a, 3), "QWK B0 masks": round(b, 3),
                      "diff (B0 - ref)": round(b - a, 3), "95% CI": [round(lo, 3), round(hi, 3)],
                      "same grade ref vs B0": round(float((dd.g_ref == dd.g_pred).mean()), 3)}
        d.to_csv(OUT / f"discs_{stage}_{part}.csv", index=False)
    print(json.dumps(res, indent=1))
    (OUT / f"result_{part}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    step, part = sys.argv[1], sys.argv[2]
    {"prep": step_prep, "b0": step_b0, "cache": step_cache, "infer": step_infer, "eval": step_eval}[step](part)
