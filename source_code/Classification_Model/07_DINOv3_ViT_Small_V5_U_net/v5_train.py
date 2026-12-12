"""Retrain Phai's V5 locally with HIS training code (run_single_fold, unchanged). V5 copy of v6_train.py.

  ref   his reference-mask cache (shared_roi_cache_v3, extracted locally)            = control, same machine/settings
  pred  crops built from Karn's 5-fold U-Net masks ("train on what you test on")

python v5_train.py <ref|pred> [--epochs N] [--folds 1,2,..] [--tag name]
  --epochs N overrides base/ft/seq epochs (dry runs only).
  Outputs: D:\\spine-runs\\e2e_b0_v6\\v5_retrain\\<tag>\\cv_5fold   (then: E2E_V5_CKPT=<that dir> E2E_V5_TAG=<tag>
  python run_e2e_v5.py infer|eval dev|test)

Everything about V5's recipe is kept as Phai wrote it, including its validation-driven checkpoint choice
(early stopping, best checkpoint, top-k SWA acceptance). Its dev (out-of-fold) score is therefore optimistic in the
same way as Phai's V5; paired comparisons between conditions graded by the same checkpoints are unaffected.

pred rows: same rules as v6_train.py (fixed before results):
  * dev rows = predicted discs of each patient from the segmentation fold that held that patient out;
    label = grade of the matched reference disc (run_e2e_5fold.match); unmatched predicted discs, and predicted
    discs matched by two reference discs, are left out of training.
  * level input (ivd_level_idx) = predicted number; ivd_label = matched reference label (only used for the
    train-only down-weighting of discordant discs).
  * test rows are required by his code (it scores them internally); those numbers are never used.
"""
import argparse, ast, sys, tarfile, types
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import v5_port                                                  # noqa: E402  (provides the V5 code snapshot)

OUT = Path(__import__("os").environ.get("E2E_OUT", r"D:\spine-runs\e2e_b0_v6"))   # E2E_OUT: run in another root
DRIVE = Path(r"G:\.shortcut-targets-by-id\1w14HarmQjWlyXbriE_ek9fn1iQ6zUGsL\COMVI_Project")
PHAI = DRIVE / "workspaces" / "phai" / "Classifier"
FOLDS = ["1_fold", "2_fold", "3_fold", "4_fold", "5_fold"]
KEEP_ASSIGN = {"TAB_COLS", "CFG", "TTA_VIEW_SPECS"}
IMPORTS = """
import os, sys, gc, json, time, math, random, shutil, tarfile, zipfile, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
import torch, torchvision, transformers, SimpleITK as sitk
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, tv_tensors
from torchvision.transforms import v2 as T_v2
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, log_loss,
                             mean_absolute_error, confusion_matrix)
from transformers import AutoConfig, AutoModel
"""


class _NoSeaborn(types.ModuleType):
    """seaborn is not installed here; his code uses it only for plots. Calls become no-ops."""
    def __getattr__(self, name):
        return lambda *a, **k: None


def load_ns(cv_root):
    src = v5_port.snapshot()
    src = "\n".join(l if not l.lstrip().startswith(("!", "%")) else "" for l in src.splitlines())
    lines = src.splitlines(); tree = ast.parse(src)
    ns = {"__name__": "phai_v5_train"}
    exec(IMPORTS, ns)
    import torch
    ns.update(sns=_NoSeaborn("seaborn"), EXP_NAME="07_DINOv3_ViT_Small_V5", IN_COLAB=False, auto_bs=32, auto_accum=1,
              HF_TOKEN="")
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) or (
                isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in KEEP_ASSIGN):
            start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
            exec(compile("\n".join(lines[start - 1:node.end_lineno]), "<phai_v5>", "exec"), ns)
    ns.update(DEVICE=torch.device("cuda"),
              AMP_DTYPE=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,   # as his code chooses
              IMG_MEAN=[0.485, 0.456, 0.406], IMG_STD=[0.229, 0.224, 0.225],
              CV_ROOT=cv_root, SUMMARY_DIR=cv_root / "summary", SUMMARY_PLOT_DIR=cv_root / "summary" / "plots",
              RAM_DATA_CACHE={})
    ns["CFG"]["preload_ram"] = False
    ns["CFG"]["num_workers"] = 0                              # his own setting for Windows
    gr = pd.read_csv(DRIVE / "shared_data" / "raw" / "Spider_Dataset" / "radiological_gradings.csv")
    sub = gr[(gr["Pfirrman grade"] <= 2) & (gr["Disc narrowing"] == 1)]
    ns["DISCORDANT_KEYS"] = set(zip(sub["Patient"].astype(int), sub["IVD label"].astype(int)))   # same rule as his
    return ns


def ref_cache():
    d = OUT / "v6cache_phai_ref"                              # V5 reads the same v3 cache as V6
    if not (d / "rois").exists():
        d.mkdir(parents=True, exist_ok=True)
        with tarfile.open(PHAI / "shared_roi_cache_v3" / "rois_v3.tar") as tf:
            tf.extractall(d)
    m = pd.read_csv(PHAI / "shared_roi_cache_v3" / "roi_manifest.csv")
    return m, d


def pred_cache():
    """Dev crops (one source) and test crops of segmentation fold 1, as one cache index (same as v6_train.py)."""
    gr = pd.read_csv(DRIVE / "shared_data" / "raw" / "Spider_Dataset" / "radiological_gradings.csv")
    rows = []
    for part, src in [("dev", 0), ("test", 1)]:
        mf = pd.read_csv(OUT / f"v6cache5_pred_{part}_{src}" / "manifest.csv")
        mt = pd.read_csv(OUT / f"matching_{part}_5fold.csv"); mt = mt[(mt.src == src) & (mt.pred_id > 0)]
        mt = mt[~mt.duplicated(["patient_id", "pred_id"], keep=False)]           # merged: two refs -> one pred
        mf = mf.merge(mt[["patient_id", "pred_id", "ivd_label"]].rename(columns={"pred_id": "mask_id",
                                                                                "ivd_label": "ref_label"}),
                      on=["patient_id", "mask_id"])
        mf = mf.merge(gr.rename(columns={"Patient": "patient_id", "IVD label": "ref_label"})[
            ["patient_id", "ref_label", "Pfirrman grade"]], on=["patient_id", "ref_label"])
        mf["ivd_level_idx_pred"] = mf.ivd_label.astype(int).clip(0, 9)           # predicted number (model input)
        mf["ivd_label"] = mf.ref_label                                          # reference label (down-weight key)
        mf["pfirrmann_grade"] = mf["Pfirrman grade"].astype(int); mf["target"] = mf.pfirrmann_grade - 1
        mf["roi_rel_path"] = f"../v6cache5_pred_{part}_{src}/" + mf.roi_rel_path
        mf["mask_rel_path"] = f"../v6cache5_pred_{part}_{src}/" + mf.mask_rel_path
        rows.append(mf)
    m = pd.concat(rows, ignore_index=True)
    return m, OUT / "v6cache5_pred_dev_0"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cond", choices=["ref", "pred"]); ap.add_argument("--epochs", type=int)
    ap.add_argument("--folds", default="1,2,3,4,5"); ap.add_argument("--tag"); ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    tag = a.tag or a.cond
    cv_root = OUT / "v5_retrain" / tag / "cv_5fold"
    ns = load_ns(cv_root)
    m, cdir = ref_cache() if a.cond == "ref" else pred_cache()
    pf = pd.read_csv(PHAI / "merged_5fold.csv").set_index("new_file_name")
    for f in FOLDS:
        m[f] = m.new_file_name.map(pf[f])
    m["ivd_level_idx"] = (m["ivd_level_idx_pred"] if a.cond == "pred" else m.ivd_label).astype(int).clip(0, 9)
    cv_root.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(cv_root.parent / "train_manifest.csv", index=False)
    if a.seed is not None:
        ns["CFG"]["seed"] = a.seed
    ns["cached_df"], ns["CACHE_READ_DIR"] = m, cdir
    if a.epochs:
        for k in ["base_epochs", "ft_epochs", "seq_epochs"]:
            ns["CFG"][k] = a.epochs
        ns["CFG"]["ft_warmup_epochs"] = min(ns["CFG"]["ft_warmup_epochs"], max(a.epochs - 1, 0))
    print(f"V5 {tag}: {len(m)} discs, batch {ns['CFG']['batch_size']}, amp {ns['AMP_DTYPE']}, seed {ns['CFG']['seed']}",
          flush=True)
    for k in a.folds.split(","):
        res = ns["run_single_fold"](f"{k}_fold")
        print(f"FOLD {k} DONE", {s: round(v.get("QWK", float("nan")), 4) for s, v in res.get("val_metrics", {}).items()},
              flush=True)


if __name__ == "__main__":
    main()
