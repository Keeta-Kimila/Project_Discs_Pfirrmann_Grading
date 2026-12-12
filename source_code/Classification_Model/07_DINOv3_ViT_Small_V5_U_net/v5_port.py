"""Load Phai's V5 grader code (definitions copied verbatim from his notebook) for local inference / retraining.

V5 copy of v6_port.py. Source notebook:
  workspaces/phai/Classifier/07_DINOv3_ViT_Small_V5/train_dinov3_vits16_pfirrmann_5fold_v5.ipynb
The code cells are read from the notebook (Drive) and saved once to phai_v5_code_snapshot.py next to this file;
later runs use the snapshot. Nothing is re-implemented: the named top-level definitions are pulled out with `ast`
and executed in one namespace. Environment glue is the same as v6_port.py (cache outputs redirected to OUT_DIR,
plain mha reads, ImageNet IMG_MEAN/STD).

V5 and V6 share every cache/feature/TTA/Seq function unchanged (checked with ast on 2026-12-07:
extract_and_cache_rois_v3, compute_disc_morphology, compute_spine_anchored_norm_v3, predict_loader,
SpineSequenceRefiner, _spine_rel_features, _build_patient_seq_list, _pad_seq_batch, TAB_COLS are identical),
so caches built for V6 can be read by V5. Only the model classes differ.
"""
import ast, math, os, shutil, sys, tempfile, json, tarfile, time, random, gc
from pathlib import Path

import numpy as np, pandas as pd, SimpleITK as sitk, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, tv_tensors
from torchvision.transforms import v2 as T_v2
from sklearn.preprocessing import StandardScaler
from transformers import AutoConfig, AutoModel

NB = Path(r"G:\.shortcut-targets-by-id\1w14HarmQjWlyXbriE_ek9fn1iQ6zUGsL\COMVI_Project\workspaces\phai\Classifier"
          r"\07_DINOv3_ViT_Small_V5\train_dinov3_vits16_pfirrmann_5fold_v5.ipynb")
SNAP = Path(__file__).with_name("phai_v5_code_snapshot.py")
NAMES = ["TAB_COLS", "CFG", "orient_spider_pair", "crop_square_with_pad_hwc", "compute_spine_anchored_norm_v3",
         "compute_disc_morphology", "extract_and_cache_rois_v3", "AddGaussianNoise", "SPIDERDiscV5Dataset",
         "_warp_tta_pair", "TTA_VIEW_SPECS", "predict_loader", "extract_backbone_stage_feats",
         "SpineSequenceRefiner", "_spine_rel_features", "_build_patient_seq_list", "_pad_seq_batch",
         "get_transformer_blocks_and_norm", "EfficientMaskCrossAttn", "EPCosineHeadV5", "DINOv5Classifier",
         "build_model_for_stage"]


def snapshot():
    """Code cells of Phai's V5 notebook as one source string (shell/magic lines commented out)."""
    if not SNAP.exists():
        nb = json.loads(NB.read_text(encoding="utf-8"))
        src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        src = "\n".join("# " + l if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines())
        SNAP.write_text("# Snapshot of Phai's V5 notebook code cells (" + NB.name + "), taken 2026-12-07.\n"
                        "# Not executed as a whole; v5_port.py pulls named definitions out of it.\n" + src,
                        encoding="utf-8")
    return SNAP.read_text(encoding="utf-8")


def load(out_dir, amp_dtype=None):
    """Return a namespace dict with Phai's V5 definitions.

    amp: bf16 when the GPU supports it, as Phai's own code chooses (AMP_DTYPE in his notebook). fp16 overflows in
    V5's EfficientMaskCrossAttn (large negative mask fill), so the V6 port's fp16 default is not used here."""
    if amp_dtype is None:
        amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    src = snapshot()
    tree = ast.parse(src)
    lines = src.splitlines()
    found = {}
    for node in tree.body:
        nm = None
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            nm = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
        if nm in NAMES:
            start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
            found[nm] = "\n".join(lines[start - 1:node.end_lineno])   # last definition wins, like the notebook
    missing = [n for n in NAMES if n not in found]
    assert not missing, missing
    ns = dict(
        __name__="phai_v5", math=math, os=os, sys=sys, tempfile=tempfile, json=json, tarfile=tarfile, time=time,
        random=random, gc=gc, shutil=shutil, Path=Path, np=np, pd=pd, sitk=sitk, torch=torch, nn=nn, F=F, Image=Image,
        tqdm=tqdm, Dataset=Dataset, DataLoader=DataLoader, transforms=transforms, tv_tensors=tv_tensors, T_v2=T_v2,
        StandardScaler=StandardScaler, AutoConfig=AutoConfig, AutoModel=AutoModel,
        EXP_NAME="07_DINOv3_ViT_Small_V5", IN_COLAB=False, auto_bs=32, auto_accum=1, HF_TOKEN="",
        DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu"), AMP_DTYPE=amp_dtype,
        IMG_MEAN=[0.485, 0.456, 0.406], IMG_STD=[0.229, 0.224, 0.225],
        # --- redirected cache outputs (never Phai's Drive folder) ---
        LOCAL_CACHE_DIR=out_dir, CACHE_TAR_PATH=out_dir / "_tar_copy.tar", MANIFEST_PATH=out_dir / "_manifest_copy.csv",
        CACHE_DIAG_PATH=out_dir / "_diag_copy.csv", CACHE_META_PATH=out_dir / "_meta_copy.json", CACHE_DIR=out_dir,
        _read_mha_safe=lambda p, tmp, tag, max_retries=5: sitk.ReadImage(str(p)),
        _copy_file_safe=lambda s, d, max_retries=5: shutil.copy(s, d) if Path(s).resolve() != Path(d).resolve() else None,
    )
    for nm in NAMES:
        exec(compile(found[nm], f"<phai_v5:{nm}>", "exec"), ns)
    ns["CFG"]["preload_ram"] = False
    ns["CFG"]["num_workers"] = 0
    return ns
