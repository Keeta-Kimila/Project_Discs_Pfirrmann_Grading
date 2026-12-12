# Snapshot of Phai's V5 notebook code cells (train_dinov3_vits16_pfirrmann_5fold_v5.ipynb), taken 2026-12-07.
# Not executed as a whole; v5_port.py pulls named definitions out of it.
import importlib, importlib.metadata as md, subprocess, sys

def _ver_tuple(v: str):
    parts = []
    for seg in v.split(".")[:3]:
        digits = "".join(ch for ch in seg if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)

def ensure_pkgs():
    to_install = []
    for pkg in ["SimpleITK", "scikit-learn", "scipy", "accelerate", "huggingface_hub", "tqdm"]:
        try:
            md.version(pkg)
        except md.PackageNotFoundError:
            to_install.append(pkg)

    for pkg, min_ver in [("transformers", "4.56.0"), ("torchvision", "0.17.0"), ("timm", "1.0.9")]:
        try:
            if _ver_tuple(md.version(pkg)) < _ver_tuple(min_ver):
                to_install.append(f"{pkg}>={min_ver}")
        except md.PackageNotFoundError:
            to_install.append(f"{pkg}>={min_ver}")

    if to_install:
        print("Installing/updating required packages:", to_install)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])
    else:
        print("✅ All required packages already meet minimum versions.")

ensure_pkgs()

import torch, torchvision, transformers, SimpleITK as sitk
from torchvision import tv_tensors
from torchvision.transforms import v2 as T_v2

print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
print(f"PyTorch      : {torch.__version__} | CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device   : {torch.cuda.get_device_name(0)}")
    print(f"VRAM (GB)    : {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"BF16 Support : {torch.cuda.is_bf16_supported()}")
print(f"Transformers : {transformers.__version__} | Torchvision: {torchvision.__version__} | SimpleITK: {sitk.__version__}")
import os, sys, gc, json, time, math, random, shutil, tarfile, zipfile, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, tv_tensors
from torchvision.transforms import v2 as T_v2

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    confusion_matrix,
)

# ============================================================
# 1) Mount Google Drive (Google Colab)
# ============================================================
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

# ============================================================
# 2) Locate Workspace Containing `merged_5fold.csv`
# ============================================================
CUSTOM_PROJECT_DIR = ""  # Optional manual override

candidate_project_dirs = [
    Path(CUSTOM_PROJECT_DIR) if CUSTOM_PROJECT_DIR else None,
    Path("/content/drive/MyDrive/1.69 Master/Computer Vision/COMVI_Project/workspaces/phai"),
    Path("/content/drive/MyDrive/COMVI_Project/workspaces/phai"),
    Path(r"G:\My Drive\1.69 Master\Computer Vision\COMVI_Project\workspaces\phai"),
    Path.cwd(),
    Path.cwd().parent,
]

PROJECT_DIR = None
for p in candidate_project_dirs:
    if p is not None and (p / "merged_5fold.csv").exists():
        PROJECT_DIR = p.resolve()
        break

if PROJECT_DIR is None:
    raise FileNotFoundError(
        "Could not locate `merged_5fold.csv`! Check Google Drive mount or set `CUSTOM_PROJECT_DIR`."
    )

# Strictly isolated V3 paths
EXP_NAME         = "07_DINOv3_ViT_Small_V5"
EXP_DIR          = PROJECT_DIR / EXP_NAME
CV_ROOT          = EXP_DIR / "cv_5fold"
SUMMARY_DIR      = CV_ROOT / "summary"
SUMMARY_PLOT_DIR = SUMMARY_DIR / "plots"
CACHE_DIR        = PROJECT_DIR / "shared_roi_cache_v3"

for d in [EXP_DIR, CV_ROOT, SUMMARY_DIR, SUMMARY_PLOT_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CUSTOM_SPIDER_RAW_DIR = "/content/drive/MyDrive/1.69 Master/Computer Vision/COMVI_Project/shared_data/raw/Spider_Dataset"

total_vram_gb = (
    torch.cuda.get_device_properties(0).total_memory / 1e9
    if torch.cuda.is_available()
    else 0.0
)
# On Colab T4 (~15.8 GB): BS=32 (accum=1) uses ~3 GB VRAM cleanly; on <12 GB GPUs: BS=16 (accum=2) -> identical EffBS=32
auto_bs = 32 if total_vram_gb >= 12.0 else 16
auto_accum = max(1, 32 // auto_bs)

# ============================================================
# 3) V3 5-Fold Experiment Configuration
# ============================================================
TAB_COLS = [
    "disc_thickness_mm",
    "disc_length_mm",
    "disc_flatness",
    "disc_area_fill_ratio",
    "disc_to_adj_vert_height_ratio",
    "disc_norm_p50",
    "disc_norm_iqr",
]

CFG = {
    "exp_name": EXP_NAME,
    "pipeline_version": "v5",
    "model_id": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "model_display": "DINOv3-ViT-Small-V5",
    "file_tag": "dinov5",
    # Shared V3 Cache
    "cache_version": "v3_spine_p2_p98_gam088_384_dualmask_morph",
    "cache_clip_low_pct": 2.0,
    "cache_clip_high_pct": 98.0,
    "cache_exclude_canal_label": 100,
    "cache_gamma": 0.88,
    "physical_slice_offset_mm": 3.3,
    # Stage A: Crisp Frozen Probe (EP + FiLM + Cosine Classifier)
    "base_epochs": 25,
    "base_lr": 1e-3,
    "base_weight_decay": 1e-2,
    "base_patience": 8,
    "base_mixup_prob": 0.0,
    # Stage B: Goldilocks Top-2 Block Fine-Tune + Gentle L2-SP
    "ft_epochs": 25,
    "ft_warmup_epochs": 2,
    "ft_unfreeze_last_n_blocks": 2,
    "ft_drop_path_rate": 0.05,
    "ft_attention_dropout": 0.05,
    "ft_backbone_lr": 3.0e-5,
    "ft_head_lr": 2.0e-4,
    "ft_weight_decay": 0.0,        # Anchored via L2-SP toward W_0 instead of 0
    "ft_l2sp_alpha": 2e-4,         # Gentle Goldilocks L2-SP (5x lighter than V4)
    "ft_head_weight_decay": 1.5e-2,
    "ft_llrd_decay": 0.85,
    "ft_patience": 8,
    "init_ft_head_from_base": True,
    "ft_mixup_prob": 0.0,
    # Train-Only Noise Robustness (Discordant radiological_gradings rows inside training split ONLY)
    "discordant_train_weight": 0.50,
    # EPCosineHeadV5 Architecture
    "img_size": 384,
    "tap_layers": [-7, -4, -1],
    "mask_pool_thresh": 0.05,
    "num_classes": 5,
    "num_ivd_levels": 10,
    "tab_cols": TAB_COLS,
    "ep_disc_queries": 4,
    "ep_ctx_queries": 2,
    "ep_q_dim": 48,
    "ep_attn_dropout": 0.05,
    "cls_proj_dim": 96,
    "head_hidden_dim": 128,
    "head_dropout": 0.20,
    "bottleneck_dropout": 0.15,
    "use_film": True,
    "cosine_init_scale": 12.0,
    "cosine_max_scale": 25.0,
    # Stage C: Patient-Spine BiGRU Sequence Refiner
    "use_stage_c_seq": True,
    "seq_d_model": 96,
    "seq_dropout": 0.30,
    "seq_epochs": 30,
    "seq_lr": 1e-3,
    "seq_weight_decay": 3e-2,
    # Loss & Loss-Guarded SWA Selection
    "loss_name": "CalibratedOrdinalLossV5",
    "focal_gamma": 1.5,
    "ordinal_loss_weight": 0.20,
    "rank_loss_weight": 0.10,
    "rank_margin_per_grade": 0.45,
    "select_loss_penalty": 0.15,
    "early_stop_gl_ratio": 1.15,
    "gl_patience": 4,
    "use_top_k_swa": True,
    "swa_top_k": 3,
    # Co-aligned TTA & Resume
    "use_tta": True,
    "folds_to_run": ["1_fold", "2_fold", "3_fold", "4_fold", "5_fold"],
    "skip_completed_folds": True,
    "resume_mid_fold": True,
    "cleanup_last_ckpt_on_fold_done": True,
    "seed": 42,
    "batch_size": auto_bs,
    "grad_accum_steps": auto_accum,
    "num_workers": 2 if (IN_COLAB or os.name != "nt") else 0,
    "grad_clip": 1.0,
    "preload_ram": True,
}

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

set_seed(CFG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

print(f"IN_COLAB    : {IN_COLAB}")
print(f"PROJECT_DIR : {PROJECT_DIR}")
print(f"EXP_DIR     : {EXP_DIR}")
print(f"CACHE_DIR   : {CACHE_DIR}")
print(f"DEVICE      : {DEVICE} (VRAM={total_vram_gb:.2f} GB) | AMP={AMP_DTYPE}")
print(f"BATCH       : {CFG['batch_size']} x accum {CFG['grad_accum_steps']} (EffBS={CFG['batch_size']*CFG['grad_accum_steps']}) | img_size={CFG['img_size']}")
from huggingface_hub import get_token, login

# Keep empty when sharing/saving; Colab Secrets (`HF_TOKEN`) or env var is checked automatically.
HF_TOKEN_MANUAL = ""

HF_TOKEN = HF_TOKEN_MANUAL.strip() or os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN and IN_COLAB:
    try:
        from google.colab import userdata
        HF_TOKEN = (userdata.get("HF_TOKEN") or "").strip()
    except Exception:
        pass
if not HF_TOKEN:
    HF_TOKEN = (get_token() or "").strip()

if HF_TOKEN:
    login(token=HF_TOKEN, add_to_git_credential=False)
    print(f"✅ Authenticated via HF_TOKEN (prefix: {HF_TOKEN[:6]}...)")
else:
    print("ℹ️ No HF_TOKEN found in Colab Secrets / env; opening interactive login...")
    login()
    HF_TOKEN = (get_token() or "").strip()
CSV_PATH = PROJECT_DIR / "merged_5fold.csv"
patient_df = pd.read_csv(CSV_PATH)

disc_records = []
for _, row in patient_df.iterrows():
    for ivd_idx in range(10):
        col = f"Pfirrman_grade_IVD_label_{ivd_idx}"
        val = row.get(col, np.nan)
        if pd.notna(val):
            grade = int(round(float(val)))
            if 1 <= grade <= 5:
                rec = {
                    "sample_id": f"{row['new_file_name']}_ivd{ivd_idx}",
                    "new_file_name": str(row["new_file_name"]),
                    "patient_id": int(row["Patient"]),
                    "ivd_label": int(ivd_idx),
                    "ivd_level_idx": int(np.clip(ivd_idx, 0, CFG["num_ivd_levels"] - 1)),
                    "mask_id": int(200 + ivd_idx),
                    "pfirrmann_grade": grade,
                    "target": grade - 1,
                    "slice_thickness": float(row.get("SliceThickness", np.nan)),
                    "spacing_between_slices": float(row.get("SpacingBetweenSlices", np.nan)),
                    "mr_acq_type": str(row.get("MRAcquisitionType", "Unknown")),
                    "manufacturer": str(row.get("Manufacturer", "Unknown")),
                    "field_strength": float(row.get("MagneticFieldStrength", np.nan)),
                    "series_desc": str(row.get("SeriesDescription", "Unknown")),
                }
                for fcol in ["1_fold", "2_fold", "3_fold", "4_fold", "5_fold"]:
                    rec[fcol] = str(row[fcol])
                disc_records.append(rec)

disc_df_all = pd.DataFrame(disc_records)
print(f"Loaded {len(patient_df)} patients -> {len(disc_df_all)} graded IVDs across all 5 folds")

val_patient_sets, test_patient_sets = {}, {}
for fcol in ["1_fold", "2_fold", "3_fold", "4_fold", "5_fold"]:
    tr_p = set(disc_df_all[disc_df_all[fcol] == "training"]["patient_id"])
    va_p = set(disc_df_all[disc_df_all[fcol] == "validation"]["patient_id"])
    te_p = set(disc_df_all[disc_df_all[fcol] == "test"]["patient_id"])
    assert len(tr_p & va_p) == 0 and len(tr_p & te_p) == 0 and len(va_p & te_p) == 0, f"Leakage in {fcol}!"
    val_patient_sets[fcol] = va_p
    test_patient_sets[fcol] = te_p
    print(
        f"  {fcol}: Train={len(tr_p):3d} pts ({(disc_df_all[fcol]=='training').sum():4d} discs) | "
        f"Val={len(va_p):2d} pts ({(disc_df_all[fcol]=='validation').sum():3d} discs) | "
        f"Test={len(te_p):2d} pts ({(disc_df_all[fcol]=='test').sum():3d} discs)"
    )

for i in range(1, 6):
    assert test_patient_sets[f"{i}_fold"] == test_patient_sets["1_fold"], "Test sets differ across folds!"
    for j in range(i + 1, 6):
        assert len(val_patient_sets[f"{i}_fold"] & val_patient_sets[f"{j}_fold"]) == 0, f"Val overlap {i} vs {j}!"

oof_union = set().union(*val_patient_sets.values())
print(f"✅ All 5 folds verified: 0 patient leakage | fixed test={len(test_patient_sets['1_fold'])} pts | OOF union={len(oof_union)} pts")

rad_candidates = [
    PROJECT_DIR.parent.parent / "shared_data" / "raw" / "Spider_Dataset" / "radiological_gradings.csv",
    Path("/content/drive/MyDrive/1.69 Master/Computer Vision/COMVI_Project/shared_data/raw/Spider_Dataset/radiological_gradings.csv"),
]
RAD_CSV_PATH = next((p for p in rad_candidates if p.exists()), None)
DISCORDANT_KEYS = set()
if RAD_CSV_PATH is not None:
    rad_df = pd.read_csv(RAD_CSV_PATH)
    disc_sub = rad_df[(rad_df["Pfirrman grade"] <= 2) & (rad_df["Disc narrowing"] == 1)]
    DISCORDANT_KEYS = set(zip(disc_sub["Patient"].astype(int), disc_sub["IVD label"].astype(int)))
    print(f"🔎 Train-only noise downweight keys loaded: {len(DISCORDANT_KEYS)} global discordant discs (val/test strictly weight=1.0)")
else:
    print("ℹ️ radiological_gradings.csv not found; using uniform weight=1.0 for all training discs.")
import SimpleITK as sitk

MANIFEST_PATH   = CACHE_DIR / "roi_manifest.csv"
CACHE_META_PATH = CACHE_DIR / "cache_meta.json"
CACHE_DIAG_PATH = CACHE_DIR / "cache_diagnostics.csv"
CACHE_TAR_PATH  = CACHE_DIR / "rois_v3.tar"
LOCAL_CACHE_DIR = Path(tempfile.gettempdir()) / "spider_v3_cache"


def _refresh_drive_dir(path: Path):
    try:
        os.listdir(str(path.parent))
    except Exception:
        pass
    if IN_COLAB and not Path("/content/drive/MyDrive").exists():
        try:
            from google.colab import drive
            drive.mount("/content/drive", force_remount=False)
        except Exception:
            pass


def _copy_file_safe(src: Path, dst: Path, max_retries: int = 5):
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(src, "rb") as f_in, open(dst, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out, length=4 * 1024 * 1024)
            return
        except Exception as e:
            last_err = e
            _refresh_drive_dir(dst)
            _refresh_drive_dir(src)
            if attempt < max_retries:
                time.sleep(min(10.0, 2.0 * attempt))
    raise last_err


def _torch_save_safe(payload: dict, dst_path: Path):
    tmp_ckpt = Path(tempfile.gettempdir()) / f"tmp_{dst_path.name}"
    torch.save(payload, tmp_ckpt)
    _copy_file_safe(tmp_ckpt, dst_path)
    try:
        tmp_ckpt.unlink()
    except Exception:
        pass


def _read_mha_safe(src_path: Path, tmp_dir: Path, tag: str, max_retries: int = 5):
    if not IN_COLAB or str(src_path).startswith(tempfile.gettempdir()):
        return sitk.ReadImage(str(src_path))
    last_err = None
    for attempt in range(1, max_retries + 1):
        local_tmp = tmp_dir / f"{tag}_{src_path.name}"
        try:
            if not src_path.exists():
                _refresh_drive_dir(src_path)
            _copy_file_safe(src_path, local_tmp, max_retries=2)
            return sitk.ReadImage(str(local_tmp))
        except Exception as e:
            last_err = e
            print(f"⚠️ [Retry {attempt}/{max_retries}] Error reading `{src_path.name}`: {e}", flush=True)
            _refresh_drive_dir(src_path)
            if attempt < max_retries:
                time.sleep(min(10.0, 2.0 * attempt))
        finally:
            if local_tmp.exists():
                try:
                    local_tmp.unlink()
                except Exception:
                    pass
    raise last_err


def _find_spider_root() -> Path | None:
    candidates = [
        Path(CUSTOM_SPIDER_RAW_DIR) if CUSTOM_SPIDER_RAW_DIR else None,
        PROJECT_DIR.parent.parent / "shared_data" / "raw" / "Spider_Dataset",
        Path("/content/drive/MyDrive/1.69 Master/Computer Vision/COMVI_Project/shared_data/raw/Spider_Dataset"),
        Path("/content/drive/MyDrive/COMVI_Project/shared_data/raw/Spider_Dataset"),
        Path(r"G:\My Drive\1.69 Master\Computer Vision\COMVI_Project\shared_data\raw\Spider_Dataset"),
    ]
    for c in candidates:
        if c is not None and c.exists():
            return c
    return None


def prepare_local_spider_mhas(needed_stems: set[str]):
    raw_root = _find_spider_root()
    if raw_root is None:
        return None, None, None

    img_zip = raw_root / "images.zip"
    msk_zip = raw_root / "masks.zip"
    local_raw = Path(tempfile.gettempdir()) / "spider_v3_raw"
    local_img_dir = local_raw / "images"
    local_msk_dir = local_raw / "masks"

    if IN_COLAB and img_zip.exists() and msk_zip.exists():
        try:
            local_img_dir.mkdir(parents=True, exist_ok=True)
            local_msk_dir.mkdir(parents=True, exist_ok=True)
            local_zips = Path(tempfile.gettempdir()) / "spider_v3_zips"
            local_zips.mkdir(parents=True, exist_ok=True)
            for z_src, out_dir, lbl in [(msk_zip, local_msk_dir, "masks.zip"), (img_zip, local_img_dir, "images.zip")]:
                existing = {p.stem for p in out_dir.glob("*.mha")}
                if needed_stems.issubset(existing):
                    print(f"✅ Local staging already has all {len(needed_stems)} {lbl} files.")
                    continue
                z_local = local_zips / lbl
                t_z = time.time()
                print(f"📦 Copying {lbl} ({z_src.stat().st_size / 1e9:.2f} GB) to local SSD...", flush=True)
                _copy_file_safe(z_src, z_local)
                print(f"   ↳ Copied in {time.time() - t_z:.1f}s; extracting needed `.mha` files...", flush=True)
                with zipfile.ZipFile(z_local, "r") as zf:
                    for member in zf.namelist():
                        if member.endswith(".mha") and Path(member).stem in needed_stems:
                            dst = out_dir / f"{Path(member).stem}.mha"
                            with zf.open(member) as src_f, open(dst, "wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f, length=4 * 1024 * 1024)
                z_local.unlink(missing_ok=True)
            shutil.rmtree(local_zips, ignore_errors=True)
            return local_img_dir, local_msk_dir, local_raw
        except Exception as e:
            print(f"⚠️ Zip staging fallback ({e}); reading directly from folders.", flush=True)

    for img_d, msk_d in [
        (raw_root / "images" / "images", raw_root / "masks" / "masks"),
        (raw_root / "images", raw_root / "masks"),
    ]:
        if img_d.exists() and msk_d.exists():
            print(f"📂 Using raw SPIDER Dataset folders: images={img_d} | masks={msk_d}", flush=True)
            return img_d, msk_d, None
    return None, None, None


def orient_spider_pair(img_sitk, msk_sitk):
    img_or = sitk.DICOMOrient(img_sitk, "PIR")
    try:
        msk_or = sitk.DICOMOrient(msk_sitk, "PIR")
        if msk_or.GetSize() != img_or.GetSize():
            raise ValueError("Mask size mismatch after PIR orient")
    except Exception:
        msk_fixed = sitk.Image(msk_sitk)
        msk_fixed.CopyInformation(img_sitk)
        msk_or = sitk.DICOMOrient(msk_fixed, "PIR")
    return img_or, msk_or


def crop_square_with_pad_hwc(arr_hwc: np.ndarray, cy: float, cx: float, side: int) -> np.ndarray:
    H, W, C = arr_hwc.shape
    half = side / 2.0
    y1, x1 = int(round(cy - half)), int(round(cx - half))
    y2, x2 = y1 + side, x1 + side
    canvas = np.zeros((side, side, C), dtype=arr_hwc.dtype)
    sy1, sy2 = max(0, y1), min(H, y2)
    sx1, sx2 = max(0, x1), min(W, x2)
    dy1, dx1 = sy1 - y1, sx1 - x1
    dy2, dx2 = dy1 + (sy2 - sy1), dx1 + (sx2 - sx1)
    if sy2 > sy1 and sx2 > sx1:
        canvas[dy1:dy2, dx1:dx2, :] = arr_hwc[sy1:sy2, sx1:sx2, :]
    return canvas


def compute_spine_anchored_norm_v3(vol: np.ndarray, msk: np.ndarray):
    canal_lbl = int(CFG["cache_exclude_canal_label"])
    lo_pct = float(CFG["cache_clip_low_pct"])
    hi_pct = float(CFG["cache_clip_high_pct"])

    fg_mask = vol > 0
    fg = vol[fg_mask]
    global_p1, global_p99 = (
        tuple(float(v) for v in np.percentile(fg, [1.0, 99.0])) if fg.size > 0 else (0.0, 1.0)
    )
    canal_mask = (msk == canal_lbl) & fg_mask
    canal_p50 = float(np.median(vol[canal_mask])) if canal_mask.any() else float("nan")

    spine_body_mask = (msk > 0) & (msk != canal_lbl) & fg_mask
    if int(spine_body_mask.sum()) >= 100:
        ref_vals = vol[spine_body_mask]
        norm_source = "spine_body_fg"
    else:
        ref_vals = fg
        norm_source = "fallback_fg"

    if ref_vals.size > 0:
        p_lo, p_hi = [float(v) for v in np.percentile(ref_vals, [lo_pct, hi_pct])]
        if p_hi <= p_lo:
            norm_source = "fallback_fg_minmax"
            p_lo, p_hi = float(ref_vals.min()), float(ref_vals.max()) + 1e-5
    else:
        p_lo, p_hi = 0.0, 1.0

    assert p_lo >= 0.0, f"Negative spine_p_lo detected: {p_lo}"
    vol_norm = np.clip((vol - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0)
    stats = {
        "norm_source": norm_source,
        "has_canal_100": bool(canal_mask.any()),
        "spine_voxels": int(spine_body_mask.sum()),
        "spine_p_lo": round(p_lo, 3),
        "spine_p_hi": round(p_hi, 3),
        "canal_p50": round(canal_p50, 3) if not math.isnan(canal_p50) else np.nan,
        "global_p1": round(global_p1, 3),
        "global_p99": round(global_p99, 3),
    }
    return vol_norm, stats


def compute_disc_morphology(
    vol_gam_mid: np.ndarray,
    msk_mid: np.ndarray,
    disc_mid: np.ndarray,
    spacing_x: float,
    spacing_y: float,
) -> dict:
    """
    Rotation- and scanner-invariant disc geometry + normalized intradiscal statistics.
    Never uses sequence metadata (`is_3d_space`, TR, TE) or CSF brightness ratio.
    """
    ys, xs = np.where(disc_mid)
    area_px = float(ys.size)
    h_box = float(ys.max() - ys.min() + 1)
    w_box = float(xs.max() - xs.min() + 1)
    fill_ratio = float(area_px / max(h_box * w_box, 1.0))

    if area_px >= 6:
        pts_mm = np.column_stack([ys * spacing_y, xs * spacing_x])
        pts_c = pts_mm - pts_mm.mean(axis=0, keepdims=True)
        cov = np.cov(pts_c, rowvar=False)
        evals = np.linalg.eigvalsh(cov)
        floor_var = (0.25 * min(spacing_y, spacing_x)) ** 2
        lam_minor = max(float(evals[0]), floor_var)
        lam_major = max(float(evals[1]), lam_minor)
        disc_thickness_mm = 4.0 * math.sqrt(lam_minor)
        disc_length_mm = 4.0 * math.sqrt(lam_major)
    else:
        disc_thickness_mm = max(h_box * spacing_y, min(spacing_y, spacing_x))
        disc_length_mm = max(w_box * spacing_x, disc_thickness_mm)

    disc_flatness = disc_thickness_mm / max(disc_length_mm, 1e-3)

    # Spatial search for adjacent vertebral bodies (0 < lbl < 100) along PIR S-I (Y) axis
    cy_d, cx_d = float(ys.mean()), float(xs.mean())
    sup_cand, inf_cand = [], []
    for vl in np.unique(msk_mid):
        vl_i = int(vl)
        if not (0 < vl_i < 100):
            continue
        vy, vx = np.where(msk_mid == vl_i)
        if vy.size < 10:
            continue
        cy_v, cx_v = float(vy.mean()), float(vx.mean())
        if abs(cx_v - cx_d) > max(1.5 * w_box, 60.0):
            continue
        vh_mm = float(vy.max() - vy.min() + 1) * spacing_y
        dist_y = abs(cy_v - cy_d)
        (sup_cand if cy_v < cy_d else inf_cand).append((dist_y, vh_mm))

    adj_heights = []
    if sup_cand:
        sup_cand.sort(key=lambda t: t[0])
        adj_heights.append(sup_cand[0][1])
    if inf_cand:
        inf_cand.sort(key=lambda t: t[0])
        adj_heights.append(inf_cand[0][1])

    mean_vh = float(np.mean(adj_heights)) if adj_heights else max(disc_thickness_mm * 3.0, 1.0)
    disc_to_vert_h = disc_thickness_mm / max(mean_vh, 1e-3)

    disc_vals = vol_gam_mid[disc_mid]
    if disc_vals.size > 0:
        p25, p50, p75 = [float(v) for v in np.percentile(disc_vals, [25.0, 50.0, 75.0])]
        disc_norm_p50 = p50
        disc_norm_iqr = max(0.0, p75 - p25)
    else:
        disc_norm_p50, disc_norm_iqr = 0.0, 0.0

    return {
        "disc_thickness_mm": round(float(disc_thickness_mm), 4),
        "disc_length_mm": round(float(disc_length_mm), 4),
        "disc_flatness": round(float(disc_flatness), 4),
        "disc_area_fill_ratio": round(float(fill_ratio), 4),
        "disc_to_adj_vert_height_ratio": round(float(disc_to_vert_h), 4),
        "disc_norm_p50": round(float(disc_norm_p50), 4),
        "disc_norm_iqr": round(float(disc_norm_iqr), 4),
    }


def extract_and_cache_rois_v3(df_discs: pd.DataFrame, img_dir: Path, msk_dir: Path, cache_dir: Path):
    local_roi_dir = LOCAL_CACHE_DIR / "rois"
    local_msk_dir = LOCAL_CACHE_DIR / "masks"
    local_roi_dir.mkdir(parents=True, exist_ok=True)
    local_msk_dir.mkdir(parents=True, exist_ok=True)
    tmp_mha_dir = Path(tempfile.gettempdir()) / "spider_v3_mha_tmp"
    tmp_mha_dir.mkdir(parents=True, exist_ok=True)

    gamma_v3 = float(CFG["cache_gamma"])
    sz_v3 = int(CFG["img_size"])
    records, diag_rows, skipped = [], [], []
    local_ram_data = {}

    for fname, group in tqdm(df_discs.groupby("new_file_name"), desc="Extracting V3 384x384 ROIs & Dual Masks"):
        img_path, msk_path = img_dir / f"{fname}.mha", msk_dir / f"{fname}.mha"
        if not img_path.exists() or not msk_path.exists():
            for _, r in group.iterrows():
                skipped.append((r["sample_id"], "missing_mha"))
            continue

        img_sitk = _read_mha_safe(img_path, tmp_mha_dir, tag="img")
        msk_sitk = _read_mha_safe(msk_path, tmp_mha_dir, tag="msk")
        img_or, msk_or = orient_spider_pair(img_sitk, msk_sitk)
        spacing_x, spacing_y, spacing_z = [float(s) for s in img_or.GetSpacing()]
        vol = sitk.GetArrayFromImage(img_or).astype(np.float32)
        msk = sitk.GetArrayFromImage(msk_or).astype(np.int32)

        vol_norm, norm_stats = compute_spine_anchored_norm_v3(vol, msk)
        vol_gam = np.power(np.clip(vol_norm, 0.0, 1.0), gamma_v3)
        Z = vol_gam.shape[0]
        delta = max(1, int(round(CFG["physical_slice_offset_mm"] / max(spacing_z, 0.5))))

        first_row = group.iloc[0]
        diag_rows.append({
            "new_file_name": fname,
            "mr_acq_type": str(first_row["mr_acq_type"]),
            "spacing_x_mha": round(spacing_x, 4),
            "spacing_y_mha": round(spacing_y, 4),
            "spacing_z_mha": round(spacing_z, 4),
            "z_delta": int(delta),
            **norm_stats,
        })

        unique_labels = set(np.unique(msk).tolist())
        for _, r in group.iterrows():
            mask_id = int(r["mask_id"])
            if mask_id not in unique_labels:
                skipped.append((r["sample_id"], f"mask_id_{mask_id}_absent"))
                continue
            disc_mask_3d = (msk == mask_id)
            z_hits = np.where(disc_mask_3d.any(axis=(1, 2)))[0]
            if z_hits.size == 0:
                skipped.append((r["sample_id"], f"empty_mask_{mask_id}"))
                continue

            z_mid = int(round(float(np.median(z_hits))))
            z_indices = [int(np.clip(z_mid + off, 0, Z - 1)) for off in (-delta, 0, delta)]
            union_2d = disc_mask_3d[min(z_indices) : max(z_indices) + 1].any(axis=0)
            disc_mid = disc_mask_3d[z_mid] if disc_mask_3d[z_mid].any() else union_2d

            ys, xs = np.where(union_2d)
            if ys.size == 0:
                ys, xs = np.where(disc_mid)
            h_box = int(ys.max() - ys.min() + 1)
            w_box = int(xs.max() - xs.min() + 1)
            cy, cx = (ys.min() + ys.max()) / 2.0, (xs.min() + xs.max()) / 2.0
            side = int(round(max(w_box * 1.35, h_box * 2.50, 32)))

            # RGB 2.5D crop (Formula B: Spine [p2, p98] + Gamma 0.88)
            stack_hwc = np.stack([vol_gam[z] for z in z_indices], axis=-1)
            crop_hwc = crop_square_with_pad_hwc(stack_hwc, cy, cx, side)
            crop_u8 = np.clip(crop_hwc * 255.0, 0, 255).astype(np.uint8)
            pil_rgb = Image.fromarray(crop_u8, mode="RGB").resize((sz_v3, sz_v3), Image.Resampling.BICUBIC)

            # Dual co-aligned bitmask (bit0=disc, bit1=spine_ctx excluding zero-pad & target disc)
            ctx_2d = ((msk[z_mid] > 0) & (msk[z_mid] != mask_id) & (vol[z_mid] > 0))
            dm_crop = crop_square_with_pad_hwc(union_2d[:, :, None].astype(np.uint8), cy, cx, side)[:, :, 0]
            cm_crop = crop_square_with_pad_hwc(ctx_2d[:, :, None].astype(np.uint8), cy, cx, side)[:, :, 0]
            pack_crop = (dm_crop > 0).astype(np.uint8) | (((cm_crop > 0).astype(np.uint8)) << 1)
            pil_msk = Image.fromarray(pack_crop, mode="L").resize((sz_v3, sz_v3), Image.Resampling.NEAREST)

            roi_rel = f"rois/{r['sample_id']}.png"
            msk_rel = f"masks/{r['sample_id']}.png"
            pil_rgb.save(LOCAL_CACHE_DIR / roi_rel)
            pil_msk.save(LOCAL_CACHE_DIR / msk_rel)

            if CFG["preload_ram"]:
                local_ram_data[roi_rel] = (
                    np.asarray(pil_rgb, dtype=np.uint8),
                    np.asarray(pil_msk, dtype=np.uint8),
                )

            morph = compute_disc_morphology(vol_gam[z_mid], msk[z_mid], disc_mid, spacing_x, spacing_y)
            rec = r.to_dict()
            rec.update({
                "roi_rel_path": roi_rel,
                "mask_rel_path": msk_rel,
                "z_mid": z_mid,
                "z_delta": delta,
                "spacing_z_mha": round(spacing_z, 4),
                "crop_side_px": side,
                "norm_source": norm_stats["norm_source"],
                **morph,
            })
            records.append(rec)

    shutil.rmtree(tmp_mha_dir, ignore_errors=True)

    manifest_df = pd.DataFrame(records)
    diag_df = pd.DataFrame(diag_rows)
    assert float(diag_df["spine_p_lo"].min()) >= 0.0, "Negative spine_p_lo assertion failed!"
    assert not manifest_df[TAB_COLS].isna().any().any(), "NaN detected in morphological tabular features!"

    local_manifest = LOCAL_CACHE_DIR / "roi_manifest.csv"
    local_diag = LOCAL_CACHE_DIR / "cache_diagnostics.csv"
    manifest_df.to_csv(local_manifest, index=False)
    diag_df.to_csv(local_diag, index=False)

    local_tar = LOCAL_CACHE_DIR / "rois_v3.tar"
    with tarfile.open(local_tar, "w") as tf:
        for p in sorted(local_roi_dir.glob("*.png")):
            tf.add(p, arcname=f"rois/{p.name}")
        for p in sorted(local_msk_dir.glob("*.png")):
            tf.add(p, arcname=f"masks/{p.name}")

    meta_payload = {
        "version": CFG["cache_version"],
        "img_size": sz_v3,
        "gamma": gamma_v3,
        "clip_low_pct": CFG["cache_clip_low_pct"],
        "clip_high_pct": CFG["cache_clip_high_pct"],
        "exclude_canal_label": CFG["cache_exclude_canal_label"],
        "physical_slice_offset_mm": CFG["physical_slice_offset_mm"],
        "min_spine_p_lo": float(diag_df["spine_p_lo"].min()),
        "n_volumes": int(len(diag_df)),
        "n_discs": int(len(manifest_df)),
        "n_skipped": int(len(skipped)),
    }
    local_meta = LOCAL_CACHE_DIR / "cache_meta.json"
    with open(local_meta, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    print(f"💾 Syncing V3 cache tar ({local_tar.stat().st_size / 1e6:.1f} MB) + metadata to Drive...", flush=True)
    _copy_file_safe(local_tar, CACHE_TAR_PATH)
    _copy_file_safe(local_manifest, MANIFEST_PATH)
    _copy_file_safe(local_diag, CACHE_DIAG_PATH)
    _copy_file_safe(local_meta, CACHE_META_PATH)
    if skipped:
        local_skip = LOCAL_CACHE_DIR / "skipped_discs.csv"
        pd.DataFrame(skipped, columns=["sample_id", "reason"]).to_csv(local_skip, index=False)
        _copy_file_safe(local_skip, cache_dir / "skipped_discs.csv")

    print(f"✅ Built V3 cache: {len(manifest_df)} discs across {len(diag_df)} volumes | min(spine_p_lo)={diag_df['spine_p_lo'].min():.2f}")
    return manifest_df, local_ram_data


cache_ready = False
RAM_DATA_CACHE = {}
CACHE_READ_DIR = CACHE_DIR

if MANIFEST_PATH.exists() and CACHE_META_PATH.exists():
    meta_disk = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    cached_df = pd.read_csv(MANIFEST_PATH)
    if meta_disk.get("version") == CFG["cache_version"] and len(cached_df) > 1400:
        if CACHE_TAR_PATH.exists():
            cache_ready = True
            print(f"✅ Found valid V3 tar bundle: {len(cached_df)} discs at {CACHE_TAR_PATH}")
            LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            local_tar = LOCAL_CACHE_DIR / "rois_v3.tar"
            if not (LOCAL_CACHE_DIR / cached_df["roi_rel_path"].iloc[0]).exists():
                _copy_file_safe(CACHE_TAR_PATH, local_tar)
                with tarfile.open(local_tar, "r") as tf:
                    tf.extractall(LOCAL_CACHE_DIR)
            CACHE_READ_DIR = LOCAL_CACHE_DIR
        elif cached_df["roi_rel_path"].head(10).apply(lambda p: (CACHE_DIR / p).exists()).all():
            cache_ready = True
            print(f"✅ Found valid V3 folder cache: {len(cached_df)} discs at {CACHE_DIR}")

if not cache_ready:
    needed_stems = set(disc_df_all["new_file_name"].astype(str).unique())
    img_dir, msk_dir, staged_root = prepare_local_spider_mhas(needed_stems)
    if img_dir is None:
        raise FileNotFoundError("V3 cache missing and raw SPIDER `.mha` / `.zip` files not found.")
    df_tmp = disc_df_all.copy()
    df_tmp["split"] = df_tmp["1_fold"]
    cached_df, RAM_DATA_CACHE = extract_and_cache_rois_v3(df_tmp, img_dir, msk_dir, CACHE_DIR)
    CACHE_READ_DIR = LOCAL_CACHE_DIR
    if staged_root is not None:
        shutil.rmtree(staged_root, ignore_errors=True)

if CACHE_DIAG_PATH.exists():
    diag_disk = pd.read_csv(CACHE_DIAG_PATH)
    assert float(diag_disk["spine_p_lo"].min()) >= 0.0, "Corrupt negative spine_p_lo in cache!"
    print(f"🔎 Normalization audit: min(spine_p_lo)={diag_disk['spine_p_lo'].min():.2f} across {len(diag_disk)} scans (BUG A fixed!)")

patient_fold_map = patient_df.set_index("new_file_name")[["1_fold", "2_fold", "3_fold", "4_fold", "5_fold"]].to_dict(orient="index")
for fcol in ["1_fold", "2_fold", "3_fold", "4_fold", "5_fold"]:
    cached_df[fcol] = cached_df["new_file_name"].map(lambda fn, fc=fcol: patient_fold_map[fn][fc])
cached_df["ivd_level_idx"] = cached_df["ivd_label"].astype(int).clip(0, CFG["num_ivd_levels"] - 1)

if CFG["preload_ram"] and len(RAM_DATA_CACHE) < len(cached_df):
    for _, r in tqdm(cached_df.iterrows(), total=len(cached_df), desc="Preloading V3 ROIs + Masks into RAM"):
        roi_rel = r["roi_rel_path"]
        msk_rel = r["mask_rel_path"]
        with Image.open(CACHE_READ_DIR / roi_rel) as im_r, Image.open(CACHE_READ_DIR / msk_rel) as im_m:
            RAM_DATA_CACHE[roi_rel] = (
                np.asarray(im_r.convert("RGB"), dtype=np.uint8),
                np.asarray(im_m.convert("L"), dtype=np.uint8),
            )
print(f"✅ Ready in RAM: {len(RAM_DATA_CACHE)} V3 samples @ {CFG['img_size']}x{CFG['img_size']}")
def show_v3_sanity_check():
    targets = ["234_t2_ivd1", "234_t2_ivd3", "122_t2_ivd1", "53_t2_ivd8"]
    sub = cached_df[cached_df["sample_id"].isin(targets)].copy()
    if sub.empty:
        sub = cached_df.head(4).copy()

    print("=== V3 Morphology & Normalized Texture Check ===")
    print(sub[["sample_id", "mr_acq_type", "pfirrmann_grade", "disc_thickness_mm", "disc_flatness", "disc_to_adj_vert_height_ratio", "disc_norm_p50"]].to_string(index=False))

    n = len(sub)
    fig, axes = plt.subplots(2, n, figsize=(4.0 * n, 7.2))
    if n == 1:
        axes = axes[:, None]
    for col_i, (_, row) in enumerate(sub.iterrows()):
        rgb, mpack = RAM_DATA_CACHE.get(row["roi_rel_path"], (None, None))
        if rgb is None:
            rgb = np.asarray(Image.open(CACHE_READ_DIR / row["roi_rel_path"]).convert("RGB"), dtype=np.uint8)
            mpack = np.asarray(Image.open(CACHE_READ_DIR / row["mask_rel_path"]).convert("L"), dtype=np.uint8)
        dm = (mpack & 1) > 0
        cm = ((mpack >> 1) & 1) > 0

        axes[0, col_i].imshow(rgb)
        axes[0, col_i].set_title(f"{row['sample_id']} ({row['mr_acq_type']})\nG{row['pfirrmann_grade']} | thick={row['disc_thickness_mm']:.1f}mm", fontsize=9, fontweight="bold")
        axes[0, col_i].axis("off")

        ov = rgb.astype(np.float32) / 255.0
        ov[dm, 0] = np.clip(ov[dm, 0] + 0.45, 0, 1)
        ov[cm, 2] = np.clip(ov[cm, 2] + 0.35, 0, 1)
        axes[1, col_i].imshow(ov)
        axes[1, col_i].set_title(f"Red=Disc | Cyan=Ctx | h_ratio={row['disc_to_adj_vert_height_ratio']:.2f}", fontsize=9)
        axes[1, col_i].axis("off")

    plt.suptitle("V3 Cache Sanity Check: 384x384 Formula B + Co-Aligned Dual Masks", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(SUMMARY_PLOT_DIR / "00_v3_roi_sanity_check.png", dpi=180, bbox_inches="tight")
    plt.show(); plt.close(fig)

show_v3_sanity_check()
class AddGaussianNoise:
    def __init__(self, std: float = 0.012, p: float = 0.25):
        self.std = float(std)
        self.p = float(p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            return torch.clamp(tensor + torch.randn_like(tensor) * self.std, 0.0, 1.0)
        return tensor


class SPIDERDiscV5Dataset(Dataset):
    '''Anatomy-safe dataset (NO HorizontalFlip!) with optional train-only discordant sample weights.'''
    def __init__(
        self,
        df: pd.DataFrame,
        cache_dir: Path,
        tab_norm_arr: np.ndarray,
        img_mean: list[float],
        img_std: list[float],
        is_train: bool,
        ram_cache: dict | None = None,
        sample_weights: np.ndarray | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.cache_dir = cache_dir
        self.tab_arr = tab_norm_arr.astype(np.float32)
        self.ivd_arr = self.df["ivd_level_idx"].to_numpy(dtype=np.int64)
        self.targets = self.df["target"].to_numpy(dtype=np.int64)
        self.ram_cache = ram_cache
        self.is_train = bool(is_train)
        if sample_weights is not None:
            self.sample_weights = sample_weights.astype(np.float32)
        else:
            self.sample_weights = np.ones(len(self.df), dtype=np.float32)

        self.joint_geom_tf = T_v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.92, 1.08)) if self.is_train else None
        self.jitter_tf = T_v2.ColorJitter(brightness=0.10, contrast=0.10) if self.is_train else None
        self.blur_tf = transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.7))], p=0.15) if self.is_train else None
        self.noise_tf = AddGaussianNoise(std=0.012, p=0.25) if self.is_train else None
        self.norm_tf = transforms.Normalize(mean=img_mean, std=img_std)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        rel_p = row["roi_rel_path"]
        if self.ram_cache is not None and rel_p in self.ram_cache:
            rgb_u8, mpack_u8 = self.ram_cache[rel_p]
        else:
            with Image.open(self.cache_dir / rel_p) as ir, Image.open(self.cache_dir / row["mask_rel_path"]) as im:
                rgb_u8 = np.asarray(ir.convert("RGB"), dtype=np.uint8)
                mpack_u8 = np.asarray(im.convert("L"), dtype=np.uint8)

        img_t = torch.from_numpy(rgb_u8.copy()).permute(2, 0, 1)
        dm_t = torch.from_numpy((mpack_u8 & 1).copy())[None, :, :]
        cm_t = torch.from_numpy(((mpack_u8 >> 1) & 1).copy())[None, :, :]

        if self.is_train:
            img_tv, dm_tv, cm_tv = self.joint_geom_tf(tv_tensors.Image(img_t), tv_tensors.Mask(dm_t), tv_tensors.Mask(cm_t))
            img_tv = self.jitter_tf(img_tv)
            img_f = self.noise_tf(self.blur_tf(img_tv.as_subclass(torch.Tensor).float() / 255.0))
            dm_f = dm_tv.as_subclass(torch.Tensor).float()
            cm_f = cm_tv.as_subclass(torch.Tensor).float()
        else:
            img_f = img_t.float() / 255.0
            dm_f = dm_t.float()
            cm_f = cm_t.float()

        return (
            self.norm_tf(img_f),
            dm_f,
            cm_f,
            torch.from_numpy(self.tab_arr[idx]),
            int(self.ivd_arr[idx]),
            int(self.targets[idx]),
            float(self.sample_weights[idx]),
        )


class CalibratedOrdinalLossV5(nn.Module):
    def __init__(
        self,
        class_weights: torch.Tensor,
        focal_gamma: float = 1.5,
        ordinal_weight: float = 0.20,
        rank_weight: float = 0.10,
        margin_per_grade: float = 0.45,
        num_classes: int = 5,
    ):
        super().__init__()
        self.register_buffer("class_weights", class_weights.float())
        self.focal_gamma = float(focal_gamma)
        self.ordinal_weight = float(ordinal_weight)
        self.rank_weight = float(rank_weight)
        self.margin_per_grade = float(margin_per_grade)
        self.num_classes = int(num_classes)
        self.register_buffer("rank_idx", torch.arange(num_classes, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, sample_weights: torch.Tensor | None = None) -> torch.Tensor:
        logits_f = logits.float()
        sw = sample_weights.float().clamp(min=1e-4) if sample_weights is not None else torch.ones(logits_f.size(0), device=logits_f.device, dtype=torch.float32)
        sw_norm = sw / sw.mean().clamp(min=1e-6)

        ce = F.cross_entropy(logits_f, targets.long(), reduction="none")
        probs = F.softmax(logits_f, dim=-1)
        pt = probs.gather(1, targets.long().unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        alpha_t = self.class_weights[targets.long()]
        focal = (alpha_t * ((1.0 - pt) ** self.focal_gamma) * ce * sw_norm).mean()

        expected_grade = (probs * self.rank_idx.unsqueeze(0)).sum(dim=-1)
        loss = focal
        if self.ordinal_weight > 0:
            ord_vec = F.smooth_l1_loss(expected_grade, targets.float(), beta=0.5, reduction="none")
            loss = loss + self.ordinal_weight * (ord_vec * sw_norm).mean()

        if self.rank_weight > 0 and logits_f.size(0) > 1:
            diff_y = targets.float().unsqueeze(1) - targets.float().unsqueeze(0)
            valid = diff_y > 0.5
            if valid.any():
                diff_exp = expected_grade.unsqueeze(1) - expected_grade.unsqueeze(0)
                pair_w = torch.sqrt(sw.unsqueeze(1) * sw.unsqueeze(0))
                pair_loss = F.relu(self.margin_per_grade * diff_y - diff_exp) * pair_w
                loss = loss + self.rank_weight * (pair_loss[valid].sum() / pair_w[valid].sum().clamp(min=1e-6))
        return loss


class OptimizedRounder:
    '''Powell ordinal threshold optimizer (supports 1D expected_grade or 2D probs).'''

    def __init__(self, init_thresholds=(1.5, 2.5, 3.5, 4.5)):
        self.init_thresholds = np.array(init_thresholds, dtype=np.float64)
        self.coef_ = self.init_thresholds.copy()

    @property
    def thresholds_(self) -> np.ndarray:
        return self.coef_

    @staticmethod
    def _to_cont(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 5:
            return (arr * np.arange(1, 6, dtype=np.float64)[None, :]).sum(axis=1)
        return arr

    @staticmethod
    def _apply(x_cont: np.ndarray, th: np.ndarray) -> np.ndarray:
        return np.digitize(x_cont, np.sort(th)) + 1

    def _loss(self, th: np.ndarray, x_cont: np.ndarray, y_true: np.ndarray) -> float:
        return -float(cohen_kappa_score(y_true, self._apply(x_cont, th), weights="quadratic"))

    def fit(self, y_or_probs: np.ndarray, x_or_y: np.ndarray) -> "OptimizedRounder":
        a1, a2 = np.asarray(y_or_probs), np.asarray(x_or_y)
        if a1.ndim == 2 and a1.shape[1] == 5:
            x_cont, y_true = self._to_cont(a1), a2.astype(int)
        else:
            y_true, x_cont = a1.astype(int), self._to_cont(a2)
        if len(np.unique(y_true)) < 2:
            return self
        res = minimize(
            self._loss,
            self.coef_,
            args=(x_cont, y_true),
            method="Powell",
            options={"maxiter": 600},
        )
        self.coef_ = np.sort(res.x)
        return self

    def predict(self, x_or_probs: np.ndarray) -> np.ndarray:
        return self._apply(self._to_cont(x_or_probs), self.coef_)


def lins_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = y_true.astype(np.float64), y_pred.astype(np.float64)
    if np.var(yt) < 1e-12 and np.var(yp) < 1e-12:
        return 1.0
    cov = np.mean((yt - np.mean(yt)) * (yp - np.mean(yp)))
    denom = np.var(yt) + np.var(yp) + (np.mean(yt) - np.mean(yp)) ** 2
    return float((2.0 * cov) / denom) if denom > 1e-12 else 0.0


def compute_ece(y_true_0idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    confs = probs.max(axis=1)
    accs = (probs.argmax(axis=1) == y_true_0idx).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, float(len(y_true_0idx))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        if mask.any():
            ece += (float(mask.sum()) / n) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return float(ece), float(np.mean((confs > 0.70) & (accs < 0.5)))


def evaluate_predictions(y_true_0idx: np.ndarray, probs: np.ndarray) -> dict:
    safe_p = np.clip(probs.astype(np.float64), 1e-15, 1.0)
    safe_p /= safe_p.sum(axis=1, keepdims=True)
    y_true = y_true_0idx + 1
    nll_loss = float(log_loss(y_true, safe_p, labels=[1, 2, 3, 4, 5]))
    y_pred = probs.argmax(axis=1) + 1
    expected_cont = (probs * np.arange(1, 6)[None, :]).sum(axis=1)
    y_pred_round = np.clip(np.round(expected_cont), 1, 5).astype(int)

    severe_mask = np.isin(y_true, [4, 5])
    severe_to_normal = float(np.mean(np.isin(y_pred[severe_mask], [1, 2]))) if severe_mask.any() else 0.0
    severe_to_normal_rnd = float(np.mean(np.isin(y_pred_round[severe_mask], [1, 2]))) if severe_mask.any() else 0.0
    ece, overconf70 = compute_ece(y_true_0idx, safe_p)
    map_3 = np.array([0, 0, 0, 1, 2, 2])
    y3_t, y3_p = map_3[y_true], map_3[y_pred]

    return {
        "Log_Loss": nll_loss,
        "ECE": ece,
        "Conf70_Wrong": overconf70,
        "QWK": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "Cohen_Kappa": float(cohen_kappa_score(y_true, y_pred)),
        "Balanced_Acc": float(balanced_accuracy_score(y_true, y_pred)),
        "Macro_F1": float(f1_score(y_true, y_pred, labels=[1, 2, 3, 4, 5], average="macro", zero_division=0)),
        "Weighted_F1": float(f1_score(y_true, y_pred, labels=[1, 2, 3, 4, 5], average="weighted", zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Lins_CCC_Discrete": lins_ccc(y_true, y_pred),
        "Lins_CCC_Cont": lins_ccc(y_true, expected_cont),
        "MAE_Grade": float(mean_absolute_error(y_true, y_pred)),
        "Within_1_Acc": float(np.mean(np.abs(y_true - y_pred) <= 1)),
        "Severe_to_Normal_Err": severe_to_normal,
        "3Class_Balanced_Acc": float(balanced_accuracy_score(y3_t, y3_p)),
        "3Class_Macro_F1": float(f1_score(y3_t, y3_p, labels=[0, 1, 2], average="macro", zero_division=0)),
        "3Class_Accuracy": float(accuracy_score(y3_t, y3_p)),
        "QWK_Round": float(cohen_kappa_score(y_true, y_pred_round, weights="quadratic")),
        "Balanced_Acc_Round": float(balanced_accuracy_score(y_true, y_pred_round)),
        "Macro_F1_Round": float(f1_score(y_true, y_pred_round, labels=[1, 2, 3, 4, 5], average="macro", zero_division=0)),
        "Accuracy_Round": float(accuracy_score(y_true, y_pred_round)),
        "MAE_Grade_Round": float(mean_absolute_error(y_true, y_pred_round)),
        "Within_1_Acc_Round": float(np.mean(np.abs(y_true - y_pred_round) <= 1)),
        "Severe_to_Normal_Err_Round": severe_to_normal_rnd,
    }


def make_dataloaders_for_fold(fold_col: str, img_mean: list[float], img_std: list[float]):
    fold_df = cached_df.copy()
    fold_df["split"] = fold_df[fold_col]
    train_df = fold_df[fold_df["split"] == "training"].reset_index(drop=True)
    val_df   = fold_df[fold_df["split"] == "validation"].reset_index(drop=True)
    test_df  = fold_df[fold_df["split"] == "test"].reset_index(drop=True)

    tr_p, va_p, te_p = set(train_df["patient_id"]), set(val_df["patient_id"]), set(test_df["patient_id"])
    assert len(tr_p & va_p) == 0 and len(tr_p & te_p) == 0 and len(va_p & te_p) == 0

    tr_tab_raw = train_df[TAB_COLS].to_numpy(dtype=np.float32)
    tab_mean = tr_tab_raw.mean(axis=0)
    tab_std = np.clip(tr_tab_raw.std(axis=0), 1e-6, None)

    tr_tab = (tr_tab_raw - tab_mean) / tab_std
    va_tab = (val_df[TAB_COLS].to_numpy(dtype=np.float32) - tab_mean) / tab_std
    te_tab = (test_df[TAB_COLS].to_numpy(dtype=np.float32) - tab_mean) / tab_std

    dw = float(CFG.get("discordant_train_weight", 1.0))
    dkeys = globals().get("DISCORDANT_KEYS", set())
    tr_sw = np.array([
        dw if (int(r.patient_id), int(r.ivd_label)) in dkeys else 1.0
        for r in train_df.itertuples()
    ], dtype=np.float32)
    n_dw = int((tr_sw < 0.99).sum())

    ram_arg = RAM_DATA_CACHE if CFG["preload_ram"] else None
    train_ds = SPIDERDiscV5Dataset(train_df, CACHE_READ_DIR, tr_tab, img_mean, img_std, True,  ram_arg, sample_weights=tr_sw)
    val_ds   = SPIDERDiscV5Dataset(val_df,   CACHE_READ_DIR, va_tab, img_mean, img_std, False, ram_arg)
    test_ds  = SPIDERDiscV5Dataset(test_df,  CACHE_READ_DIR, te_tab, img_mean, img_std, False, ram_arg)

    nw = CFG["num_workers"]
    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True,  num_workers=nw, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"], shuffle=False, num_workers=nw, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=CFG["batch_size"], shuffle=False, num_workers=nw, pin_memory=True)

    counts = np.bincount(train_df["target"].values, minlength=5).astype(np.float32)
    raw_w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    class_weights = torch.tensor(raw_w / raw_w.mean(), dtype=torch.float32)
    scaler_stats = {"tab_mean": tab_mean.tolist(), "tab_std": tab_std.tolist(), "tab_cols": TAB_COLS}
    print(f"[{fold_col}] Train={len(train_df)} (downweighted={n_dw}@{dw:.2f}) | Val={len(val_df)} | Test={len(test_df)} | Weights={np.round(class_weights.numpy(), 3).tolist()}")
    return (train_loader, val_loader, test_loader), (train_df, val_df, test_df), class_weights, scaler_stats


def _warp_tta_pair(x: torch.Tensor, dm: torch.Tensor, cm: torch.Tensor, scale: float, deg: float):
    if abs(scale - 1.0) < 1e-6 and abs(deg) < 1e-6:
        return x, dm, cm
    B, _, H, W = x.shape
    rad = math.radians(deg)
    inv_s = 1.0 / scale
    c, s = inv_s * math.cos(rad), inv_s * math.sin(rad)
    theta = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], device=x.device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)
    grid = F.affine_grid(theta, size=(B, 1, H, W), align_corners=False)
    return (
        F.grid_sample(x.float(),  grid, mode="bilinear", padding_mode="border", align_corners=False),
        F.grid_sample(dm.float(), grid, mode="nearest",  padding_mode="zeros",  align_corners=False),
        F.grid_sample(cm.float(), grid, mode="nearest",  padding_mode="zeros",  align_corners=False),
    )


TTA_VIEW_SPECS = [(1.00, 0.0), (1.04, 0.0), (0.96, 0.0), (1.00, 2.0), (1.00, -2.0)]


@torch.no_grad()
def predict_loader(model, loader, use_tta: bool = False):
    model.eval()
    all_1v, all_tta, all_targets = [], [], []
    specs = TTA_VIEW_SPECS if use_tta else [TTA_VIEW_SPECS[0]]
    for x, dm, cm, tab, ivd, y, _ in loader:
        x, dm, cm, tab, ivd = x.to(DEVICE, non_blocking=True), dm.to(DEVICE, non_blocking=True), cm.to(DEVICE, non_blocking=True), tab.to(DEVICE, non_blocking=True), ivd.to(DEVICE, non_blocking=True)
        view_probs = []
        for scale, deg in specs:
            vx, vdm, vcm = _warp_tta_pair(x, dm, cm, scale, deg)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                probs = F.softmax(model(vx, vdm, vcm, tab, ivd).float(), dim=-1)
            view_probs.append(probs.cpu().numpy())
        all_1v.append(view_probs[0])
        all_tta.append(np.mean(view_probs, axis=0) if use_tta else view_probs[0])
        all_targets.append(y.numpy())
    return np.concatenate(all_targets, axis=0), np.concatenate(all_tta, axis=0), np.concatenate(all_1v, axis=0)


@torch.no_grad()
def extract_backbone_stage_feats(model, loader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_lg, all_h = [], []
    for x, dm, cm, tab, ivd, _, _ in loader:
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
            lg, h = model(
                x.to(DEVICE, non_blocking=True), dm.to(DEVICE, non_blocking=True),
                cm.to(DEVICE, non_blocking=True), tab.to(DEVICE, non_blocking=True),
                ivd.to(DEVICE, non_blocking=True), return_feats=True,
            )
        all_lg.append(lg.float().cpu().numpy())
        all_h.append(h.float().cpu().numpy())
    return np.concatenate(all_lg, axis=0), np.concatenate(all_h, axis=0)


@torch.no_grad()
def _eval_stage_val(model, criterion, val_loader):
    model.eval()
    val_loss_sum, val_n = 0.0, 0
    val_probs, val_targets = [], []
    for x, dm, cm, tab, ivd, y, _ in val_loader:
        x, dm, cm, tab, ivd, y_dev = x.to(DEVICE, non_blocking=True), dm.to(DEVICE, non_blocking=True), cm.to(DEVICE, non_blocking=True), tab.to(DEVICE, non_blocking=True), ivd.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
            logits = model(x, dm, cm, tab, ivd)
            vloss = criterion(logits, y_dev)
        val_loss_sum += float(vloss.item()) * x.size(0)
        val_n += x.size(0)
        val_probs.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        val_targets.append(y.numpy())
    return val_loss_sum / max(val_n, 1), evaluate_predictions(np.concatenate(val_targets, axis=0), np.concatenate(val_probs, axis=0))


def _compute_select_score(val_metrics: dict, val_loss: float, min_val_loss: float) -> float:
    qwk_ord = 0.5 * (float(val_metrics["QWK"]) + float(val_metrics["QWK_Round"]))
    return float(qwk_ord - float(CFG["select_loss_penalty"]) * max(0.0, float(val_loss) - float(min_val_loss)))


def _should_accept_swa(swa_score: float, best_score: float, swa_vl: float, best_val_loss: float) -> bool:
    return (swa_score >= best_score and swa_vl <= best_val_loss + 0.010) or (swa_vl < best_val_loss - 0.005 and swa_score >= best_score - 5e-4)


def _average_state_dicts(sd_list: list[dict]) -> dict:
    n = float(len(sd_list))
    return {
        k: (sum(sd[k].float() for sd in sd_list) / n).to(dtype=sd_list[0][k].dtype) if sd_list[0][k].is_floating_point() else sd_list[0][k].clone()
        for k in sd_list[0].keys()
    }


def _load_sorted_topk_from_dir(swa_dir: Path, top_k: int) -> list[tuple[float, int, float, str]]:
    loaded = []
    for p in swa_dir.glob("ep_*.pt"):
        try:
            st = torch.load(p, map_location="cpu", weights_only=False)
            loaded.append((float(st["score"]), int(st["epoch"]), float(st["val_loss"]), str(p)))
        except Exception:
            p.unlink(missing_ok=True)
    loaded.sort(key=lambda r: r[0], reverse=True)
    for _, _, _, drop_p in loaded[top_k:]:
        Path(drop_p).unlink(missing_ok=True)
    kept = sorted(loaded[:top_k], key=lambda r: r[0])
    return kept


def run_training_stage(
    stage_name: str,
    model: nn.Module,
    optimizer,
    scheduler,
    criterion,
    train_loader,
    val_loader,
    epochs: int,
    patience: int,
    ckpt_path: Path,
    last_ckpt_path: Path,
    fold_col: str,
    scaler_stats: dict,
    warmup_epochs_guard: int = 2,
):
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and AMP_DTYPE == torch.float16))
    accum_steps = max(1, int(CFG["grad_accum_steps"]))

    start_ep, best_score, best_qwk, best_val_loss, min_val_loss, min_val_loss_ep, gl_bad_streak, best_epoch, no_improve, elapsed_prev = (
        1, -float("inf"), -float("inf"), float("inf"), float("inf"), 0, 0, -1, 0, 0.0
    )
    history = []
    safe_stage = "".join(ch if ch.isalnum() else "_" for ch in stage_name)
    swa_dir = Path(tempfile.gettempdir()) / f"v5_swa_{fold_col}_{safe_stage}"
    resuming = bool(CFG["resume_mid_fold"] and last_ckpt_path.exists())
    if not resuming:
        shutil.rmtree(swa_dir, ignore_errors=True)
    swa_dir.mkdir(parents=True, exist_ok=True)
    topk_records = []

    if resuming:
        last_state = torch.load(last_ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(last_state["model_state_dict"])
        optimizer.load_state_dict(last_state["optimizer_state_dict"])
        if scheduler is not None and last_state.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(last_state["scheduler_state_dict"])
        start_ep = int(last_state["epoch"]) + 1
        best_score = float(last_state.get("best_score", -float("inf")))
        best_qwk = float(last_state["best_qwk"])
        best_val_loss = float(last_state.get("best_val_loss", float("inf")))
        min_val_loss = float(last_state.get("min_val_loss", float("inf")))
        min_val_loss_ep = int(last_state.get("min_val_loss_ep", 0))
        gl_bad_streak = int(last_state.get("gl_bad_streak", 0))
        best_epoch = int(last_state["best_epoch"])
        no_improve = int(last_state["no_improve"])
        history = list(last_state.get("history", []))
        elapsed_prev = float(last_state.get("elapsed_sec", 0.0))
        topk_records = _load_sorted_topk_from_dir(swa_dir, int(CFG["swa_top_k"]))
        print(f"♻️ Resumed [{fold_col} | {stage_name}] from ep {last_state['epoch']} (best Score={best_score:.4f} @ Ep {best_epoch})")

    t0 = time.time()
    num_batches = len(train_loader)
    gl_ratio, gl_pat = float(CFG["early_stop_gl_ratio"]), int(CFG["gl_patience"])
    gl_start_ep = max(2, int(warmup_epochs_guard) + 2)

    for ep in range(start_ep, epochs + 1):
        if no_improve >= patience or (ep > gl_start_ep and gl_bad_streak >= gl_pat):
            print(f"⏹ Early-stop guard active before epoch {ep}; finalizing stage.")
            break

        model.train()
        tr_loss_sum, tr_l2sp_sum, tr_n = 0.0, 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (x, dm, cm, tab, ivd, y, sw) in enumerate(train_loader):
            x, dm, cm, tab, ivd, y, sw = (
                x.to(DEVICE, non_blocking=True), dm.to(DEVICE, non_blocking=True), cm.to(DEVICE, non_blocking=True),
                tab.to(DEVICE, non_blocking=True), ivd.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True),
                sw.to(DEVICE, non_blocking=True),
            )
            win_len = min(accum_steps, num_batches - (step_idx // accum_steps) * accum_steps)

            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                logits = model(x, dm, cm, tab, ivd)
                data_loss = criterion(logits, y, sample_weights=sw)
                l2sp_alpha = float(CFG.get("ft_l2sp_alpha", 0.0)) if getattr(model, "stage", "base") == "ft" else 0.0
                l2sp_loss = model.compute_l2sp_loss(l2sp_alpha) if (l2sp_alpha > 0.0 and hasattr(model, "compute_l2sp_loss")) else data_loss.new_zeros(())
                loss = data_loss + l2sp_loss

            tr_loss_sum += float(data_loss.detach().item()) * x.size(0)
            tr_l2sp_sum += float(l2sp_loss.detach().item()) * x.size(0)
            tr_n += x.size(0)
            loss_scaled = loss / float(win_len)

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            if ((step_idx + 1) % accum_steps == 0) or ((step_idx + 1) == num_batches):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        if scheduler is not None:
            scheduler.step()

        tr_loss = tr_loss_sum / max(tr_n, 1)
        tr_l2sp = tr_l2sp_sum / max(tr_n, 1)
        val_loss, val_metrics = _eval_stage_val(model, criterion, val_loader)

        if val_loss < min_val_loss - 1e-4:
            min_val_loss, min_val_loss_ep, gl_bad_streak = val_loss, ep, 0
        elif ep >= gl_start_ep:
            gl_bad_streak = (gl_bad_streak + 1) if val_loss > min_val_loss * gl_ratio else 0

        sel_score = _compute_select_score(val_metrics, val_loss, min_val_loss)
        history.append({"epoch": ep, "train_loss": tr_loss, "train_l2sp": tr_l2sp, "val_loss": val_loss, "select_score": sel_score, **{f"val_{k}": v for k, v in val_metrics.items()}})

        if CFG["use_top_k_swa"] and not math.isnan(sel_score):
            ep_swa_p = swa_dir / f"ep_{ep:03d}.pt"
            cand_payload = {"epoch": ep, "score": sel_score, "val_loss": val_loss, "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
            if len(topk_records) < CFG["swa_top_k"]:
                torch.save(cand_payload, ep_swa_p)
                topk_records.append((sel_score, ep, val_loss, str(ep_swa_p)))
            else:
                topk_records.sort(key=lambda r: r[0])
                if sel_score > topk_records[0][0]:
                    Path(topk_records[0][3]).unlink(missing_ok=True)
                    torch.save(cand_payload, ep_swa_p)
                    topk_records[0] = (sel_score, ep, val_loss, str(ep_swa_p))

        improved = (not math.isnan(sel_score)) and (sel_score > best_score + 1e-4 or not ckpt_path.exists())
        if improved:
            best_score, best_qwk, best_val_loss, best_epoch, no_improve = sel_score, float(val_metrics["QWK"]), float(val_loss), ep, 0
            _torch_save_safe({
                "epoch": ep, "swa_epochs": [], "model_state_dict": model.state_dict(), "val_metrics": val_metrics,
                "val_loss": val_loss, "select_score": sel_score, "used_swa": False, "scaler_stats": scaler_stats, "cfg": {**CFG, "fold_col": fold_col},
            }, ckpt_path)
        else:
            no_improve += 1

        gl_stop = (ep >= gl_start_ep and gl_bad_streak >= gl_pat)
        if CFG["resume_mid_fold"] and (ep == 1 or ep % 3 == 0 or ep == epochs or no_improve >= patience or gl_stop):
            _torch_save_safe({
                "epoch": ep, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "best_score": best_score, "best_qwk": best_qwk, "best_val_loss": best_val_loss,
                "min_val_loss": min_val_loss, "min_val_loss_ep": min_val_loss_ep, "gl_bad_streak": gl_bad_streak,
                "best_epoch": best_epoch, "no_improve": no_improve, "history": history, "elapsed_sec": elapsed_prev + (time.time() - t0),
            }, last_ckpt_path)

        if ep == 1 or ep % 4 == 0 or improved or ep == epochs or gl_stop:
            mark = "⭐ BEST" if improved else ""
            l2sp_str = f" L2SP={tr_l2sp:.4f}" if tr_l2sp > 0.0 else ""
            print(f"[{fold_col} | {stage_name}] Ep {ep:02d}/{epochs:02d} | TrL={tr_loss:.4f}{l2sp_str} VaL={val_loss:.4f} (gap={val_loss-tr_loss:+.3f}) | QWK={val_metrics['QWK']:.4f} Rnd={val_metrics['QWK_Round']:.4f} Acc={val_metrics['Accuracy']:.3f} Score={sel_score:.4f} {mark}")

        if no_improve >= patience:
            print(f"⏹ Early stopping [{fold_col} | {stage_name}] ep={ep} (best Ep={best_epoch}, Score={best_score:.4f})")
            break
        if gl_stop:
            print(f"🛡️ GL Early stopping [{fold_col} | {stage_name}] ep={ep} (val_loss > {gl_ratio:.2f}x min {min_val_loss:.4f}@Ep{min_val_loss_ep})")
            break

    if CFG["use_top_k_swa"] and len(topk_records) >= 2:
        cands = [r for r in topk_records if Path(r[3]).exists() and r[2] <= best_val_loss + 0.08]
        if len(cands) >= 2:
            avg_sd = _average_state_dicts([torch.load(r[3], map_location="cpu", weights_only=False)["model_state_dict"] for r in cands])
            model.load_state_dict({k: v.to(DEVICE) for k, v in avg_sd.items()})
            swa_vl, swa_m = _eval_stage_val(model, criterion, val_loader)
            swa_score = _compute_select_score(swa_m, swa_vl, min(min_val_loss, swa_vl))
            cand_eps = sorted([r[1] for r in cands])
            if _should_accept_swa(swa_score, best_score, swa_vl, best_val_loss):
                print(f"✨ SWA accepted [{fold_col} | {stage_name}] eps={cand_eps} | VaL: {best_val_loss:.4f}->{swa_vl:.4f} | QWK: {best_qwk:.4f}->{swa_m['QWK']:.4f} | Score: {best_score:.4f}->{swa_score:.4f}")
                best_score, best_qwk, best_val_loss = swa_score, float(swa_m["QWK"]), float(swa_vl)
                _torch_save_safe({
                    "epoch": best_epoch, "swa_epochs": cand_eps, "model_state_dict": model.state_dict(), "val_metrics": swa_m,
                    "val_loss": swa_vl, "select_score": swa_score, "used_swa": True, "scaler_stats": scaler_stats, "cfg": {**CFG, "fold_col": fold_col},
                }, ckpt_path)
            else:
                print(f"↩️ SWA skipped [{fold_col} | {stage_name}] eps={cand_eps} (SWA Score={swa_score:.4f}/VaL={swa_vl:.4f} vs Best={best_score:.4f}/{best_val_loss:.4f})")

    shutil.rmtree(swa_dir, ignore_errors=True)
    elapsed_total = elapsed_prev + (time.time() - t0)
    print(f"✅ Finished [{fold_col} | {stage_name}] in {elapsed_total:.1f}s | Best Ep={best_epoch} | Best VaL={best_val_loss:.4f} | Best QWK={best_qwk:.4f}")
    return pd.DataFrame(history), elapsed_total, best_epoch


# ---------- Stage C: Patient-Spine BiGRU Sequence Refiner ----------
class SpineSequenceRefiner(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 96, num_ivd: int = 10, num_classes: int = 5, dropout: float = 0.30):
        super().__init__()
        self.ivd_emb = nn.Embedding(num_ivd, 8)
        self.in_proj = nn.Sequential(nn.Linear(in_dim + 8, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.out_norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.delta = nn.Linear(d_model, num_classes)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, x_seq: torch.Tensor, ivd_seq: torch.Tensor, base_lg: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        T = x_seq.size(1)
        h = self.in_proj(torch.cat([x_seq, self.ivd_emb(ivd_seq)], dim=-1))
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_p, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=T)
        d_lg = self.delta(self.drop(self.out_norm(out + h)))
        return base_lg + self.gate.clamp(0.0, 1.5) * d_lg


def _spine_rel_features(df_sub: pd.DataFrame) -> np.ndarray:
    rel = np.zeros((len(df_sub), 3), dtype=np.float32)
    for _, grp in df_sub.groupby("patient_id"):
        gs = grp.sort_values("ivd_level_idx")
        idx = gs.index.to_numpy()
        p50 = gs["disc_norm_p50"].to_numpy(dtype=np.float32)
        thk = gs["disc_thickness_mm"].to_numpy(dtype=np.float32)
        rat = gs["disc_to_adj_vert_height_ratio"].to_numpy(dtype=np.float32)
        rel[idx, 0] = p50 - p50.mean()
        rel[idx, 1] = thk / max(float(np.median(thk)), 1e-3)
        rel[idx, 2] = rat - rat.mean()
    return rel


def _build_patient_seq_list(df_sub: pd.DataFrame, x_arr: np.ndarray, base_lg: np.ndarray, is_train: bool, dkeys: set):
    dw = float(CFG.get("discordant_train_weight", 1.0)) if is_train else 1.0
    seqs = []
    for _, grp in df_sub.groupby("patient_id"):
        gs = grp.sort_values("ivd_level_idx")
        idx = gs.index.to_numpy()
        sw = np.array([dw if (is_train and (int(r.patient_id), int(r.ivd_label)) in dkeys) else 1.0 for r in gs.itertuples()], dtype=np.float32)
        seqs.append((
            idx,
            torch.from_numpy(x_arr[idx].astype(np.float32)),
            torch.from_numpy(gs["ivd_level_idx"].to_numpy(dtype=np.int64)),
            torch.from_numpy(base_lg[idx].astype(np.float32)),
            torch.from_numpy(gs["target"].to_numpy(dtype=np.int64)),
            torch.from_numpy(sw),
        ))
    return seqs


def _pad_seq_batch(items):
    B, T, FD = len(items), max(len(x[1]) for x in items), items[0][1].size(-1)
    xb, ib, lb, yb, wb, mb = torch.zeros(B, T, FD), torch.zeros(B, T, dtype=torch.long), torch.zeros(B, T, 5), torch.zeros(B, T, dtype=torch.long), torch.zeros(B, T), torch.zeros(B, T, dtype=torch.bool)
    lens = torch.tensor([len(x[1]) for x in items], dtype=torch.long)
    for b, (_, xs, ivs, lgs, ys, sws) in enumerate(items):
        L = len(xs)
        xb[b, :L], ib[b, :L], lb[b, :L], yb[b, :L], wb[b, :L], mb[b, :L] = xs, ivs, lgs, ys, sws, True
    return xb, ib, lb, yb, wb, mb, lens


def run_stage_c_spine_seq(
    model_ft,
    criterion: CalibratedOrdinalLossV5,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaler_stats: dict,
    fold_cdir: Path,
    fold_col: str,
    p_val_ft_tta: np.ndarray,
    p_tst_ft_tta: np.ndarray,
):
    ram_arg = RAM_DATA_CACHE if CFG["preload_ram"] else None
    t_mean = np.asarray(scaler_stats["tab_mean"], dtype=np.float32)
    t_std  = np.asarray(scaler_stats["tab_std"], dtype=np.float32)
    nw = CFG["num_workers"]
    tr_eval_ld = DataLoader(SPIDERDiscV5Dataset(train_df, CACHE_READ_DIR, (train_df[TAB_COLS].to_numpy(np.float32) - t_mean) / t_std, IMG_MEAN, IMG_STD, False, ram_arg), batch_size=CFG["batch_size"], shuffle=False, num_workers=nw)
    va_eval_ld = DataLoader(SPIDERDiscV5Dataset(val_df,   CACHE_READ_DIR, (val_df[TAB_COLS].to_numpy(np.float32)   - t_mean) / t_std, IMG_MEAN, IMG_STD, False, ram_arg), batch_size=CFG["batch_size"], shuffle=False, num_workers=nw)
    te_eval_ld = DataLoader(SPIDERDiscV5Dataset(test_df,  CACHE_READ_DIR, (test_df[TAB_COLS].to_numpy(np.float32)  - t_mean) / t_std, IMG_MEAN, IMG_STD, False, ram_arg), batch_size=CFG["batch_size"], shuffle=False, num_workers=nw)

    lg_tr, h_tr = extract_backbone_stage_feats(model_ft, tr_eval_ld)
    lg_va, h_va = extract_backbone_stage_feats(model_ft, va_eval_ld)
    lg_te, h_te = extract_backbone_stage_feats(model_ft, te_eval_ld)

    sc_tab = StandardScaler()
    tab_tr_s = sc_tab.fit_transform(train_df[TAB_COLS].to_numpy(np.float32))
    tab_va_s = sc_tab.transform(val_df[TAB_COLS].to_numpy(np.float32))
    tab_te_s = sc_tab.transform(test_df[TAB_COLS].to_numpy(np.float32))

    # Feature vector: Stage B logits (5) + bottleneck h (128) + scaled TAB (7) + patient-rel (3) = 143-d
    x_tr = np.hstack([lg_tr, h_tr, tab_tr_s, _spine_rel_features(train_df)])
    x_va = np.hstack([lg_va, h_va, tab_va_s, _spine_rel_features(val_df)])
    x_te = np.hstack([lg_te, h_te, tab_te_s, _spine_rel_features(test_df)])

    # Residual anchors on FT TTA log-probabilities for Val & Test, 1-view FT logits for Train
    lg_va_anchor = np.log(np.clip(p_val_ft_tta, 1e-6, 1.0)).astype(np.float32)
    lg_te_anchor = np.log(np.clip(p_tst_ft_tta, 1e-6, 1.0)).astype(np.float32)

    dkeys = globals().get("DISCORDANT_KEYS", set())
    tr_seqs = _build_patient_seq_list(train_df, x_tr, lg_tr, True, dkeys)
    va_seqs = _build_patient_seq_list(val_df,   x_va, lg_va_anchor, False, dkeys)
    te_seqs = _build_patient_seq_list(test_df,  x_te, lg_te_anchor, False, dkeys)

    seq_model = SpineSequenceRefiner(in_dim=x_tr.shape[1], d_model=int(CFG["seq_d_model"]), num_ivd=int(CFG["num_ivd_levels"]), num_classes=int(CFG["num_classes"]), dropout=float(CFG["seq_dropout"])).to(DEVICE)
    opt_s = torch.optim.AdamW(seq_model.parameters(), lr=float(CFG["seq_lr"]), weight_decay=float(CFG["seq_weight_decay"]))
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=int(CFG["seq_epochs"]), eta_min=1e-5)

    m_ft_val = evaluate_predictions(val_df["target"].to_numpy(dtype=int), p_val_ft_tta)
    best_sc, best_sd, min_vl = -float("inf"), None, float("inf")
    t0 = time.time()
    seq_ckpt = fold_cdir / f"best_seq_{CFG['file_tag']}.pt"

    for ep in range(1, int(CFG["seq_epochs"]) + 1):
        seq_model.train()
        random.shuffle(tr_seqs)
        for i in range(0, len(tr_seqs), 16):
            xb, ib, lb, yb, wb, mb, lens = _pad_seq_batch(tr_seqs[i:i+16])
            logits = seq_model(xb.to(DEVICE), ib.to(DEVICE), lb.to(DEVICE), lens)
            loss = criterion(logits[mb.to(DEVICE)], yb.to(DEVICE)[mb.to(DEVICE)], sample_weights=wb.to(DEVICE)[mb.to(DEVICE)])
            opt_s.zero_grad(); loss.backward(); opt_s.step()
        sched_s.step()

        seq_model.eval()
        with torch.no_grad():
            xb, ib, lb, yb, _, mb, lens = _pad_seq_batch(va_seqs)
            lgs = seq_model(xb.to(DEVICE), ib.to(DEVICE), lb.to(DEVICE), lens)
            va_lg = torch.zeros(len(val_df), 5)
            for b, itm in enumerate(va_seqs):
                va_lg[itm[0]] = lgs[b, :len(itm[0])].cpu()
            vl = float(criterion(va_lg.to(DEVICE), torch.from_numpy(val_df["target"].to_numpy(np.int64)).to(DEVICE)).item())
            min_vl = min(min_vl, vl)
            va_p = torch.softmax(va_lg, dim=-1).numpy()
            sc = _compute_select_score(evaluate_predictions(val_df["target"].to_numpy(int), va_p), vl, min_vl)
            if sc > best_sc + 1e-4 or best_sd is None:
                best_sc = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in seq_model.state_dict().items()}

    seq_model.load_state_dict({k: v.to(DEVICE) for k, v in best_sd.items()})
    seq_model.eval()
    with torch.no_grad():
        def pred_seqs(seqs, n):
            out_p = np.zeros((n, 5), dtype=np.float32)
            xb, ib, lb, _, _, _, lens = _pad_seq_batch(seqs)
            pr = torch.softmax(seq_model(xb.to(DEVICE), ib.to(DEVICE), lb.to(DEVICE), lens).float(), dim=-1).cpu().numpy()
            for b, itm in enumerate(seqs):
                out_p[itm[0]] = pr[b, :len(itm[0])]
            return out_p
        p_val_seq = pred_seqs(va_seqs, len(val_df))
        p_tst_seq = pred_seqs(te_seqs, len(test_df))

    m_seq_val = evaluate_predictions(val_df["target"].to_numpy(dtype=int), p_val_seq)
    accepted = bool((m_seq_val["QWK"] + m_seq_val["QWK_Round"]) >= (m_ft_val["QWK"] + m_ft_val["QWK_Round"]) and m_seq_val["Log_Loss"] <= m_ft_val["Log_Loss"] + 0.02)
    _torch_save_safe({"model_state_dict": best_sd, "accepted": accepted, "val_metrics": m_seq_val}, seq_ckpt)
    print(f"🔗 Stage C [{fold_col} | SpineSeq] in {time.time()-t0:.1f}s | Val QWK: FT={m_ft_val['QWK']:.4f} -> Seq={m_seq_val['QWK']:.4f} (Rnd {m_ft_val['QWK_Round']:.4f}->{m_seq_val['QWK_Round']:.4f}) | Val Gate={'ACCEPTED' if accepted else 'KEPT RAW RECORD'}")
    return p_val_seq, p_tst_seq, accepted, time.time() - t0
from transformers import AutoConfig, AutoImageProcessor, AutoModel

processor = AutoImageProcessor.from_pretrained(CFG["model_id"], token=(HF_TOKEN or None))
IMG_MEAN = list(getattr(processor, "image_mean", [0.485, 0.456, 0.406]))
IMG_STD  = list(getattr(processor, "image_std",  [0.229, 0.224, 0.225]))
print(f"DINOv3 Normalization -> Mean: {IMG_MEAN} | Std: {IMG_STD}")


def get_transformer_blocks_and_norm(backbone: nn.Module):
    blocks = None
    for _, module in backbone.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) >= 6:
            blocks = module
            break
    norm_layer = getattr(backbone, "norm", None) or getattr(backbone, "layernorm", None)
    return blocks, norm_layer


class EfficientMaskCrossAttn(nn.Module):
    '''ICLR 2026 Efficient Probing (EP) with spatial mask support (no redundant W_K matrix).'''
    def __init__(self, hidden_size: int = 384, n_queries: int = 4, q_dim: int = 48, attn_drop: float = 0.05):
        super().__init__()
        self.n_queries = int(n_queries)
        self.q_dim = int(q_dim)
        self.scale = float(hidden_size) ** -0.5
        self.queries = nn.Parameter(torch.randn(1, self.n_queries, hidden_size) * 0.02)
        self.v_proj = nn.Linear(hidden_size, self.n_queries * self.q_dim)
        self.drop = nn.Dropout(float(attn_drop))

    def forward(self, tokens: torch.Tensor, mask_n: torch.Tensor) -> torch.Tensor:
        B, N, _ = tokens.shape
        q = self.queries.expand(B, -1, -1)
        scores = torch.bmm(q.float(), tokens.transpose(1, 2).float()) * self.scale
        scores = scores.masked_fill(mask_n.unsqueeze(1) <= 0.0, -1e9)
        attn = self.drop(torch.softmax(scores, dim=-1)).to(tokens.dtype)
        v = self.v_proj(tokens).view(B, N, self.n_queries, self.q_dim).permute(0, 2, 1, 3)
        return torch.einsum("bmn,bmnd->bmd", attn, v).reshape(B, self.n_queries * self.q_dim)


class EPCosineHeadV5(nn.Module):
    def __init__(
        self,
        hidden_size: int = 384,
        tab_dim: int = 7,
        num_ivd_levels: int = 10,
        num_classes: int = 5,
        tap_layers: tuple[int, ...] = (-7, -4, -1),
        mask_thresh: float = 0.05,
        ep_disc_queries: int = 4,
        ep_ctx_queries: int = 2,
        ep_q_dim: int = 48,
        ep_attn_dropout: float = 0.05,
        cls_proj_dim: int = 96,
        head_hidden_dim: int = 128,
        head_dropout: float = 0.20,
        bottleneck_dropout: float = 0.15,
        use_film: bool = True,
        cosine_init_scale: float = 12.0,
        cosine_max_scale: float = 25.0,
    ):
        super().__init__()
        self.tap_layers = tuple(int(i) for i in tap_layers)
        self.mask_thresh = float(mask_thresh)
        self.use_film = bool(use_film)
        self.max_scale = float(cosine_max_scale)

        n_taps = len(self.tap_layers)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(n_taps)])
        self.layer_weights = nn.Parameter(torch.zeros(n_taps))

        self.disc_ep = EfficientMaskCrossAttn(hidden_size, n_queries=ep_disc_queries, q_dim=ep_q_dim, attn_drop=ep_attn_dropout)
        self.ctx_ep  = EfficientMaskCrossAttn(hidden_size, n_queries=ep_ctx_queries,  q_dim=ep_q_dim, attn_drop=ep_attn_dropout)
        self.cls_proj = nn.Sequential(nn.LayerNorm(hidden_size), nn.Dropout(0.10), nn.Linear(hidden_size, cls_proj_dim))

        vis_dim = ep_disc_queries * ep_q_dim + ep_ctx_queries * ep_q_dim + cls_proj_dim
        self.vis_norm = nn.LayerNorm(vis_dim)

        self.ivd_emb = nn.Embedding(num_ivd_levels, 16)
        self.tab_net = nn.Sequential(nn.LayerNorm(tab_dim + 16), nn.Linear(tab_dim + 16, 64), nn.GELU())
        if self.use_film:
            self.film_gen = nn.Linear(64, vis_dim * 2)

        in_dim = vis_dim + 64
        self.bottleneck = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(float(head_dropout)),
            nn.Linear(in_dim, int(head_hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(bottleneck_dropout)),
        )
        self.prototypes = nn.Parameter(torch.randn(num_classes, int(head_hidden_dim)) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(float(cosine_init_scale))))

    def _downsample_mask(self, mask_bhw: torch.Tensor, patch_grid: int) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(mask_bhw.float(), (patch_grid, patch_grid)).flatten(1)
        m = (pooled > self.mask_thresh).float()
        empty = (m.sum(dim=1, keepdim=True) == 0)
        if empty.any():
            top1 = torch.zeros_like(m).scatter_(1, pooled.argmax(dim=1, keepdim=True), 1.0)
            m = torch.where(empty, top1, m)
        return m

    def forward(self, hidden_states, num_registers: int, disc_mask: torch.Tensor, ctx_mask: torch.Tensor, tab_feats: torch.Tensor, ivd_idx: torch.Tensor, return_feats: bool = False):
        sel = [ln(hidden_states[idx]) for ln, idx in zip(self.layer_norms, self.tap_layers)]
        lw = torch.softmax(self.layer_weights, dim=0)
        fused_seq = sum(lw[i] * sel[i] for i in range(len(sel)))

        cls_tok = self.cls_proj(fused_seq[:, 0, :])
        patch_toks = fused_seq[:, 1 + num_registers :, :]
        grid = int(math.isqrt(patch_toks.size(1)))
        assert grid * grid == patch_toks.size(1), f"Non-square patch tokens: {patch_toks.size(1)}"

        d_feat = self.disc_ep(patch_toks, self._downsample_mask(disc_mask, grid))
        c_feat = self.ctx_ep(patch_toks, self._downsample_mask(ctx_mask, grid))
        vis = self.vis_norm(torch.cat([cls_tok, d_feat, c_feat], dim=-1))

        tab_vec = self.tab_net(torch.cat([tab_feats.to(vis.dtype), self.ivd_emb(ivd_idx).to(vis.dtype)], dim=-1))
        if self.use_film:
            gamma, beta = self.film_gen(tab_vec).chunk(2, dim=-1)
            vis = vis * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        h = self.bottleneck(torch.cat([vis, tab_vec], dim=-1))
        h_norm = F.normalize(h.float(), dim=-1)
        w_norm = F.normalize(self.prototypes.float(), dim=-1)
        scale = self.logit_scale.exp().clamp(max=self.max_scale)
        logits = scale * (h_norm @ w_norm.t())
        if return_feats:
            return logits, h.float()
        return logits


class DINOv5Classifier(nn.Module):
    def __init__(self, model_id: str, hf_token: str, stage: str = "base", backbone_cfg=None, pretrained_backbone: nn.Module | None = None):
        super().__init__()
        self.stage = str(stage)
        if pretrained_backbone is not None:
            self.backbone = pretrained_backbone
        else:
            b_cfg = backbone_cfg or AutoConfig.from_pretrained(model_id, token=(hf_token or None))
            if self.stage == "ft":
                if hasattr(b_cfg, "drop_path_rate"):
                    b_cfg.drop_path_rate = float(CFG["ft_drop_path_rate"])
                if hasattr(b_cfg, "attention_dropout"):
                    b_cfg.attention_dropout = float(CFG["ft_attention_dropout"])
            self.backbone = AutoModel.from_pretrained(model_id, config=b_cfg, token=(hf_token or None))

        self.hidden_size = int(getattr(self.backbone.config, "hidden_size", 384))
        self.num_registers = int(getattr(self.backbone.config, "num_register_tokens", 0))

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.frozen_blocks = []
        self._l2sp_param_names = []
        blocks, norm_layer = get_transformer_blocks_and_norm(self.backbone)
        if self.stage == "ft" and blocks is not None:
            n_unfreeze = int(CFG["ft_unfreeze_last_n_blocks"])
            split_idx = max(0, len(blocks) - n_unfreeze)
            self.frozen_blocks = list(blocks[:split_idx])
            idx_buf = 0
            for blk in blocks[split_idx:]:
                for p in blk.parameters():
                    p.requires_grad = True
                    if p.ndim >= 2 and float(CFG.get("ft_l2sp_alpha", 0.0)) > 0.0:
                        buf_name = f"_l2sp_ref_{idx_buf}"
                        self.register_buffer(buf_name, p.detach().float().clone(), persistent=False)
                        self._l2sp_param_names.append((p, buf_name))
                        idx_buf += 1
            if norm_layer is not None:
                for p in norm_layer.parameters():
                    p.requires_grad = True

        self.head = EPCosineHeadV5(
            hidden_size=self.hidden_size,
            tab_dim=len(CFG["tab_cols"]),
            num_ivd_levels=CFG["num_ivd_levels"],
            num_classes=CFG["num_classes"],
            tap_layers=tuple(CFG["tap_layers"]),
            mask_thresh=float(CFG["mask_pool_thresh"]),
            ep_disc_queries=int(CFG["ep_disc_queries"]),
            ep_ctx_queries=int(CFG["ep_ctx_queries"]),
            ep_q_dim=int(CFG["ep_q_dim"]),
            ep_attn_dropout=float(CFG["ep_attn_dropout"]),
            cls_proj_dim=int(CFG["cls_proj_dim"]),
            head_hidden_dim=int(CFG["head_hidden_dim"]),
            head_dropout=float(CFG["head_dropout"]),
            bottleneck_dropout=float(CFG["bottleneck_dropout"]),
            use_film=bool(CFG["use_film"]),
            cosine_init_scale=float(CFG["cosine_init_scale"]),
            cosine_max_scale=float(CFG["cosine_max_scale"]),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.stage == "base":
            self.backbone.eval()
        else:
            for blk in self.frozen_blocks:
                blk.eval()
        return self

    def forward(self, x: torch.Tensor, disc_mask: torch.Tensor, ctx_mask: torch.Tensor, tab_feats: torch.Tensor, ivd_idx: torch.Tensor, return_feats: bool = False):
        with torch.set_grad_enabled(self.training and self.stage == "ft"):
            out = self.backbone(pixel_values=x, output_hidden_states=True)
        return self.head(out.hidden_states, self.num_registers, disc_mask, ctx_mask, tab_feats, ivd_idx, return_feats=return_feats)

    def compute_l2sp_loss(self, alpha: float) -> torch.Tensor:
        dev = next(self.parameters()).device
        if alpha <= 0.0 or not self._l2sp_param_names:
            return torch.zeros((), device=dev, dtype=torch.float32)
        with torch.amp.autocast("cuda", enabled=False):
            sq_sum = torch.zeros((), device=dev, dtype=torch.float32)
            for p, buf_name in self._l2sp_param_names:
                ref = getattr(self, buf_name)
                sq_sum = sq_sum + (p.float() - ref.float()).pow(2).sum()
            return 0.5 * float(alpha) * sq_sum


def build_model_for_stage(stage: str) -> nn.Module:
    return DINOv5Classifier(CFG["model_id"], HF_TOKEN, stage=stage)


def build_llrd_param_groups(model: DINOv5Classifier, backbone_top_lr: float, head_lr: float, backbone_wd: float, head_wd: float = 1.5e-2, llrd_decay: float = 0.85) -> list[dict]:
    groups, seen_ids = [], set()
    head_decay, head_nodecay = [], []
    for pname, p in model.head.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or pname.endswith(".bias") or "layer_norms" in pname or "vis_norm" in pname or "ivd_emb" in pname or "prototypes" in pname or "logit_scale" in pname:
            head_nodecay.append(p)
        else:
            head_decay.append(p)
        seen_ids.add(id(p))
    if head_decay:   groups.append({"params": head_decay,   "lr": head_lr, "weight_decay": head_wd})
    if head_nodecay: groups.append({"params": head_nodecay, "lr": head_lr, "weight_decay": 0.0})

    blocks, norm_layer = get_transformer_blocks_and_norm(model.backbone)
    if blocks is not None:
        n_blocks = len(blocks)
        for idx in range(n_blocks - 1, -1, -1):
            blk_params = [p for p in blocks[idx].parameters() if p.requires_grad and id(p) not in seen_ids]
            if blk_params:
                groups.append({"params": blk_params, "lr": backbone_top_lr * (llrd_decay ** ((n_blocks - 1) - idx)), "weight_decay": backbone_wd})
                seen_ids.update(id(p) for p in blk_params)

    if norm_layer is not None:
        norm_params = [p for p in norm_layer.parameters() if p.requires_grad and id(p) not in seen_ids]
        if norm_params:
            groups.append({"params": norm_params, "lr": backbone_top_lr, "weight_decay": 0.0})
            seen_ids.update(id(p) for p in norm_params)

    rem_params = [p for p in model.backbone.parameters() if p.requires_grad and id(p) not in seen_ids]
    if rem_params:
        groups.append({"params": rem_params, "lr": backbone_top_lr, "weight_decay": backbone_wd})
        seen_ids.update(id(p) for p in rem_params)

    assert len(seen_ids) == len([p for p in model.parameters() if p.requires_grad])
    return groups


def count_params(model: nn.Module):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)
def fold_num(fold_col: str) -> int:
    return int(fold_col.split("_")[0])


def get_fold_dirs(fold_col: str):
    fdir = CV_ROOT / f"fold_{fold_num(fold_col)}"
    cdir = fdir / "checkpoints"
    rdir = fdir / "results"
    pdir = fdir / "plots"
    for d in [fdir, cdir, rdir, pdir]:
        d.mkdir(parents=True, exist_ok=True)
    return fdir, cdir, rdir, pdir


def required_fold_files(rdir: Path, tag: str) -> list[Path]:
    return [
        rdir / f"base_{tag}_val_predictions.csv",
        rdir / f"ft_{tag}_val_predictions.csv",
        rdir / f"base_{tag}_test_predictions.csv",
        rdir / f"ft_{tag}_test_predictions.csv",
        rdir / f"seq_{tag}_val_predictions.csv",
        rdir / f"seq_{tag}_test_predictions.csv",
        rdir / "base_vs_ft_comparison.csv",
        rdir / "experiment_summary.json",
    ]


def is_fold_complete(fold_col: str) -> bool:
    _, _, rdir, _ = get_fold_dirs(fold_col)
    return all(p.exists() and p.stat().st_size > 0 for p in required_fold_files(rdir, CFG["file_tag"]))


def save_preds_csv(df_meta: pd.DataFrame, probs: np.ndarray, out_path: Path) -> pd.DataFrame:
    out = df_meta.copy()
    exp_grade = (probs * np.arange(1, 6)[None, :]).sum(axis=1)
    out["pred_grade"] = probs.argmax(axis=1) + 1
    out["expected_grade"] = exp_grade
    out["pred_grade_round"] = np.clip(np.round(exp_grade), 1, 5).astype(int)
    for g in range(5):
        out[f"prob_g{g+1}"] = probs[:, g]
    out.to_csv(out_path, index=False)
    return out


def save_fold_outputs_and_plots(
    fold_col: str,
    fold_rdir: Path,
    fold_pdir: Path,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_val_true: np.ndarray,
    y_tst_true: np.ndarray,
    p_val_base: np.ndarray,
    p_tst_base: np.ndarray,
    p_val_ft: np.ndarray,
    p_tst_ft: np.ndarray,
    p_val_ft_1v: np.ndarray,
    p_tst_ft_1v: np.ndarray,
    tot_b: int,
    trn_b: int,
    tot_f: int,
    trn_f: int,
    time_base: float,
    time_ft: float,
    ep_base: int,
    ep_ft: int,
    hist_base: pd.DataFrame | None = None,
    hist_ft: pd.DataFrame | None = None,
    p_val_seq: np.ndarray | None = None,
    p_tst_seq: np.ndarray | None = None,
    metrics_val_seq: dict | None = None,
    metrics_tst_seq: dict | None = None,
    seq_accepted: bool = False,
):
    tag = CFG["file_tag"]
    disp = CFG["model_display"]

    metrics_val_base = evaluate_predictions(y_val_true, p_val_base)
    metrics_tst_base = evaluate_predictions(y_tst_true, p_tst_base)
    metrics_val_ft   = evaluate_predictions(y_val_true, p_val_ft)
    metrics_tst_ft   = evaluate_predictions(y_tst_true, p_tst_ft)
    metrics_val_1v   = evaluate_predictions(y_val_true, p_val_ft_1v)
    metrics_tst_1v   = evaluate_predictions(y_tst_true, p_tst_ft_1v)

    comp_df = pd.DataFrame({
        "Metric": list(metrics_tst_base.keys()),
        f"{disp} Base (Val)":  [metrics_val_base[k] for k in metrics_tst_base.keys()],
        f"{disp} FT (Val)":    [metrics_val_ft[k]   for k in metrics_tst_base.keys()],
        f"{disp} Base (Test)": [metrics_tst_base[k] for k in metrics_tst_base.keys()],
        f"{disp} FT (Test)":   [metrics_tst_ft[k]   for k in metrics_tst_base.keys()],
    })
    comp_df["Test_Delta (FT - Base)"] = comp_df[f"{disp} FT (Test)"] - comp_df[f"{disp} Base (Test)"]
    comp_df.to_csv(fold_rdir / "base_vs_ft_comparison.csv", index=False)

    save_preds_csv(val_df,  p_val_base, fold_rdir / f"base_{tag}_val_predictions.csv")
    save_preds_csv(val_df,  p_val_ft,   fold_rdir / f"ft_{tag}_val_predictions.csv")
    save_preds_csv(test_df, p_tst_base, fold_rdir / f"base_{tag}_test_predictions.csv")
    pred_ft_df = save_preds_csv(test_df, p_tst_ft, fold_rdir / f"ft_{tag}_test_predictions.csv")
    if CFG["use_tta"]:
        save_preds_csv(val_df,  p_val_ft_1v, fold_rdir / f"ft_{tag}_1view_val_predictions.csv")
        save_preds_csv(test_df, p_tst_ft_1v, fold_rdir / f"ft_{tag}_1view_test_predictions.csv")

    if hist_base is not None and hist_ft is not None and len(hist_base) and len(hist_ft):
        hist_base.to_csv(fold_rdir / "history_base.csv", index=False)
        hist_ft.to_csv(fold_rdir / "history_ft.csv", index=False)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
        axes[0].plot(hist_base["epoch"], hist_base["train_loss"], "--", label="Base Train")
        axes[0].plot(hist_base["epoch"], hist_base["val_loss"], "-",  label="Base Val")
        axes[0].plot(hist_ft["epoch"],   hist_ft["train_loss"], "--", label="FT Train")
        axes[0].plot(hist_ft["epoch"],   hist_ft["val_loss"], "-",  label="FT Val")
        axes[0].set_title("CalibratedOrdinal Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(alpha=0.3)

        axes[1].plot(hist_base["epoch"], hist_base["val_QWK"], "-o", markersize=3, label=f"Base ({metrics_val_base['QWK']:.3f})")
        axes[1].plot(hist_ft["epoch"],   hist_ft["val_QWK"], "-s", markersize=3, label=f"FT ({metrics_val_ft['QWK']:.3f})")
        axes[1].set_title("Val QWK"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(alpha=0.3)

        axes[2].plot(hist_base["epoch"], hist_base["val_Balanced_Acc"], "-o", markersize=3, label=f"Base ({metrics_val_base['Balanced_Acc']:.3f})")
        axes[2].plot(hist_ft["epoch"],   hist_ft["val_Balanced_Acc"], "-s", markersize=3, label=f"FT ({metrics_val_ft['Balanced_Acc']:.3f})")
        axes[2].set_title("Val Balanced Acc"); axes[2].set_xlabel("Epoch"); axes[2].legend(); axes[2].grid(alpha=0.3)
        plt.suptitle(f"{disp} ({fold_col}): Training Dynamics", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(fold_pdir / "training_curves_base_vs_ft.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, probs, lbl in [
        (axes[0], p_tst_base, f"Base (Test)\nQWK={metrics_tst_base['QWK']:.3f} | BA={metrics_tst_base['Balanced_Acc']:.3f}"),
        (axes[1], p_tst_ft,   f"FT-V5 (Test)\nQWK={metrics_tst_ft['QWK']:.3f} | Rnd={metrics_tst_ft['QWK_Round']:.3f}"),
    ]:
        cm = confusion_matrix(y_tst_true + 1, probs.argmax(1) + 1, labels=[1, 2, 3, 4, 5])
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.array([[f"{cm[i,j]}\n({100*cm_norm[i,j]:.0f}%)" for j in range(5)] for i in range(5)])
        sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
                    xticklabels=["G1", "G2", "G3", "G4", "G5"],
                    yticklabels=["G1", "G2", "G3", "G4", "G5"], ax=ax, cbar=False)
        ax.set_xlabel("Predicted Grade"); ax.set_ylabel("True Grade"); ax.set_title(lbl, fontsize=10, fontweight="bold")
    plt.suptitle(f"{disp} ({fold_col}): Test Confusion Matrices (n={len(y_tst_true)})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fold_pdir / "confusion_matrices_test_base_vs_ft.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    f1_base = f1_score(y_tst_true + 1, p_tst_base.argmax(1) + 1, labels=[1, 2, 3, 4, 5], average=None, zero_division=0)
    f1_ft   = f1_score(y_tst_true + 1, p_tst_ft.argmax(1) + 1,   labels=[1, 2, 3, 4, 5], average=None, zero_division=0)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    x_pos = np.arange(5); w = 0.36
    axes[0].bar(x_pos - w/2, f1_base, width=w, label="Base", alpha=0.85)
    axes[0].bar(x_pos + w/2, f1_ft,   width=w, label="FT-V5", alpha=0.85)
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels(["G1", "G2", "G3", "G4", "G5"])
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("F1"); axes[0].set_title("Per-Grade Test F1"); axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)

    lvl_stats = [{"ivd_label": f"IVD_{lvl}", "MAE": mean_absolute_error(grp["pfirrmann_grade"], grp["pred_grade"]), "n": len(grp)} for lvl, grp in pred_ft_df.groupby("ivd_label")]
    lvl_df = pd.DataFrame(lvl_stats).reset_index(drop=True)
    axes[1].bar(lvl_df["ivd_label"], lvl_df["MAE"], color="teal", alpha=0.85)
    axes[1].set_ylabel("MAE (Grades)"); axes[1].set_title(f"{disp} ({fold_col}) Test Error by Disc Level"); axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fold_pdir / "per_grade_f1_and_level_breakdown.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary_payload = {
        "exp_name": CFG["exp_name"],
        "pipeline_version": CFG["pipeline_version"],
        "model_id": CFG["model_id"],
        "fold_col": fold_col,
        "params": {
            "base_total": int(tot_b),
            "base_trainable": int(trn_b),
            "ft_total": int(tot_f),
            "ft_trainable": int(trn_f),
        },
        "timing_sec": {
            "base": round(float(time_base), 2),
            "ft": round(float(time_ft), 2),
        },
        "best_epoch": {
            "base": int(ep_base),
            "ft": int(ep_ft),
        },
        "seq_accepted": bool(seq_accepted),
        "val_metrics": {"base": metrics_val_base, "ft": metrics_val_ft, "ft_1view": metrics_val_1v, "seq": metrics_val_seq},
        "test_metrics": {"base": metrics_tst_base, "ft": metrics_tst_ft, "ft_1view": metrics_tst_1v, "seq": metrics_tst_seq},
    }
    with open(fold_rdir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    return summary_payload


def run_single_fold(fold_col: str) -> dict:
    tag = CFG["file_tag"]
    _, fold_cdir, fold_rdir, fold_pdir = get_fold_dirs(fold_col)

    (train_loader, val_loader, test_loader), (train_df, val_df, test_df), class_weights, scaler_stats = make_dataloaders_for_fold(
        fold_col, IMG_MEAN, IMG_STD
    )
    criterion = CalibratedOrdinalLossV5(
        class_weights=class_weights,
        focal_gamma=CFG["focal_gamma"],
        ordinal_weight=CFG["ordinal_loss_weight"],
        rank_weight=CFG["rank_loss_weight"],
        margin_per_grade=CFG["rank_margin_per_grade"],
    ).to(DEVICE)

    base_ckpt_path = fold_cdir / f"best_base_{tag}.pt"
    last_base_path = fold_cdir / f"last_base_{tag}.pt"
    ft_ckpt_path   = fold_cdir / f"best_ft_{tag}.pt"
    last_ft_path   = fold_cdir / f"last_ft_{tag}.pt"

    # ---------- Stage A: Base (Frozen Backbone + EPCosineHeadV5) ----------
    set_seed(CFG["seed"])
    model_base = build_model_for_stage("base").to(DEVICE)
    tot_b, trn_b = count_params(model_base)
    opt_base = torch.optim.AdamW(
        [p for p in model_base.parameters() if p.requires_grad],
        lr=CFG["base_lr"],
        weight_decay=CFG["base_weight_decay"],
    )
    sched_base = torch.optim.lr_scheduler.CosineAnnealingLR(opt_base, T_max=CFG["base_epochs"], eta_min=1e-6)

    hist_base, time_base, ep_base = run_training_stage(
        f"Base-{CFG['model_display']}",
        model_base, opt_base, sched_base, criterion,
        train_loader, val_loader,
        epochs=CFG["base_epochs"],
        patience=CFG["base_patience"],
        ckpt_path=base_ckpt_path,
        last_ckpt_path=last_base_path,
        fold_col=fold_col,
        scaler_stats=scaler_stats,
    )
    ckpt_b = torch.load(base_ckpt_path, map_location=DEVICE, weights_only=False)
    model_base.load_state_dict(ckpt_b["model_state_dict"])
    y_val_true, p_val_base, _ = predict_loader(model_base, val_loader, use_tta=False)
    y_tst_true, p_tst_base, _ = predict_loader(model_base, test_loader, use_tta=False)

    base_head_sd = {
        k[len("head."):]: v.cpu()
        for k, v in ckpt_b["model_state_dict"].items()
        if k.startswith("head.")
    }
    del model_base, opt_base, sched_base, ckpt_b
    gc.collect(); torch.cuda.empty_cache()

    # ---------- Stage B: Goldilocks 2-Block FT + Gentle L2-SP + Cosine Classifier ----------
    set_seed(CFG["seed"])
    model_ft = build_model_for_stage("ft").to(DEVICE)
    if CFG["init_ft_head_from_base"] and base_head_sd:
        model_ft.head.load_state_dict(base_head_sd)
        print(f"  ↳ [{fold_col}] Initialized FT MaskAttnPool head from Best Base (Ep {ep_base})")

    tot_f, trn_f = count_params(model_ft)
    param_groups = build_llrd_param_groups(
        model_ft,
        backbone_top_lr=CFG["ft_backbone_lr"],
        head_lr=CFG["ft_head_lr"],
        backbone_wd=CFG["ft_weight_decay"],
        head_wd=CFG["ft_head_weight_decay"],
        llrd_decay=CFG["ft_llrd_decay"],
    )
    print(f"  ↳ [{fold_col}] FT trainable={trn_f:,} / {tot_f:,} params | UnfrozenLastN={CFG['ft_unfreeze_last_n_blocks']} | L2-SP={CFG['ft_l2sp_alpha']} | DropPath={CFG['ft_drop_path_rate']} ({len(param_groups)} LLRD groups)")
    opt_ft = torch.optim.AdamW(param_groups)

    warmup_ep = CFG["ft_warmup_epochs"]
    total_ep  = CFG["ft_epochs"]
    def lr_lambda(epoch_idx):
        if epoch_idx < warmup_ep:
            return float(epoch_idx + 1) / float(max(1, warmup_ep))
        prog = float(epoch_idx - warmup_ep) / float(max(1, total_ep - warmup_ep))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * prog)))
    sched_ft = torch.optim.lr_scheduler.LambdaLR(opt_ft, lr_lambda=lr_lambda)

    hist_ft, time_ft, ep_ft = run_training_stage(
        f"FT-{CFG['model_display']}",
        model_ft, opt_ft, sched_ft, criterion,
        train_loader, val_loader,
        epochs=CFG["ft_epochs"],
        patience=CFG["ft_patience"],
        ckpt_path=ft_ckpt_path,
        last_ckpt_path=last_ft_path,
        fold_col=fold_col,
        scaler_stats=scaler_stats,
        warmup_epochs_guard=CFG["ft_warmup_epochs"],
    )
    ckpt_f = torch.load(ft_ckpt_path, map_location=DEVICE, weights_only=False)
    model_ft.load_state_dict(ckpt_f["model_state_dict"])

    lw_vals = torch.softmax(model_ft.head.layer_weights.detach().cpu(), dim=0).numpy().round(3).tolist()
    print(f"  ↳ [{fold_col}] Learned block weights [-7,-4,-1] = {lw_vals}")

    _, p_val_ft, p_val_ft_1v = predict_loader(model_ft, val_loader, use_tta=CFG["use_tta"])
    _, p_tst_ft, p_tst_ft_1v = predict_loader(model_ft, test_loader, use_tta=CFG["use_tta"])


    p_val_seq, p_tst_seq, seq_accepted, time_seq = run_stage_c_spine_seq(
        model_ft=model_ft,
        criterion=criterion,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        scaler_stats=scaler_stats,
        fold_cdir=fold_cdir,
        fold_col=fold_col,
        p_val_ft_tta=p_val_ft,
        p_tst_ft_tta=p_tst_ft,
    )
    metrics_val_seq = evaluate_predictions(y_val_true, p_val_seq)
    metrics_tst_seq = evaluate_predictions(y_tst_true, p_tst_seq)
    save_preds_csv(val_df,  p_val_seq, fold_rdir / f"seq_{tag}_val_predictions.csv")
    save_preds_csv(test_df, p_tst_seq, fold_rdir / f"seq_{tag}_test_predictions.csv")

    del model_ft, opt_ft, sched_ft, ckpt_f, criterion
    del train_loader, val_loader, test_loader
    gc.collect(); torch.cuda.empty_cache()

    res = save_fold_outputs_and_plots(
        fold_col=fold_col,
        fold_rdir=fold_rdir,
        fold_pdir=fold_pdir,
        val_df=val_df,
        test_df=test_df,
        y_val_true=y_val_true,
        y_tst_true=y_tst_true,
        p_val_base=p_val_base,
        p_tst_base=p_tst_base,
        p_val_ft=p_val_ft,
        p_tst_ft=p_tst_ft,
        p_val_ft_1v=p_val_ft_1v,
        p_tst_ft_1v=p_tst_ft_1v,
        tot_b=tot_b,
        trn_b=trn_b,
        tot_f=tot_f,
        trn_f=trn_f,
        time_base=time_base,
        time_ft=time_ft,
        ep_base=ep_base,
        ep_ft=ep_ft,
        hist_base=hist_base,
        hist_ft=hist_ft,
        p_val_seq=p_val_seq,
        p_tst_seq=p_tst_seq,
        metrics_val_seq=metrics_val_seq,
        metrics_tst_seq=metrics_tst_seq,
        seq_accepted=seq_accepted,
    )

    if CFG["cleanup_last_ckpt_on_fold_done"] and is_fold_complete(fold_col):
        for p in [last_base_path, last_ft_path]:
            if p.exists():
                p.unlink()

    return res
fold_summaries = {}

for fcol in CFG["folds_to_run"]:
    print(f"\n============================================================")
    print(f"🚀 Processing {CFG['model_display']} — {fcol}")
    print(f"============================================================")
    _, _, rdir, _ = get_fold_dirs(fcol)

    if CFG["skip_completed_folds"] and is_fold_complete(fcol):
        print(f"⏭️ Skipping {fcol} (already completed at {rdir}).")
        fold_summaries[fcol] = json.loads((rdir / "experiment_summary.json").read_text(encoding="utf-8"))
        continue

    res = run_single_fold(fcol)
    fold_summaries[fcol] = res
    print(
        f"✅ Done {fcol} | Val QWK={res['val_metrics']['ft']['QWK']:.4f} | "
        f"Test QWK(argmax)={res['test_metrics']['ft']['QWK']:.4f} | "
        f"Test QWK(round)={res['test_metrics']['ft']['QWK_Round']:.4f} | "
        f"(1-View={res['test_metrics']['ft_1view']['QWK']:.4f})"
    )

print(f"\n🎉 Completed loop for folds: {list(fold_summaries.keys())}")

def eval_with_custom_preds(y_true_1to5: np.ndarray, y_pred_1to5: np.ndarray) -> dict:
    severe_mask = np.isin(y_true_1to5, [4, 5])
    sev_err = float(np.mean(np.isin(y_pred_1to5[severe_mask], [1, 2]))) if severe_mask.any() else 0.0
    map_3 = np.array([0, 0, 0, 1, 2, 2])
    y3_t, y3_p = map_3[y_true_1to5], map_3[y_pred_1to5]
    return {
        "QWK": float(cohen_kappa_score(y_true_1to5, y_pred_1to5, weights="quadratic")),
        "Balanced_Acc": float(balanced_accuracy_score(y_true_1to5, y_pred_1to5)),
        "Macro_F1": float(f1_score(y_true_1to5, y_pred_1to5, labels=[1, 2, 3, 4, 5], average="macro", zero_division=0)),
        "Accuracy": float(accuracy_score(y_true_1to5, y_pred_1to5)),
        "MAE_Grade": float(mean_absolute_error(y_true_1to5, y_pred_1to5)),
        "Within_1_Acc": float(np.mean(np.abs(y_true_1to5 - y_pred_1to5) <= 1)),
        "Severe_to_Normal_Err": sev_err,
        "3Class_Macro_F1": float(f1_score(y3_t, y3_p, labels=[0, 1, 2], average="macro", zero_division=0)),
    }


def aggregate_model_5fold():
    tag = CFG["file_tag"]
    disp = CFG["model_display"]
    folds = [f"{i}_fold" for i in range(1, 6) if is_fold_complete(f"{i}_fold")]
    if not folds:
        raise RuntimeError(f"No completed folds found under {CV_ROOT}")
    if len(folds) < 5:
        print(f"⚠️ Warning: only {len(folds)}/5 folds completed so far: {folds}")

    per_fold_rows, ft_tta_rows = [], []
    oof_dfs = {"base": [], "ft": [], "seq": []}
    test_dfs = {"base": [], "ft": [], "seq": []}
    pcols = [f"prob_g{g}" for g in range(1, 6)]

    for fcol in folds:
        _, _, rdir, _ = get_fold_dirs(fcol)
        s = json.loads((rdir / "experiment_summary.json").read_text(encoding="utf-8"))
        if "ft_1view" in s.get("test_metrics", {}):
            ft_tta_rows.append({
                "Fold": fcol,
                "OOF_1View_QWK": s["val_metrics"]["ft_1view"]["QWK"],
                "OOF_5ViewTTA_QWK": s["val_metrics"]["ft"]["QWK"],
                "Test_1View_QWK": s["test_metrics"]["ft_1view"]["QWK"],
                "Test_5ViewTTA_QWK": s["test_metrics"]["ft"]["QWK"],
                "Test_5ViewTTA_Rnd": s["test_metrics"]["ft"]["QWK_Round"],
            })
        for stage in ["base", "ft", "seq"]:
            for split_name, mdict in [("val", s["val_metrics"][stage]), ("test", s["test_metrics"][stage])]:
                per_fold_rows.append({"Model": disp, "Fold": fcol, "Stage": stage, "Split": split_name, **mdict})
            oof_df = pd.read_csv(rdir / f"{stage}_{tag}_val_predictions.csv")
            oof_df["fold_col"] = fcol
            oof_dfs[stage].append(oof_df)
            tst_df = pd.read_csv(rdir / f"{stage}_{tag}_test_predictions.csv").sort_values("sample_id").reset_index(drop=True)
            test_dfs[stage].append(tst_df)

    folds_df = pd.DataFrame(per_fold_rows)
    folds_df.to_csv(SUMMARY_DIR / "folds_per_fold_metrics.csv", index=False)

    summary_out = {
        "exp_name": CFG["exp_name"],
        "model_id": CFG["model_id"],
        "model_display": disp,
        "completed_folds": folds,
        "mean_std": {},
        "oof_validation": {},
        "ensemble_test": {},
        "optimized_rounder": {},
    }

    metric_keys = [k for k in per_fold_rows[0].keys() if k not in ("Model", "Fold", "Stage", "Split")]
    for stage in ["base", "ft", "seq"]:
        summary_out["mean_std"][stage] = {}
        for sp in ["val", "test"]:
            sub = folds_df[(folds_df["Stage"] == stage) & (folds_df["Split"] == sp)]
            summary_out["mean_std"][stage][sp] = {
                k: {"mean": float(sub[k].mean()), "std": float(sub[k].std(ddof=1)) if len(sub) > 1 else 0.0}
                for k in metric_keys
            }

    table_rows, oof_full, ens_full = [], {}, {}
    for stage in ["base", "ft", "seq"]:
        oof_cat = pd.concat(oof_dfs[stage], ignore_index=True).sort_values("sample_id").reset_index(drop=True)
        assert oof_cat["sample_id"].is_unique, f"Duplicate sample_id in OOF {stage}!"
        oof_cat.to_csv(SUMMARY_DIR / f"oof_{stage}_{tag}_predictions.csv", index=False)
        oof_full[stage] = oof_cat

        m_oof = evaluate_predictions(oof_cat["target"].to_numpy(dtype=int), oof_cat[pcols].to_numpy(dtype=float))
        m_oof_2d = evaluate_predictions(
            oof_cat.loc[oof_cat["mr_acq_type"] == "2D", "target"].to_numpy(dtype=int),
            oof_cat.loc[oof_cat["mr_acq_type"] == "2D", pcols].to_numpy(dtype=float),
        )
        m_oof_3d = evaluate_predictions(
            oof_cat.loc[oof_cat["mr_acq_type"] == "3D", "target"].to_numpy(dtype=int),
            oof_cat.loc[oof_cat["mr_acq_type"] == "3D", pcols].to_numpy(dtype=float),
        ) if (oof_cat["mr_acq_type"] == "3D").any() else {}
        summary_out["oof_validation"][stage] = {
            "n_patients": int(oof_cat["patient_id"].nunique()),
            "n_discs": int(len(oof_cat)),
            "all": m_oof,
            "2D": m_oof_2d,
            "3D": m_oof_3d,
        }

        ref = test_dfs[stage][0].copy()
        for df_other in test_dfs[stage][1:]:
            assert (df_other["sample_id"].values == ref["sample_id"].values).all(), "Test alignment mismatch!"
        ens_probs = np.mean([df_k[pcols].to_numpy(dtype=float) for df_k in test_dfs[stage]], axis=0)
        ens_exp = (ens_probs * np.arange(1, 6)[None, :]).sum(axis=1)
        ref["pred_grade"] = ens_probs.argmax(axis=1) + 1
        ref["expected_grade"] = ens_exp
        ref["pred_grade_round"] = np.clip(np.round(ens_exp), 1, 5).astype(int)
        for g_idx, pc in enumerate(pcols):
            ref[pc] = ens_probs[:, g_idx]

        oof_opt_preds = np.zeros(len(oof_cat), dtype=int)
        oof_y_true = oof_cat["pfirrmann_grade"].to_numpy(dtype=int)
        oof_cont = oof_cat["expected_grade"].to_numpy(dtype=float)
        for fcol in folds:
            tr_mask = (oof_cat["fold_col"] != fcol).to_numpy()
            va_mask = (oof_cat["fold_col"] == fcol).to_numpy()
            if tr_mask.any() and va_mask.any():
                rounder_k = OptimizedRounder().fit(oof_y_true[tr_mask], oof_cont[tr_mask])
                oof_opt_preds[va_mask] = rounder_k.predict(oof_cont[va_mask])
            elif va_mask.any():
                oof_opt_preds[va_mask] = oof_cat.loc[va_mask, "pred_grade_round"].to_numpy(dtype=int)

        full_rounder = OptimizedRounder().fit(oof_y_true, oof_cont)
        ens_y_true = ref["pfirrmann_grade"].to_numpy(dtype=int)
        ens_opt_preds = full_rounder.predict(ens_exp)
        ref["pred_grade_optrnd"] = ens_opt_preds
        ref.to_csv(SUMMARY_DIR / f"ensemble_{stage}_{tag}_test_predictions.csv", index=False)
        ens_full[stage] = ref

        m_ens = evaluate_predictions(ref["target"].to_numpy(dtype=int), ens_probs)
        m_ens_2d = evaluate_predictions(
            ref.loc[ref["mr_acq_type"] == "2D", "target"].to_numpy(dtype=int),
            ref.loc[ref["mr_acq_type"] == "2D", pcols].to_numpy(dtype=float),
        )
        m_ens_3d = evaluate_predictions(
            ref.loc[ref["mr_acq_type"] == "3D", "target"].to_numpy(dtype=int),
            ref.loc[ref["mr_acq_type"] == "3D", pcols].to_numpy(dtype=float),
        ) if (ref["mr_acq_type"] == "3D").any() else {}
        summary_out["ensemble_test"][stage] = {
            "n_patients": int(ref["patient_id"].nunique()),
            "n_discs": int(len(ref)),
            "all": m_ens,
            "2D": m_ens_2d,
            "3D": m_ens_3d,
        }

        opt_oof_m = eval_with_custom_preds(oof_y_true, oof_opt_preds)
        opt_ens_m = eval_with_custom_preds(ens_y_true, ens_opt_preds)
        summary_out["optimized_rounder"][stage] = {
            "thresholds": [round(float(c), 4) for c in full_rounder.coef_],
            "oof_nested": opt_oof_m,
            "ensemble_test": opt_ens_m,
        }

        ms_tst = summary_out["mean_std"][stage]["test"]
        table_rows.extend([
            {"Stage": stage, "Eval_Mode": f"{len(folds)}Fold_Test_Mean_SD", "QWK_Argmax": f"{ms_tst['QWK']['mean']:.4f} ± {ms_tst['QWK']['std']:.4f}", "QWK_Round": f"{ms_tst['QWK_Round']['mean']:.4f} ± {ms_tst['QWK_Round']['std']:.4f}", "QWK_OptRnd": "—", "Acc_Argmax": f"{ms_tst['Accuracy']['mean']:.4f}", "LogLoss": f"{ms_tst['Log_Loss']['mean']:.4f}", "ECE": "—", "Conf70_Wrong": "—"},
            {"Stage": stage, "Eval_Mode": f"OOF_Val ({oof_cat['patient_id'].nunique()} pts)", "QWK_Argmax": f"{m_oof['QWK']:.4f}", "QWK_Round": f"{m_oof['QWK_Round']:.4f}", "QWK_OptRnd": f"{opt_oof_m['QWK']:.4f}", "Acc_Argmax": f"{m_oof['Accuracy']:.4f}", "LogLoss": f"{m_oof['Log_Loss']:.4f}", "ECE": f"{m_oof['ECE']:.4f}", "Conf70_Wrong": f"{100*m_oof['Conf70_Wrong']:.2f}%"},
            {"Stage": stage, "Eval_Mode": f"{len(folds)}Fold_Ensemble_Test", "QWK_Argmax": f"{m_ens['QWK']:.4f}", "QWK_Round": f"{m_ens['QWK_Round']:.4f}", "QWK_OptRnd": f"{opt_ens_m['QWK']:.4f}", "Acc_Argmax": f"{m_ens['Accuracy']:.4f}", "LogLoss": f"{m_ens['Log_Loss']:.4f}", "ECE": f"{m_ens['ECE']:.4f}", "Conf70_Wrong": f"{100*m_ens['Conf70_Wrong']:.2f}%"},
            {"Stage": stage, "Eval_Mode": f"{len(folds)}Fold_Ensemble_Test_2D", "QWK_Argmax": f"{m_ens_2d['QWK']:.4f}", "QWK_Round": f"{m_ens_2d['QWK_Round']:.4f}", "QWK_OptRnd": "—", "Acc_Argmax": f"{m_ens_2d['Accuracy']:.4f}", "LogLoss": f"{m_ens_2d['Log_Loss']:.4f}", "ECE": f"{m_ens_2d['ECE']:.4f}", "Conf70_Wrong": f"{100*m_ens_2d['Conf70_Wrong']:.2f}%"},
            {"Stage": stage, "Eval_Mode": f"{len(folds)}Fold_Ensemble_Test_3D", "QWK_Argmax": f"{m_ens_3d.get('QWK', float('nan')):.4f}", "QWK_Round": f"{m_ens_3d.get('QWK_Round', float('nan')):.4f}", "QWK_OptRnd": "—", "Acc_Argmax": f"{m_ens_3d.get('Accuracy', float('nan')):.4f}", "LogLoss": f"{m_ens_3d.get('Log_Loss', float('nan')):.4f}", "ECE": f"{m_ens_3d.get('ECE', float('nan')):.4f}", "Conf70_Wrong": "—"},
        ])

    sum_df = pd.DataFrame(table_rows)
    sum_df.to_csv(SUMMARY_DIR / "summary_table_mean_std_oof_ensemble.csv", index=False)
    with open(SUMMARY_DIR / "summary_5fold.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)

    print(f"\n🏆 {disp} — V5 5-FOLD SUMMARY (Target vs MaxViT-Tiny: OOF QWK=0.7978, Test Rnd=0.7045):")
    print(sum_df.to_string(index=False))
    if ft_tta_rows:
        tta_df = pd.DataFrame(ft_tta_rows)
        print(
            f"\n🔭 FT TTA Ablation across {len(tta_df)} folds | "
            f"OOF Mean QWK 1-View={tta_df['OOF_1View_QWK'].mean():.4f} -> 5-View={tta_df['OOF_5ViewTTA_QWK'].mean():.4f} | "
            f"Test Mean QWK 1-View={tta_df['Test_1View_QWK'].mean():.4f} -> 5-View={tta_df['Test_5ViewTTA_QWK'].mean():.4f}"
        )
    print(f"📐 FT Powell Thresholds: {summary_out['optimized_rounder']['ft']['thresholds']}")

    ens_ft = ens_full["ft"]
    sub_234 = ens_ft[ens_ft["new_file_name"] == "234_t2"].sort_values("ivd_label")
    if len(sub_234):
        print("\n🔎 Spot Check Test Case `234_t2` (3D SPACE):")
        print(sub_234[["sample_id", "pfirrmann_grade", "pred_grade", "pred_grade_round", "pred_grade_optrnd", "expected_grade"]].to_string(index=False))

    ft_tst = folds_df[(folds_df["Stage"] == "ft") & (folds_df["Split"] == "test")].sort_values("Fold")
    ft_val = folds_df[(folds_df["Stage"] == "ft") & (folds_df["Split"] == "val")].sort_values("Fold")
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    xf = np.arange(len(folds)); w = 0.25
    ax.bar(xf - w, ft_val["QWK"], width=w, label="Val QWK (argmax)", color="#94a3b8")
    ax.bar(xf,     ft_tst["QWK"], width=w, label="Test QWK (argmax)", color="#2563eb")
    ax.bar(xf + w, ft_tst["QWK_Round"], width=w, label="Test QWK (round)", color="#059669")
    ax.axhline(summary_out["ensemble_test"]["ft"]["all"]["QWK_Round"], ls="--", color="#047857", label=f"5-Fold Ens Round ({summary_out['ensemble_test']['ft']['all']['QWK_Round']:.3f})")
    ax.set_xticks(xf); ax.set_xticklabels(folds); ax.set_ylim(0, 1.0); ax.set_ylabel("QWK")
    ax.set_title(f"{disp} (FT): Per-Fold Val vs Test QWK & 5-Fold Ensemble", fontweight="bold")
    ax.legend(ncol=2); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(SUMMARY_PLOT_DIR / "01_5fold_qwk_across_folds.png", dpi=200, bbox_inches="tight")
    plt.show(); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    oof_ft = oof_full["ft"]
    panels = [
        (axes[0], oof_ft["pfirrmann_grade"], oof_ft["pred_grade"],
         f"OOF Val Argmax (n={len(oof_ft)}, {oof_ft['patient_id'].nunique()} pts)\nQWK={summary_out['oof_validation']['ft']['all']['QWK']:.3f} | Rnd={summary_out['oof_validation']['ft']['all']['QWK_Round']:.3f}"),
        (axes[1], ens_ft["pfirrmann_grade"], ens_ft["pred_grade_round"],
         f"5-Fold Ensemble Test Round (n={len(ens_ft)}, {ens_ft['patient_id'].nunique()} pts)\nQWK(rnd)={summary_out['ensemble_test']['ft']['all']['QWK_Round']:.3f} | Arg={summary_out['ensemble_test']['ft']['all']['QWK']:.3f}"),
    ]
    for ax, yt, yp, title in panels:
        cm = confusion_matrix(yt, yp, labels=[1, 2, 3, 4, 5])
        cm_n = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.array([[f"{cm[i,j]}\n({100*cm_n[i,j]:.0f}%)" for j in range(5)] for i in range(5)])
        sns.heatmap(cm_n, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
                    xticklabels=["G1", "G2", "G3", "G4", "G5"],
                    yticklabels=["G1", "G2", "G3", "G4", "G5"], ax=ax, cbar=False)
        ax.set_xlabel("Predicted Grade"); ax.set_ylabel("True Grade"); ax.set_title(title, fontweight="bold")
    plt.suptitle(f"{disp} — 5-Fold OOF & Ensemble Confusion Matrices", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(SUMMARY_PLOT_DIR / "02_oof_and_ensemble_confusion_matrices.png", dpi=200, bbox_inches="tight")
    plt.show(); plt.close(fig)

    return summary_out

summary_5fold = aggregate_model_5fold()
print(f"\n📁 All V5 5-fold summary outputs saved to: {SUMMARY_DIR}")