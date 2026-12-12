from __future__ import annotations

import gc
import json
import math
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Suppress noisy third-party version check warnings before imports
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
warnings.filterwarnings("ignore", category=UserWarning, module="albumentations")

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.segmentation import watershed
from sklearn.metrics import cohen_kappa_score
from transformers import DINOv3ViTConfig, DINOv3ViTModel

# Ensure project root is on sys.path so Segment_Model.Baseline imports cleanly
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Segment_Model.Baseline import config as BaseCfg
from Segment_Model.Baseline import data as BaseData
from Segment_Model.Baseline import metrics as BaseMetrics
from Segment_Model.Baseline import model as BaseModel
from Segment_Model.Baseline import train as BaseTrain
from rfdetr import RFDETR


# ==============================================================================
# Constants & Canonical Project Paths
# ==============================================================================
APP_TITLE = "End to End for Classification Pfirrmann Grade"
CSV_PATH = PROJECT_ROOT / "merged_5fold.csv"
RAW_IMG_DIR = PROJECT_ROOT / "Spider_Dataset" / "images"
GT_MASK_DIR = PROJECT_ROOT / "Spider_Dataset" / "masks"
RFDETR_RUNS_ROOT = PROJECT_ROOT / "Segment_Model" / "RF_DETR" / "runs"
CLS_ROOT = PROJECT_ROOT / "Classification_Model" / "07_DINOv3_ViT_Small_V5_RFDETR"
NNUNET_RUNS_ROOT = PROJECT_ROOT / "Segment_Model" / "nnU_net" / "runs"
CLS_EXPC_ROOT = PROJECT_ROOT / "Classification_Model" / "07_DINOv3_ViT_Small_V5_nnU_net"
UNET_RUNS_ROOT = PROJECT_ROOT / "Segment_Model" / "Baseline" / "runs"
CLS_UNET_ROOT = PROJECT_ROOT / "Classification_Model" / "07_DINOv3_ViT_Small_V5_U_net"

PIPELINE_NNUNET = "nnunet"
PIPELINE_RFDETR = "rfdetr"
PIPELINE_UNET = "unet"
PIPELINE_LABELS: Dict[str, str] = {
    PIPELINE_NNUNET: "nnU-Net v2 (ResEnc) + DINOv3 V5 (ExpC)",
    PIPELINE_RFDETR: "RF-DETR + DINOv3 V5 (RF-DETR)",
    PIPELINE_UNET: "2D U-Net (Baseline) + DINOv3 V5 (U-Net)",
}
PIPELINE_STAGE_NAMES: Dict[str, Tuple[str, str]] = {
    PIPELINE_NNUNET: ("nnU-Net v2", "DINOv3 V5 (ExpC)"),
    PIPELINE_RFDETR: ("RF-DETR", "DINOv3 V5 (RF-DETR)"),
    PIPELINE_UNET: ("2D U-Net", "DINOv3 V5 (U-Net)"),
}

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]
TTA_VIEW_SPECS = [(1.00, 0.0), (1.04, 0.0), (0.96, 0.0), (1.00, 2.0), (1.00, -2.0)]

CAT_NAME_TO_SEM: Dict[str, int] = {
    "vertebra": BaseCfg.VERT,  # 1
    "disc": BaseCfg.DISC,      # 2
    "canal": BaseCfg.CANAL,    # 3
}
RFDETR_IDX_TO_SEM: Dict[int, int] = {
    0: BaseCfg.VERT,
    1: BaseCfg.DISC,
    2: BaseCfg.CANAL,
}

GRADE_DESCRIPTIONS: Dict[int, str] = {
    1: "Grade 1 — Normal (homogeneous bright hyperintense)",
    2: "Grade 2 — Mild (inhomogeneous hyperintense, clear boundary)",
    3: "Grade 3 — Moderate (intermediate gray, unclear boundary)",
    4: "Grade 4 — Severe (hypointense dark gray, moderate collapse)",
    5: "Grade 5 — End-Stage (hypointense black, collapsed disc space)",
}

GRADE_COLORS: Dict[int, str] = {
    1: "#16a34a",
    2: "#65a30d",
    3: "#d97706",
    4: "#ea580c",
    5: "#dc2626",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = (
    torch.bfloat16
    if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    else torch.float16
)


# ==============================================================================
# DINOv3-ViT-Small V5 Classifier Architecture (Exact Match to Training V5)
# ==============================================================================
class EfficientMaskCrossAttn(nn.Module):
    """ICLR 2026 Efficient Probing (EP) with spatial mask support (no redundant W_K matrix)."""

    def __init__(
        self,
        hidden_size: int = 384,
        n_queries: int = 4,
        q_dim: int = 48,
        attn_drop: float = 0.05,
    ) -> None:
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
    """Efficient Probing + FiLM Morphology Conditioning + L2-Normalized Cosine Classifier."""

    def __init__(
        self,
        hidden_size: int = 384,
        tab_dim: int = 7,
        num_ivd_levels: int = 10,
        num_classes: int = 5,
        tap_layers: Tuple[int, ...] = (-7, -4, -1),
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
    ) -> None:
        super().__init__()
        self.tap_layers = tuple(int(i) for i in tap_layers)
        self.mask_thresh = float(mask_thresh)
        self.use_film = bool(use_film)
        self.max_scale = float(cosine_max_scale)

        n_taps = len(self.tap_layers)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(n_taps)])
        self.layer_weights = nn.Parameter(torch.zeros(n_taps))

        self.disc_ep = EfficientMaskCrossAttn(
            hidden_size, n_queries=ep_disc_queries, q_dim=ep_q_dim, attn_drop=ep_attn_dropout
        )
        self.ctx_ep = EfficientMaskCrossAttn(
            hidden_size, n_queries=ep_ctx_queries, q_dim=ep_q_dim, attn_drop=ep_attn_dropout
        )
        self.cls_proj = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Dropout(0.10), nn.Linear(hidden_size, cls_proj_dim)
        )

        vis_dim = ep_disc_queries * ep_q_dim + ep_ctx_queries * ep_q_dim + cls_proj_dim
        self.vis_norm = nn.LayerNorm(vis_dim)

        self.ivd_emb = nn.Embedding(num_ivd_levels, 16)
        self.tab_net = nn.Sequential(
            nn.LayerNorm(tab_dim + 16), nn.Linear(tab_dim + 16, 64), nn.GELU()
        )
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
        empty = m.sum(dim=1, keepdim=True) == 0
        if empty.any():
            top1 = torch.zeros_like(m).scatter_(1, pooled.argmax(dim=1, keepdim=True), 1.0)
            m = torch.where(empty, top1, m)
        return m

    def forward(
        self,
        hidden_states: Tuple[torch.Tensor, ...],
        num_registers: int,
        disc_mask: torch.Tensor,
        ctx_mask: torch.Tensor,
        tab_feats: torch.Tensor,
        ivd_idx: torch.Tensor,
    ) -> torch.Tensor:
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

        tab_vec = self.tab_net(
            torch.cat([tab_feats.to(vis.dtype), self.ivd_emb(ivd_idx).to(vis.dtype)], dim=-1)
        )
        if self.use_film:
            gamma, beta = self.film_gen(tab_vec).chunk(2, dim=-1)
            vis = vis * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        h = self.bottleneck(torch.cat([vis, tab_vec], dim=-1))
        h_norm = F.normalize(h.float(), dim=-1)
        w_norm = F.normalize(self.prototypes.float(), dim=-1)
        scale = self.logit_scale.exp().clamp(max=self.max_scale)
        return scale * (h_norm @ w_norm.t())


class DINOv5ClassifierOffline(nn.Module):
    """Offline-instantiable DINOv3-ViT-Small V5 Classifier (loads all 243 tensors from `.pt` checkpoint)."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        backbone_cfg = DINOv3ViTConfig(
            hidden_size=384,
            intermediate_size=1536,
            num_hidden_layers=12,
            num_attention_heads=6,
            patch_size=16,
            image_size=224,
            num_register_tokens=4,
            use_gated_mlp=False,
        )
        self.backbone = DINOv3ViTModel(backbone_cfg)
        self.hidden_size = int(backbone_cfg.hidden_size)
        self.num_registers = int(backbone_cfg.num_register_tokens)
        self.head = EPCosineHeadV5(
            hidden_size=self.hidden_size,
            tab_dim=len(cfg["tab_cols"]),
            num_ivd_levels=int(cfg["num_ivd_levels"]),
            num_classes=int(cfg["num_classes"]),
            tap_layers=tuple(cfg["tap_layers"]),
            mask_thresh=float(cfg["mask_pool_thresh"]),
            ep_disc_queries=int(cfg["ep_disc_queries"]),
            ep_ctx_queries=int(cfg["ep_ctx_queries"]),
            ep_q_dim=int(cfg["ep_q_dim"]),
            ep_attn_dropout=float(cfg["ep_attn_dropout"]),
            cls_proj_dim=int(cfg["cls_proj_dim"]),
            head_hidden_dim=int(cfg["head_hidden_dim"]),
            head_dropout=float(cfg["head_dropout"]),
            bottleneck_dropout=float(cfg["bottleneck_dropout"]),
            use_film=bool(cfg["use_film"]),
            cosine_init_scale=float(cfg["cosine_init_scale"]),
            cosine_max_scale=float(cfg["cosine_max_scale"]),
        )

    def forward(
        self,
        x: torch.Tensor,
        disc_mask: torch.Tensor,
        ctx_mask: torch.Tensor,
        tab_feats: torch.Tensor,
        ivd_idx: torch.Tensor,
    ) -> torch.Tensor:
        out = self.backbone(pixel_values=x, output_hidden_states=True)
        return self.head(out.hidden_states, self.num_registers, disc_mask, ctx_mask, tab_feats, ivd_idx)


# ==============================================================================
# Model & Ground Truth Loading Helpers
# ==============================================================================
def get_available_folds(pipeline_key: str = PIPELINE_NNUNET) -> List[int]:
    """Return fold numbers (1..5) that have both Stage 1 & Stage 2 checkpoints present for `pipeline_key`."""
    avail: List[int] = []
    for k in range(1, 6):
        if pipeline_key == PIPELINE_NNUNET:
            seg_ckpt = NNUNET_RUNS_ROOT / f"{k}_fold" / "checkpoint_best.pth"
            cls_ckpt = CLS_EXPC_ROOT / f"fold_{k}" / "best_expc_dinov5.pt"
        elif pipeline_key == PIPELINE_UNET:
            seg_ckpt = UNET_RUNS_ROOT / f"{k}_fold" / "best.pt"
            cls_ckpt = CLS_UNET_ROOT / "runs" / f"fold_{k}" / "best_ft_dinov5.pt"
        else:
            seg_ckpt = RFDETR_RUNS_ROOT / f"{k}_fold" / "checkpoint_best_total.pth"
            cls_ckpt = CLS_ROOT / f"fold_{k}" / "best_ft_dinov5_rfdetr.pt"
        if seg_ckpt.exists() and cls_ckpt.exists():
            avail.append(k)
    return avail


@st.cache_data(show_spinner=False)
def load_ground_truth_manifest() -> Optional[pd.DataFrame]:
    """Load `merged_5fold.csv` for Predict vs. Ground Truth comparison."""
    if not CSV_PATH.exists():
        return None
    df = pd.read_csv(CSV_PATH)
    df["new_file_name"] = df["new_file_name"].astype(str).str.strip()
    return df


def get_available_cases(
    gt_manifest: Optional[pd.DataFrame],
    fold_idx: int,
) -> List[Dict[str, Any]]:
    """Return all available `*_t2.mha` cases in `Spider_Dataset/images/` sorted numerically by patient ID."""
    cases: List[Dict[str, Any]] = []
    if gt_manifest is not None and len(gt_manifest) > 0:
        fold_col = f"{fold_idx}_fold"
        df_s = gt_manifest.copy()
        df_s["_pat_num"] = pd.to_numeric(df_s["Patient"], errors="coerce").fillna(999999).astype(int)
        df_s = df_s.sort_values(["_pat_num", "new_file_name"]).reset_index(drop=True)
        for _, r in df_s.iterrows():
            stem = str(r["new_file_name"]).strip()
            fname = f"{stem}.mha"
            if (RAW_IMG_DIR / fname).exists():
                split_val = str(r[fold_col]).strip().lower() if fold_col in df_s.columns else "unknown"
                cases.append(
                    {
                        "filename": fname,
                        "stem": stem,
                        "patient_id": int(r["_pat_num"]),
                        "split": split_val,
                    }
                )
        return cases

    if RAW_IMG_DIR.exists():
        for p in sorted(RAW_IMG_DIR.glob("*_t2.mha"), key=lambda x: (int(x.stem.split("_")[0]) if x.stem.split("_")[0].isdigit() else 999999, x.name)):
            cases.append({"filename": p.name, "stem": p.stem, "patient_id": -1, "split": "unknown"})
    return cases


def _load_nnunet_checkpoint_in_memory(seg_ckpt: Path) -> Dict[str, Any]:
    """Instantiate exact nnU-Net v2 ResidualEncoderUNet directly from `checkpoint_best.pth` (no plans.json file needed)."""
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    ckpt = torch.load(seg_ckpt, map_location="cpu", weights_only=False)
    init_args = ckpt["init_args"]
    plans_manager = PlansManager(init_args["plans"])
    configuration_manager = plans_manager.get_configuration(init_args["configuration"])
    dataset_json = init_args["dataset_json"]
    label_manager = plans_manager.get_label_manager(dataset_json)

    num_input_channels = len(dataset_json.get("channel_names", {"0": "MRI"}))
    network = get_network_from_plans(
        configuration_manager.network_arch_class_name,
        configuration_manager.network_arch_init_kwargs,
        configuration_manager.network_arch_init_kwargs_req_import,
        num_input_channels,
        label_manager.num_segmentation_heads,
        allow_init=True,
        deep_supervision=False,
    )
    network.load_state_dict(ckpt["network_weights"], strict=True)
    network.to(DEVICE).eval()

    return {
        "network": network,
        "plans_manager": plans_manager,
        "configuration_manager": configuration_manager,
        "dataset_json": dataset_json,
        "label_manager": label_manager,
        "mirroring_axes": ckpt.get("inference_allowed_mirroring_axes", None),
        "trainer_name": ckpt.get("trainer_name", "nnUNetTrainer"),
    }


@st.cache_resource(show_spinner=False, max_entries=1)
def load_fold_models(pipeline_key: str, fold_idx: int) -> Dict[str, Any]:
    """Load Stage 1 segmentation model (nnU-Net v2, RF-DETR, or 2D U-Net) and Stage 2 DINOv3 V5 classifier for `fold_idx`."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if pipeline_key == PIPELINE_NNUNET:
        seg_ckpt = NNUNET_RUNS_ROOT / f"{fold_idx}_fold" / "checkpoint_best.pth"
        cls_ckpt = CLS_EXPC_ROOT / f"fold_{fold_idx}" / "best_expc_dinov5.pt"
        if not seg_ckpt.exists():
            raise FileNotFoundError(f"nnU-Net v2 checkpoint not found: {seg_ckpt}")
        if not cls_ckpt.exists():
            raise FileNotFoundError(f"DINOv3 V5 (ExpC) checkpoint not found: {cls_ckpt}")

        seg_model = _load_nnunet_checkpoint_in_memory(seg_ckpt)
        ivd_idx_offset = 201  # ExpC trained with clip(mask_id - 201, 0, 9)
    elif pipeline_key == PIPELINE_UNET:
        seg_ckpt = UNET_RUNS_ROOT / f"{fold_idx}_fold" / "best.pt"
        cls_ckpt = CLS_UNET_ROOT / "runs" / f"fold_{fold_idx}" / "best_ft_dinov5.pt"
        if not seg_ckpt.exists():
            raise FileNotFoundError(f"2D U-Net checkpoint not found: {seg_ckpt}")
        if not cls_ckpt.exists():
            raise FileNotFoundError(f"DINOv3 V5 (U-Net) checkpoint not found: {cls_ckpt}")

        seg_model = BaseModel.UNet2D(in_ch=1, n_classes=BaseCfg.N_CLASSES, base=32, levels=6)
        unet_sd = torch.load(seg_ckpt, map_location="cpu", weights_only=False)
        if isinstance(unet_sd, dict) and "model" in unet_sd:
            unet_sd = unet_sd["model"]
        seg_model.load_state_dict(unet_sd, strict=True)
        seg_model.to(DEVICE).eval()
        ivd_idx_offset = 200  # V5 (U-Net) trained with clip(mask_id - 200, 0, 9)
    else:
        seg_dir = RFDETR_RUNS_ROOT / f"{fold_idx}_fold"
        seg_ckpt = seg_dir / "checkpoint_best_total.pth"
        cls_ckpt = CLS_ROOT / f"fold_{fold_idx}" / "best_ft_dinov5_rfdetr.pt"
        if not seg_ckpt.exists():
            raise FileNotFoundError(f"RF-DETR checkpoint not found: {seg_ckpt}")
        if not cls_ckpt.exists():
            raise FileNotFoundError(f"DINOv3 V5 checkpoint not found: {cls_ckpt}")

        seg_model = RFDETR.from_checkpoint(str(seg_ckpt), device=str(DEVICE))
        tc_path = seg_dir / "training_config.json"
        if tc_path.exists():
            tc = json.loads(tc_path.read_text(encoding="utf-8"))
            if tc.get("class_names"):
                seg_model.model.class_names = tc["class_names"]
        ivd_idx_offset = 200  # RF-DETR V5 trained with clip(mask_id - 200, 0, 9)

    # Load DINOv3-ViT-Small V5 classifier offline (zero HF token needed)
    ckpt = torch.load(cls_ckpt, map_location="cpu", weights_only=False)
    cls_cfg = ckpt["cfg"]
    scaler_stats = dict(ckpt["scaler_stats"])
    if "tab_cols" not in scaler_stats:
        scaler_stats["tab_cols"] = list(ckpt.get("tab_cols") or cls_cfg["tab_cols"])

    cls_model = DINOv5ClassifierOffline(cls_cfg)
    cls_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    cls_model.to(DEVICE).eval()

    return {
        "pipeline_key": pipeline_key,
        "fold_idx": fold_idx,
        "seg_model": seg_model,
        "seg_ckpt_path": seg_ckpt,
        "cls_model": cls_model,
        "cls_ckpt_path": cls_ckpt,
        "cls_cfg": cls_cfg,
        "scaler_stats": scaler_stats,
        "ivd_idx_offset": ivd_idx_offset,
        "cls_val_metrics": ckpt.get("val_metrics") or {},
        "cls_epoch": ckpt.get("epoch", None),
    }


# ==============================================================================
# Stage 1: PIR Post-Processing + 3D Segmentation Pipelines (nnU-Net v2 / RF-DETR / 2D U-Net)
# ==============================================================================
PIR_PP: Dict[str, Any] = {
    "min_vert_mm3": 3000.0,
    "min_ivd_mm3": 1000.0,
    "min_canal_mm3": 2000.0,
    "ref_vert_h": 30.0,
    "ref_ivd_h": 10.0,
    "split_ratio": 2.1,
    "abs_max_vert_h": 48.0,
    "abs_max_ivd_h": 28.0,
    "max_pieces": 6,
    "merge_ivd_dy_mm": 18.0,
    "merge_vert_dy_mm": 20.0,
}
CONN6 = ndi.generate_binary_structure(3, 1)


def _orient_code(img: sitk.Image) -> str:
    return sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(img.GetDirection())


def _y_extent(mask: np.ndarray, sy: float) -> float:
    ys = np.where(mask.any(axis=(0, 2)))[0]
    return float((ys.max() - ys.min() + 1) * sy) if len(ys) else 0.0


def _split_component(
    comp: np.ndarray,
    sp: Tuple[float, float, float],
    k: int,
    ref_h: float,
) -> np.ndarray:
    edt = ndi.distance_transform_edt(comp, sampling=sp)
    ys = np.where(comp.any(axis=(0, 2)))[0]
    y0, y1 = int(ys.min()), int(ys.max())
    prof = ndi.gaussian_filter1d(edt.max(axis=(0, 2))[y0 : y1 + 1], sigma=max(1.0, 1.5 / sp[1]))
    dist = max(1, int(round(0.6 * ref_h / sp[1])))
    peaks, props = find_peaks(prof, distance=dist, prominence=0)
    if len(peaks) >= k:
        keep = np.sort(peaks[np.argsort(props["prominences"])[::-1][:k]]) + y0
        markers = np.zeros(comp.shape, np.int32)
        for i, py in enumerate(keep):
            sl = edt[:, py, :] * comp[:, py, :]
            z, x = np.unravel_index(np.argmax(sl), sl.shape)
            markers[z, py, x] = i + 1
        return watershed(-edt, markers, mask=comp)
    yy = np.arange(comp.shape[1])[None, :, None]
    b = np.clip(((yy - y0) * k) // (y1 - y0 + 1), 0, k - 1) + 1
    return np.where(comp, b, 0).astype(np.int32)


def _merge_same_level(
    inst: np.ndarray,
    n: int,
    sy: float,
    max_dy_mm: float,
) -> Tuple[np.ndarray, int]:
    if n <= 1:
        return inst, n
    cy = ndi.center_of_mass(inst > 0, inst, list(range(1, n + 1)))
    order = np.argsort([c[1] for c in cy])
    remap = np.zeros(n + 1, np.int32)
    cur_id = 1
    prev_y = cy[order[0]][1] * sy
    remap[order[0] + 1] = cur_id
    for idx in order[1:]:
        y_mm = cy[idx][1] * sy
        if abs(y_mm - prev_y) < max_dy_mm:
            remap[idx + 1] = cur_id
        else:
            cur_id += 1
            remap[idx + 1] = cur_id
            prev_y = y_mm
    return remap[inst], cur_id


def _split_verts_by_ivds(
    inst: np.ndarray,
    n: int,
    ivd_y_vox: List[float],
    sp: Tuple[float, float, float],
    min_mm3: float,
) -> Tuple[np.ndarray, int]:
    if n == 0 or not len(ivd_y_vox):
        return inst, n
    vox = float(np.prod(sp))
    out = np.zeros_like(inst)
    nid = 0
    margin = max(2, int(round(6.0 / sp[1])))
    for sl, i in zip(ndi.find_objects(inst), range(1, n + 1)):
        if sl is None:
            continue
        comp = inst[sl] == i
        y0, y1 = sl[1].start, sl[1].stop - 1
        cuts = sorted([int(round(y)) - y0 for y in ivd_y_vox if (y0 + margin) < y < (y1 - margin)])
        if not cuts:
            nid += 1
            out[sl][comp] = nid
            continue
        bounds = [0] + cuts + [comp.shape[1]]
        for a, b in zip(bounds[:-1], bounds[1:]):
            pc = np.zeros_like(comp)
            pc[:, a:b, :] = comp[:, a:b, :]
            if pc.sum() * vox >= min_mm3:
                nid += 1
                out[sl][pc] = nid
    return out, nid


def _pir_instances(
    binary: np.ndarray,
    sp: Tuple[float, float, float],
    min_mm3: float,
    ref_def: float,
    abs_max: float,
    P: Dict[str, Any],
    merge_dy_mm: float,
) -> Tuple[np.ndarray, int]:
    vox = float(np.prod(sp))
    lab, n = ndi.label(binary, structure=CONN6)
    if n == 0:
        return np.zeros(binary.shape, np.int32), 0
    sizes = ndi.sum(binary, lab, np.arange(1, n + 1)) * vox
    keep = [i + 1 for i, s in enumerate(sizes) if s >= min_mm3]
    objs = ndi.find_objects(lab)
    comps = [(objs[i - 1], lab[objs[i - 1]] == i) for i in keep]
    heights = [_y_extent(c, sp[1]) for _, c in comps]
    ref = float(np.clip(np.median(heights), 0.6 * ref_def, 1.4 * ref_def)) if len(heights) >= 3 else ref_def
    out = np.zeros(binary.shape, np.int32)
    nid = 0
    for (sl, comp), h in zip(comps, heights):
        pieces = [comp]
        if h > P["split_ratio"] * ref or h > abs_max:
            k0 = min(P["max_pieces"], max(2, int(round(h / ref))))
            for k in range(k0, 1, -1):
                lb = _split_component(comp, sp, k, ref)
                cand = [lb == j for j in range(1, k + 1)]
                if all(c.sum() * vox >= min_mm3 and _y_extent(c, sp[1]) >= 0.3 * ref for c in cand):
                    pieces = cand
                    break
        for pc in pieces:
            nid += 1
            out[sl][pc] = nid
    return _merge_same_level(out, nid, sp[1], merge_dy_mm)


def _order_ids(inst: np.ndarray, n: int) -> List[int]:
    if n == 0:
        return []
    cy = ndi.center_of_mass(inst > 0, inst, list(range(1, n + 1)))
    return [int(i) + 1 for i in np.argsort([-c[1] for c in cy])]


def semantic_to_spider_instances(pred_sitk: sitk.Image, P: Dict[str, Any] = PIR_PP) -> sitk.Image:
    """Exact PIR 3D instance post-processing converting 4-class semantic sitk.Image -> SPIDER IDs."""
    code = _orient_code(pred_sitk)
    pir = sitk.DICOMOrient(pred_sitk, "PIR")  # array (Z=sagittal, Y=S->I, X=A->P)
    sem = sitk.GetArrayFromImage(pir)
    sp = tuple(float(s) for s in pir.GetSpacing()[::-1])  # (z, y, x) mm

    cl, cn = ndi.label(sem == 3, structure=CONN6)
    canal = np.zeros(sem.shape, bool)
    if cn:
        sz = ndi.sum(sem == 3, cl, np.arange(1, cn + 1)) * np.prod(sp)
        for i, s in enumerate(sz):
            if s >= P["min_canal_mm3"]:
                canal |= cl == i + 1

    vert = (sem == 1) & ~canal
    ivd = (sem == 2) & ~canal
    vi, vn = _pir_instances(
        vert, sp, P["min_vert_mm3"], P["ref_vert_h"], P["abs_max_vert_h"], P, P["merge_vert_dy_mm"]
    )

    if vn > 0:
        v_pts = np.argwhere(vi > 0)
        vz_med, vx_med = np.median(v_pts[:, 0]) * sp[0], np.median(v_pts[:, 2]) * sp[2]
        dl, d_n = ndi.label(ivd, structure=CONN6)
        if d_n > 0:
            clean_ivd = np.zeros_like(ivd)
            for k in range(1, d_n + 1):
                pts = np.argwhere(dl == k)
                if abs(pts[:, 0].mean() * sp[0] - vz_med) <= 40.0 and abs(pts[:, 2].mean() * sp[2] - vx_med) <= 40.0:
                    clean_ivd |= dl == k
            ivd = clean_ivd

    di, dn = _pir_instances(
        ivd, sp, P["min_ivd_mm3"], P["ref_ivd_h"], P["abs_max_ivd_h"], P, P["merge_ivd_dy_mm"]
    )

    if dn > 0 and vn > 0:
        ivd_y = [c[1] for c in ndi.center_of_mass(di > 0, di, list(range(1, dn + 1)))]
        vi, vn = _split_verts_by_ivds(vi, vn, ivd_y, sp, P["min_vert_mm3"])
        vi, vn = _merge_same_level(vi, vn, sp[1], P["merge_vert_dy_mm"])

    out = np.zeros(sem.shape, np.int16)
    for r, i in enumerate(_order_ids(vi, vn)):
        if r < 99:
            out[vi == i] = r + 1
    for r, i in enumerate(_order_ids(di, dn)):
        if r < 9:
            out[di == i] = 201 + r
    out[canal] = 100

    img = sitk.GetImageFromArray(out)
    img.CopyInformation(pir)
    res = sitk.DICOMOrient(img, code)
    assert res.GetSize() == pred_sitk.GetSize()
    res.CopyInformation(pred_sitk)
    return res
def normalize_mri_to_uint8(vol: np.ndarray, clip_pct: Tuple[float, float] = (1.0, 99.0)) -> np.ndarray:
    """Volume-level [1, 99] percentile clipping + min-max scaling to uint8 [0, 255]."""
    vol_f = vol.astype(np.float32)
    lo, hi = np.percentile(vol_f, clip_pct)
    if hi <= lo:
        lo, hi = float(vol_f.min()), float(vol_f.max())
    if hi <= lo:
        return np.zeros(vol.shape, dtype=np.uint8)
    clipped = np.clip(vol_f, lo, hi)
    scaled = (clipped - lo) / (hi - lo)
    return np.clip(np.round(scaled * 255.0), 0, 255).astype(np.uint8)


def spacing_lsp(img_lps: sitk.Image) -> Tuple[float, float, float]:
    """Convert SimpleITK LPS spacing (x=L, y=P, z=S) to numpy array axis order (L, S, P)."""
    sx, sy, sz = img_lps.GetSpacing()
    return (float(sx), float(sz), float(sy))


def _resolve_sem_class(class_id: int, class_name: str) -> Optional[int]:
    if class_name in CAT_NAME_TO_SEM:
        return CAT_NAME_TO_SEM[class_name]
    return RFDETR_IDX_TO_SEM.get(int(class_id), None)


def run_rfdetr_3d_segmentation(
    seg_model: RFDETR,
    raw_img: sitk.Image,
    conf_thresh: float = 0.30,
    batch_size: int = 4,
) -> Dict[str, Any]:
    """Run RF-DETR slice-by-slice, reconstruct 3D semantic + SPIDER instance maps, and resample to raw grid."""
    img_lps = sitk.DICOMOrient(raw_img, "LPS")
    sp_lsp = spacing_lsp(img_lps)
    vol_lsp = BaseData.to_array(img_lps)  # (L, S, P)
    vol_u8 = normalize_mri_to_uint8(vol_lsp, clip_pct=(1.0, 99.0))
    L, S, P = vol_u8.shape

    scores_vol = np.zeros((BaseCfg.N_CLASSES, L, S, P), dtype=np.float32)
    scores_vol[BaseCfg.BG] = float(conf_thresh)

    # Flip vertically to upright 3D Slicer Sagittal view (matching training) and convert to RGB
    pil_slices = [Image.fromarray(np.flipud(vol_u8[z]), mode="L").convert("RGB") for z in range(L)]

    for start in range(0, L, batch_size):
        batch_imgs = pil_slices[start : start + batch_size]
        preds = seg_model.predict(batch_imgs, threshold=float(conf_thresh), include_source_image=False)
        if not isinstance(preds, list):
            preds = [preds]

        for offset, dets in enumerate(preds):
            z = start + offset
            if len(dets) == 0 or dets.mask is None:
                continue
            cls_names = dets.data.get("class_name", [""] * len(dets))
            for idx in range(len(dets)):
                cid = int(dets.class_id[idx])
                cname = str(cls_names[idx]) if idx < len(cls_names) else ""
                sem_c = _resolve_sem_class(cid, cname)
                if sem_c is None:
                    continue
                conf = float(dets.confidence[idx])
                m = dets.mask[idx]
                if m.shape != (S, P):
                    m = cv2.resize(m.astype(np.uint8), (P, S), interpolation=cv2.INTER_NEAREST).astype(bool)
                else:
                    m = m.astype(bool)
                # Un-flip vertically back to LPS (S increasing Inferior->Superior)
                m_lsp = np.flipud(m)
                if m_lsp.any():
                    scores_vol[sem_c, z, m_lsp] = np.maximum(scores_vol[sem_c, z, m_lsp], conf)

    sem_3d = scores_vol.argmax(axis=0).astype(np.uint8)
    sem_lps_img = BaseData.from_array(sem_3d, img_lps)
    pred_lps_img = semantic_to_spider_instances(sem_lps_img, P=PIR_PP)
    pred_inst_lsp = BaseData.to_array(pred_lps_img).astype(np.int16)
    sem_3d_pir = BaseData.semantic(pred_inst_lsp)

    # Resample back to exact uploaded raw .mha grid
    pred_raw_img = sitk.Resample(
        pred_lps_img,
        raw_img,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkInt16,
    )

    return {
        "img_lps": img_lps,
        "sp_lsp": sp_lsp,
        "vol_u8_lsp": vol_u8,
        "sem_3d_lsp": sem_3d_pir,
        "pred_inst_lsp": pred_inst_lsp,
        "pred_raw_img": pred_raw_img,
    }


@torch.no_grad()
def run_nnunet_3d_segmentation(
    nn_bundle: Dict[str, Any],
    raw_img: sitk.Image,
    tile_step_size: float = 0.5,
) -> Dict[str, Any]:
    """Run exact nnU-Net v2 3d_fullres preprocessing + sliding-window inference + PIR 3D post-processing in-memory."""
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from nnunetv2.inference.export_prediction import (
        convert_predicted_logits_to_segmentation_with_correct_shape,
    )
    from nnunetv2.inference.sliding_window_prediction import (
        compute_gaussian,
        compute_steps_for_sliding_window,
    )
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor

    network = nn_bundle["network"]
    plans_manager = nn_bundle["plans_manager"]
    configuration_manager = nn_bundle["configuration_manager"]
    dataset_json = nn_bundle["dataset_json"]
    label_manager = nn_bundle["label_manager"]
    mirroring_axes = nn_bundle.get("mirroring_axes")

    # 1) Exact SimpleITKIO array (1, Z, Y, X) and spacing (sz, sy, sx)
    arr_zyx = sitk.GetArrayFromImage(raw_img).astype(np.float32)
    properties: Dict[str, Any] = {
        "sitk_stuff": {
            "spacing": raw_img.GetSpacing(),
            "origin": raw_img.GetOrigin(),
            "direction": raw_img.GetDirection(),
        },
        "spacing": list(raw_img.GetSpacing()[::-1]),
    }
    preprocessor = DefaultPreprocessor(verbose=False)
    data, _, properties = preprocessor.run_case_npy(
        arr_zyx[None, ...],
        None,
        properties,
        plans_manager,
        configuration_manager,
        dataset_json,
    )

    # 2) Pad to patch_size & run Gaussian-weighted 3D sliding-window inference
    patch_size = tuple(int(x) for x in configuration_manager.patch_size)
    data_t = torch.from_numpy(np.ascontiguousarray(data)).float()
    data_padded, slicer_revert_padding = pad_nd_image(
        data_t,
        patch_size,
        "constant",
        {"value": 0},
        True,
        None,
    )
    steps = compute_steps_for_sliding_window(data_padded.shape[1:], patch_size, tile_step_size)
    gaussian = compute_gaussian(
        tile_size=patch_size,
        sigma_scale=1.0 / 8.0,
        value_scaling_factor=10.0,
        dtype=torch.float32,
        device=DEVICE,
    )

    num_classes = int(label_manager.num_segmentation_heads)
    predicted_logits = torch.zeros((num_classes, *data_padded.shape[1:]), dtype=torch.float32, device="cpu")
    n_predictions = torch.zeros(data_padded.shape[1:], dtype=torch.float32, device="cpu")
    gaussian_cpu = gaussian.cpu()

    for sx in steps[0]:
        for sy in steps[1]:
            for sz in steps[2]:
                sl = (
                    slice(None),
                    slice(sx, sx + patch_size[0]),
                    slice(sy, sy + patch_size[1]),
                    slice(sz, sz + patch_size[2]),
                )
                workon = data_padded[sl].unsqueeze(0).to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                    pred = network(workon)
                    if isinstance(pred, (list, tuple)):
                        pred = pred[0]
                    if mirroring_axes:
                        axes_t = [a + 2 for a in mirroring_axes]
                        n_comb = 1
                        if 0 in mirroring_axes:
                            p_f = network(torch.flip(workon, [2]))
                            pred = pred + torch.flip(p_f[0] if isinstance(p_f, (list, tuple)) else p_f, [2])
                            n_comb += 1
                        if 1 in mirroring_axes:
                            p_f = network(torch.flip(workon, [3]))
                            pred = pred + torch.flip(p_f[0] if isinstance(p_f, (list, tuple)) else p_f, [3])
                            n_comb += 1
                        if 2 in mirroring_axes:
                            p_f = network(torch.flip(workon, [4]))
                            pred = pred + torch.flip(p_f[0] if isinstance(p_f, (list, tuple)) else p_f, [4])
                            n_comb += 1
                        pred = pred / float(n_comb)
                pred_cpu = pred.squeeze(0).float().cpu()
                predicted_logits[sl] += pred_cpu * gaussian_cpu
                n_predictions[sl[1:]] += gaussian_cpu

    predicted_logits /= torch.clamp(n_predictions, min=1e-6)
    predicted_logits = predicted_logits[(slice(None), *slicer_revert_padding[1:])]

    # 3) Resample & un-crop/un-transpose back to exact raw .mha grid
    sem_raw_zyx = convert_predicted_logits_to_segmentation_with_correct_shape(
        predicted_logits,
        plans_manager,
        configuration_manager,
        label_manager,
        properties,
        return_probabilities=False,
    )
    sem_raw_img = sitk.GetImageFromArray(np.asarray(sem_raw_zyx, dtype=np.uint8))
    sem_raw_img.CopyInformation(raw_img)

    # 4) Apply exact friend Section 6 PIR 3D post-processing -> SPIDER IDs (1..99, 100, 201..209)
    pred_raw_img = semantic_to_spider_instances(sem_raw_img, P=PIR_PP)

    # 5) Build LPS views matching RF-DETR output contract for visualization & Baseline Dice
    img_lps = sitk.DICOMOrient(raw_img, "LPS")
    sp_lsp = spacing_lsp(img_lps)
    vol_lsp = BaseData.to_array(img_lps)
    vol_u8 = normalize_mri_to_uint8(vol_lsp, clip_pct=(1.0, 99.0))
    pred_lps_img = sitk.DICOMOrient(pred_raw_img, "LPS")
    pred_inst_lsp = BaseData.to_array(pred_lps_img).astype(np.int16)
    sem_3d_pir = BaseData.semantic(pred_inst_lsp)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "img_lps": img_lps,
        "sp_lsp": sp_lsp,
        "vol_u8_lsp": vol_u8,
        "sem_3d_lsp": sem_3d_pir,
        "pred_inst_lsp": pred_inst_lsp,
        "pred_raw_img": pred_raw_img,
    }


@torch.no_grad()
def run_unet_3d_segmentation(
    unet_model: nn.Module,
    raw_img: sitk.Image,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Run Baseline 2D U-Net sagittal inference (0.625 mm in-plane resampling) + unified PIR 3D post-processing."""
    img_lps = sitk.DICOMOrient(raw_img, "LPS")
    sp_lsp = spacing_lsp(img_lps)
    vol_lsp = BaseData.to_array(img_lps)
    vol_u8 = normalize_mri_to_uint8(vol_lsp, clip_pct=(1.0, 99.0))

    # 1) Exact Baseline preprocessing: resample in-plane (P, S) to 0.625 mm + volume [0.5, 99.5] Z-score norm
    img_r = BaseData.resample_inplane(sitk.Cast(img_lps, sitk.sitkFloat32), sitk.sitkLinear)
    vol_norm = BaseData.normalize(BaseData.to_array(img_r))

    # 2) Run 2D U-Net batched slice inference -> (4, L, S_r, P_r) class probabilities
    probs_r = BaseTrain.predict_volume(unet_model, vol_norm, DEVICE, batch=batch_size)

    # 3) Resample class probabilities linearly back onto original LPS grid & argmax (matches Baseline/predict.py)
    probs_orig = []
    for c in range(probs_r.shape[0]):
        src = BaseData.from_array(probs_r[c].astype(np.float32), img_r)
        probs_orig.append(BaseData.to_array(sitk.Resample(src, img_lps, sitk.Transform(), sitk.sitkLinear, 0.0)))
    sem_3d = np.stack(probs_orig, axis=0).argmax(axis=0).astype(np.uint8)

    # 4) Unified PIR 3D instance post-processing -> SPIDER IDs (1..99, 100, 201..209)
    sem_lps_img = BaseData.from_array(sem_3d, img_lps)
    pred_lps_img = semantic_to_spider_instances(sem_lps_img, P=PIR_PP)
    pred_inst_lsp = BaseData.to_array(pred_lps_img).astype(np.int16)
    sem_3d_pir = BaseData.semantic(pred_inst_lsp)

    # 5) Resample back onto exact raw .mha grid
    pred_raw_img = sitk.Resample(
        pred_lps_img,
        raw_img,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkInt16,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "img_lps": img_lps,
        "sp_lsp": sp_lsp,
        "vol_u8_lsp": vol_u8,
        "sem_3d_lsp": sem_3d_pir,
        "pred_inst_lsp": pred_inst_lsp,
        "pred_raw_img": pred_raw_img,
    }


# ==============================================================================
# Stage 2: Formula B ROI + Morphology + DINOv3 V5 Classification
# ==============================================================================
def orient_spider_pair(img_sitk: sitk.Image, msk_sitk: sitk.Image) -> Tuple[sitk.Image, sitk.Image]:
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


def compute_spine_anchored_norm_v3(
    vol: np.ndarray,
    msk: np.ndarray,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    canal_lbl = int(cfg["cache_exclude_canal_label"])
    lo_pct = float(cfg["cache_clip_low_pct"])
    hi_pct = float(cfg["cache_clip_high_pct"])

    fg_mask = vol > 0
    fg = vol[fg_mask]
    canal_mask = (msk == canal_lbl) & fg_mask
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

    vol_norm = np.clip((vol - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0)
    stats = {
        "norm_source": norm_source,
        "has_canal_100": bool(canal_mask.any()),
        "spine_voxels": int(spine_body_mask.sum()),
        "spine_p_lo": round(p_lo, 3),
        "spine_p_hi": round(p_hi, 3),
    }
    return vol_norm, stats


def compute_disc_morphology(
    vol_gam_mid: np.ndarray,
    msk_mid: np.ndarray,
    disc_mid: np.ndarray,
    spacing_x: float,
    spacing_y: float,
) -> Dict[str, float]:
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


def _warp_tta_pair(
    x: torch.Tensor,
    dm: torch.Tensor,
    cm: torch.Tensor,
    scale: float,
    deg: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if abs(scale - 1.0) < 1e-6 and abs(deg) < 1e-6:
        return x, dm, cm
    B, _, H, W = x.shape
    rad = math.radians(deg)
    inv_s = 1.0 / scale
    c, s = inv_s * math.cos(rad), inv_s * math.sin(rad)
    theta = (
        torch.tensor([[c, -s, 0.0], [s, c, 0.0]], device=x.device, dtype=torch.float32)
        .unsqueeze(0)
        .expand(B, -1, -1)
    )
    grid = F.affine_grid(theta, size=(B, 1, H, W), align_corners=False)
    return (
        F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=False),
        F.grid_sample(dm.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False),
        F.grid_sample(cm.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False),
    )


@torch.no_grad()
def run_dinov5_classification(
    cls_model: DINOv5ClassifierOffline,
    cls_cfg: Dict[str, Any],
    scaler_stats: Dict[str, Any],
    raw_img: sitk.Image,
    pred_raw_msk: sitk.Image,
    use_tta: bool = True,
    ivd_idx_offset: int = 200,
) -> Dict[str, Any]:
    """Extract all predicted discs from the Stage 1 predicted 3D mask and classify Pfirrmann Grades 1..5."""
    img_or, msk_or = orient_spider_pair(raw_img, pred_raw_msk)
    spacing_x, spacing_y, spacing_z = [float(s) for s in img_or.GetSpacing()]
    vol = sitk.GetArrayFromImage(img_or).astype(np.float32)
    msk = sitk.GetArrayFromImage(msk_or).astype(np.int32)

    vol_norm, norm_stats = compute_spine_anchored_norm_v3(vol, msk, cls_cfg)
    vol_gam = np.power(np.clip(vol_norm, 0.0, 1.0), float(cls_cfg["cache_gamma"]))
    Z = vol_gam.shape[0]
    delta = max(1, int(round(float(cls_cfg["physical_slice_offset_mm"]) / max(spacing_z, 0.5))))
    sz_v3 = int(cls_cfg["img_size"])
    tab_cols = list(scaler_stats["tab_cols"])
    tab_mean = np.asarray(scaler_stats["tab_mean"], dtype=np.float32)
    tab_std = np.clip(np.asarray(scaler_stats["tab_std"], dtype=np.float32), 1e-6, None)

    disc_ids = sorted([int(u) for u in np.unique(msk) if u >= 201])
    if not disc_ids:
        return {"disc_results": [], "norm_stats": norm_stats, "roi_previews": {}}

    img_mean_t = torch.tensor(IMG_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    img_std_t = torch.tensor(IMG_STD, dtype=torch.float32).view(1, 3, 1, 1)

    xs_list, dms_list, cms_list, tabs_list, ivds_list = [], [], [], [], []
    meta_list: List[Dict[str, Any]] = []
    roi_previews: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for mask_id in disc_ids:
        ivd_label = int(mask_id - 200)
        disc_mask_3d = msk == mask_id
        z_hits = np.where(disc_mask_3d.any(axis=(1, 2)))[0]
        if z_hits.size == 0:
            continue

        z_mid = int(round(float(np.median(z_hits))))
        z_indices = [int(np.clip(z_mid + off, 0, Z - 1)) for off in (-delta, 0, delta)]
        union_2d = disc_mask_3d[min(z_indices) : max(z_indices) + 1].any(axis=0)
        disc_mid = disc_mask_3d[z_mid] if disc_mask_3d[z_mid].any() else union_2d

        ys, xs = np.where(union_2d)
        if ys.size == 0:
            ys, xs = np.where(disc_mid)
        if ys.size == 0:
            continue

        h_box = int(ys.max() - ys.min() + 1)
        w_box = int(xs.max() - xs.min() + 1)
        cy, cx = (ys.min() + ys.max()) / 2.0, (xs.min() + xs.max()) / 2.0
        side = int(round(max(w_box * 1.35, h_box * 2.50, 32)))

        stack_hwc = np.stack([vol_gam[z] for z in z_indices], axis=-1)
        crop_hwc = crop_square_with_pad_hwc(stack_hwc, cy, cx, side)
        crop_u8 = np.clip(crop_hwc * 255.0, 0, 255).astype(np.uint8)
        pil_rgb = Image.fromarray(crop_u8, mode="RGB").resize((sz_v3, sz_v3), Image.Resampling.BICUBIC)

        ctx_2d = (msk[z_mid] > 0) & (msk[z_mid] != mask_id) & (vol[z_mid] > 0)
        dm_crop = crop_square_with_pad_hwc(union_2d[:, :, None].astype(np.uint8), cy, cx, side)[:, :, 0]
        cm_crop = crop_square_with_pad_hwc(ctx_2d[:, :, None].astype(np.uint8), cy, cx, side)[:, :, 0]
        pack_crop = (dm_crop > 0).astype(np.uint8) | (((cm_crop > 0).astype(np.uint8)) << 1)
        pil_msk = Image.fromarray(pack_crop, mode="L").resize((sz_v3, sz_v3), Image.Resampling.NEAREST)

        rgb_arr = np.asarray(pil_rgb, dtype=np.uint8)
        msk_arr = np.asarray(pil_msk, dtype=np.uint8)
        roi_previews[ivd_label] = (rgb_arr, msk_arr)

        x_t = torch.from_numpy(rgb_arr).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        x_t = (x_t - img_mean_t) / img_std_t
        dm_t = torch.from_numpy(((msk_arr & 1) > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0)
        cm_t = torch.from_numpy(((msk_arr & 2) > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0)

        morph = compute_disc_morphology(vol_gam[z_mid], msk[z_mid], disc_mid, spacing_x, spacing_y)
        tab_raw = np.array([morph[c] for c in tab_cols], dtype=np.float32)
        tab_norm = (tab_raw - tab_mean) / tab_std
        ivd_idx = int(np.clip(mask_id - int(ivd_idx_offset), 0, int(cls_cfg["num_ivd_levels"]) - 1))

        xs_list.append(x_t)
        dms_list.append(dm_t)
        cms_list.append(cm_t)
        tabs_list.append(torch.from_numpy(tab_norm).unsqueeze(0))
        ivds_list.append(torch.tensor([ivd_idx], dtype=torch.long))
        meta_list.append({"ivd_label": ivd_label, "mask_id": mask_id, "z_mid_pir": z_mid, **morph})

    if not xs_list:
        return {"disc_results": [], "norm_stats": norm_stats, "roi_previews": {}}

    x_batch = torch.cat(xs_list, dim=0).to(DEVICE)
    dm_batch = torch.cat(dms_list, dim=0).to(DEVICE)
    cm_batch = torch.cat(cms_list, dim=0).to(DEVICE)
    tab_batch = torch.cat(tabs_list, dim=0).to(DEVICE)
    ivd_batch = torch.cat(ivds_list, dim=0).to(DEVICE)

    specs = TTA_VIEW_SPECS if use_tta else [TTA_VIEW_SPECS[0]]
    view_probs = []
    for scale, deg in specs:
        vx, vdm, vcm = _warp_tta_pair(x_batch, dm_batch, cm_batch, scale, deg)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
            logits = cls_model(vx, vdm, vcm, tab_batch, ivd_batch)
            probs = F.softmax(logits.float(), dim=-1)
        view_probs.append(probs.cpu().numpy())

    final_probs = np.mean(view_probs, axis=0) if use_tta else view_probs[0]

    disc_results: List[Dict[str, Any]] = []
    for i, meta in enumerate(meta_list):
        p = final_probs[i]
        exp_grade = float((p * np.arange(1, 6)).sum())
        pred_argmax = int(p.argmax() + 1)
        pred_round = int(np.clip(round(exp_grade), 1, 5))
        conf_pct = float(p[pred_argmax - 1] * 100.0)
        row = {
            **meta,
            "pred_grade_argmax": pred_argmax,
            "pred_grade_round": pred_round,
            "expected_grade": round(exp_grade, 3),
            "confidence_pct": round(conf_pct, 1),
            **{f"prob_g{g}": round(float(p[g - 1]), 4) for g in range(1, 6)},
        }
        disc_results.append(row)

    return {"disc_results": disc_results, "norm_stats": norm_stats, "roi_previews": roi_previews}


# ==============================================================================
# Ground Truth Lookup & Predict vs. GT Comparison Builder
# ==============================================================================
def build_predict_vs_gt_table(
    disc_results: List[Dict[str, Any]],
    gt_manifest: Optional[pd.DataFrame],
    series_stem: str,
    fold_idx: int,
    use_round_grade: bool = True,
    pipeline_key: str = PIPELINE_NNUNET,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Merge per-disc predictions with Ground Truth Pfirrmann grades from `merged_5fold.csv`."""
    seg_name, _ = PIPELINE_STAGE_NAMES.get(pipeline_key, ("Model", "DINOv3 V5"))
    pred_col = "pred_grade_round" if use_round_grade else "pred_grade_argmax"
    pred_by_ivd = {int(r["ivd_label"]): r for r in disc_results}

    gt_row = None
    gt_grades: Dict[int, int] = {}
    patient_info: Optional[Dict[str, Any]] = None

    if gt_manifest is not None:
        matched = gt_manifest[gt_manifest["new_file_name"] == series_stem]
        if len(matched) > 0:
            gt_row = matched.iloc[0]
            for ivd_idx in range(10):
                col = f"Pfirrman_grade_IVD_label_{ivd_idx}"
                val = gt_row.get(col, np.nan)
                if pd.notna(val):
                    g = int(round(float(val)))
                    if 1 <= g <= 5:
                        gt_grades[ivd_idx] = g
            patient_info = {
                "new_file_name": series_stem,
                "patient_id": int(gt_row["Patient"]),
                "split_in_fold": str(gt_row.get(f"{fold_idx}_fold", "Unknown")),
                "mr_acq_type": str(gt_row.get("MRAcquisitionType", "Unknown")),
                "manufacturer": str(gt_row.get("Manufacturer", "Unknown")),
                "n_gt_discs": len(gt_grades),
            }

    all_ivds = sorted(set(pred_by_ivd.keys()) | set(gt_grades.keys()))
    rows = []
    for ivd in all_ivds:
        pr = pred_by_ivd.get(ivd)
        gt_g = gt_grades.get(ivd)
        pred_g = int(pr[pred_col]) if pr is not None else None

        if pr is not None and gt_g is not None:
            err = abs(pred_g - gt_g)
            if err == 0:
                status = "✅ Exact"
            elif err == 1:
                status = "🟡 Off ±1"
            else:
                status = f"🔴 Off ±{err}"
        elif pr is None and gt_g is not None:
            err = None
            status = f"❌ Missed by {seg_name}"
        elif pr is not None and gt_row is not None:
            err = None
            status = "⚪ Unlabeled / Extra"
        else:
            err = None
            status = "—"

        severity = "—"
        if pred_g is not None:
            if pred_g <= 2:
                severity = "Normal / Mild (G1-2)"
            elif pred_g == 3:
                severity = "Moderate (G3)"
            else:
                severity = "Severe (G4-5)"

        rows.append(
            {
                "IVD_Level": f"IVD {ivd}",
                "ivd_label": ivd,
                "Mask_ID": 200 + ivd,
                "Pred_Grade": pred_g,
                "GT_Grade": gt_g,
                "Abs_Error": err,
                "Match_Status": status,
                "Pred_Round": pr["pred_grade_round"] if pr else None,
                "Pred_Argmax": pr["pred_grade_argmax"] if pr else None,
                "Expected_Grade": pr["expected_grade"] if pr else None,
                "Confidence_%": pr["confidence_pct"] if pr else None,
                "Severity": severity,
                "Thickness_mm": pr["disc_thickness_mm"] if pr else None,
                "Flatness": pr["disc_flatness"] if pr else None,
                "Disc_Vert_Ratio": pr["disc_to_adj_vert_height_ratio"] if pr else None,
                **{f"P(G{g})": (pr[f"prob_g{g}"] if pr else None) for g in range(1, 6)},
            }
        )

    comp_df = pd.DataFrame(rows)

    if patient_info is not None:
        both = comp_df.dropna(subset=["Pred_Grade", "GT_Grade"])
        n_matched = len(both)
        patient_info["n_matched_gt"] = n_matched
        patient_info["coverage_pct"] = round(100.0 * n_matched / max(len(gt_grades), 1), 1)
        if n_matched > 0:
            yt = both["GT_Grade"].to_numpy(dtype=int)
            yp = both["Pred_Grade"].to_numpy(dtype=int)
            patient_info["exact_acc"] = float(np.mean(yt == yp))
            patient_info["within1_acc"] = float(np.mean(np.abs(yt - yp) <= 1))
            patient_info["mae"] = float(np.mean(np.abs(yt - yp)))
            if len(np.unique(yt)) >= 2 and len(np.unique(yp)) >= 2:
                patient_info["qwk"] = float(cohen_kappa_score(yt, yp, weights="quadratic"))
            else:
                patient_info["qwk"] = float("nan")
        else:
            patient_info["exact_acc"] = float("nan")
            patient_info["within1_acc"] = float("nan")
            patient_info["mae"] = float("nan")
            patient_info["qwk"] = float("nan")

    return comp_df, patient_info


def compute_optional_gt_seg_dice(series_stem: str, sem_pred_lsp: np.ndarray) -> Optional[Dict[str, float]]:
    """If local GT mask exists in Spider_Dataset/masks/, compute reference 3D semantic Dice via Baseline."""
    gt_mha = GT_MASK_DIR / f"{series_stem}.mha"
    if not gt_mha.exists():
        return None
    try:
        ref_lps = BaseData.read_lps(gt_mha)
        ref_inst = BaseData.to_array(ref_lps).astype(np.int16)
        if ref_inst.shape != sem_pred_lsp.shape:
            return None
        return BaseMetrics.dice_per_class(BaseData.semantic(ref_inst), sem_pred_lsp)
    except Exception:
        return None


def serialize_sitk_to_mha_bytes(img: sitk.Image) -> bytes:
    """Write a SimpleITK image to a temporary `.mha` file and return its raw bytes for download."""
    with tempfile.NamedTemporaryFile(suffix=".mha", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        sitk.WriteImage(img, str(tmp_path), useCompression=True)
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


# ==============================================================================
# Visualization Helpers
# ==============================================================================
def render_sagittal_comparison_figure(
    vol_u8_lsp: np.ndarray,
    sem_3d_lsp: np.ndarray,
    pred_inst_lsp: np.ndarray,
    slice_idx: int,
    comp_df: pd.DataFrame,
    show_labels: bool = True,
    pipeline_key: str = PIPELINE_NNUNET,
) -> plt.Figure:
    """Render upright 3D-Slicer sagittal MRI side-by-side with active Stage 1 segmentation + Pfirrmann callouts."""
    seg_name, cls_name = PIPELINE_STAGE_NAMES.get(pipeline_key, ("Predicted", "DINOv3 V5"))
    sem_colors = {
        BaseCfg.VERT: np.array([0.18, 0.55, 0.95], dtype=np.float32),   # blue
        BaseCfg.DISC: np.array([0.95, 0.35, 0.20], dtype=np.float32),   # orange-red
        BaseCfg.CANAL: np.array([0.20, 0.85, 0.45], dtype=np.float32),  # green
    }

    sl_img = np.flipud(vol_u8_lsp[slice_idx])
    sl_sem = np.flipud(sem_3d_lsp[slice_idx])
    sl_inst = np.flipud(pred_inst_lsp[slice_idx])

    base_rgb = np.stack([sl_img] * 3, axis=-1).astype(np.float32) / 255.0
    overlay = base_rgb.copy()
    for c_id, col in sem_colors.items():
        m = sl_sem == c_id
        overlay[m] = 0.52 * overlay[m] + 0.48 * col

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.2), dpi=130)
    axes[0].imshow(base_rgb)
    axes[0].set_title(f"Raw MRI — Sagittal Slice {slice_idx}/{vol_u8_lsp.shape[0] - 1}", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title(f"{seg_name} Segmentation + {cls_name} Pfirrmann Grade", fontweight="bold")
    axes[1].axis("off")

    if show_labels and len(comp_df) > 0:
        row_by_mask = {
            int(r["Mask_ID"]): r
            for _, r in comp_df.dropna(subset=["Pred_Grade"]).iterrows()
        }
        for mid, r in row_by_mask.items():
            ys, xs = np.where(sl_inst == mid)
            if ys.size < 10:
                continue
            cy, cx = float(ys.mean()), float(xs.mean())
            pg = int(r["Pred_Grade"])
            gt_g = r["GT_Grade"]
            txt = f"IVD {int(r['ivd_label'])}: P=G{pg}"
            if pd.notna(gt_g):
                txt += f" | GT=G{int(gt_g)}"
            box_color = GRADE_COLORS.get(pg, "#334155")
            axes[1].text(
                cx + 12,
                cy,
                txt,
                color="white",
                fontsize=8.5,
                fontweight="bold",
                va="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=box_color, edgecolor="white", alpha=0.88),
            )

    handles = [
        mpatches.Patch(color=sem_colors[BaseCfg.VERT], label="Vertebra"),
        mpatches.Patch(color=sem_colors[BaseCfg.DISC], label="Intervertebral Disc"),
        mpatches.Patch(color=sem_colors[BaseCfg.CANAL], label="Spinal Canal"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, fontsize=9.5)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    return fig


def render_predict_vs_gt_chart(
    comp_df: pd.DataFrame,
    pipeline_label: str = "",
) -> plt.Figure:
    """Plot per-disc Predicted Grade vs. Ground Truth Pfirrmann Grade across all IVD levels."""
    df_p = comp_df.sort_values("ivd_label").reset_index(drop=True)
    x = np.arange(len(df_p))
    has_gt = df_p["GT_Grade"].notna().any()

    fig, ax = plt.subplots(figsize=(max(6.5, len(df_p) * 0.95), 3.8), dpi=130)
    w = 0.34 if has_gt else 0.5

    pred_vals = df_p["Pred_Grade"].fillna(0).to_numpy(dtype=float)
    exp_vals = df_p["Expected_Grade"].to_numpy(dtype=float)

    if has_gt:
        gt_vals = df_p["GT_Grade"].fillna(0).to_numpy(dtype=float)
        bars_gt = ax.bar(x - w / 2, gt_vals, width=w, label="Ground Truth (merged_5fold.csv)", color="#475569", alpha=0.88)
        bars_pr = ax.bar(x + w / 2, pred_vals, width=w, label="Predicted Grade", color="#2563eb", alpha=0.92)
        for b, raw_v in zip(bars_gt, df_p["GT_Grade"]):
            if pd.notna(raw_v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, f"G{int(raw_v)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#334155")
        for b, raw_v in zip(bars_pr, df_p["Pred_Grade"]):
            if pd.notna(raw_v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, f"G{int(raw_v)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1d4ed8")
            else:
                ax.text(b.get_x() + b.get_width() / 2, 0.15, "Miss", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#dc2626")
    else:
        bars_pr = ax.bar(x, pred_vals, width=w, label="Predicted Grade", color="#2563eb", alpha=0.92)
        for b, raw_v in zip(bars_pr, df_p["Pred_Grade"]):
            if pd.notna(raw_v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, f"G{int(raw_v)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1d4ed8")

    # Overlay expected continuous grade markers
    valid_exp = ~np.isnan(exp_vals)
    if valid_exp.any():
        x_exp = (x + w / 2) if has_gt else x
        ax.scatter(x_exp[valid_exp], exp_vals[valid_exp], color="#f59e0b", edgecolor="black", s=45, zorder=5, label="Expected Grade (continuous)")

    ax.set_xticks(x)
    ax.set_xticklabels(df_p["IVD_Level"].tolist())
    ax.set_ylim(0, 5.7)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_yticklabels(["G1", "G2", "G3", "G4", "G5"])
    ax.set_ylabel("Pfirrmann Grade")
    p_suffix = f" ({pipeline_label})" if pipeline_label else ""
    ax.set_title(
        f"Per-Disc Pfirrmann Grade{p_suffix}: Prediction vs. Ground Truth"
        if has_gt
        else f"Per-Disc Predicted Pfirrmann Grade{p_suffix}",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    return fig


def render_disc_inspector_figure(
    rgb_arr: np.ndarray,
    msk_arr: np.ndarray,
    disc_row: pd.Series,
    pipeline_key: str = PIPELINE_NNUNET,
) -> plt.Figure:
    """Render a single disc's 384x384 Formula B ROI, active Stage 1 dual mask overlay, and 5-grade probability chart."""
    seg_name, _ = PIPELINE_STAGE_NAMES.get(pipeline_key, ("Predicted", "DINOv3 V5"))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=130)

    axes[0].imshow(rgb_arr)
    axes[0].set_title(f"{disc_row['IVD_Level']} — 384x384 Formula B ROI", fontweight="bold")
    axes[0].axis("off")

    ov = rgb_arr.astype(np.float32) / 255.0
    disc_m = (msk_arr & 1) > 0
    ctx_m = (msk_arr & 2) > 0
    ov[ctx_m] = 0.65 * ov[ctx_m] + 0.35 * np.array([0.18, 0.55, 0.95], dtype=np.float32)
    ov[disc_m] = 0.50 * ov[disc_m] + 0.50 * np.array([0.95, 0.30, 0.20], dtype=np.float32)
    axes[1].imshow(ov)
    axes[1].set_title(f"{seg_name} Dual Bitmask (Red=Disc, Blue=Context)", fontweight="bold")
    axes[1].axis("off")

    probs = [float(disc_row[f"P(G{g})"]) for g in range(1, 6)]
    grades = [f"G{g}" for g in range(1, 6)]
    bar_colors = [GRADE_COLORS[g] for g in range(1, 6)]
    y_pos = np.arange(5)
    bars = axes[2].barh(y_pos, probs, color=bar_colors, alpha=0.88)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(grades, fontweight="bold")
    axes[2].set_xlim(0, 1.12)
    axes[2].set_xlabel("Probability")
    gt_str = f" | GT=G{int(disc_row['GT_Grade'])}" if pd.notna(disc_row["GT_Grade"]) else ""
    axes[2].set_title(
        f"Grade Probabilities (Pred=G{int(disc_row['Pred_Grade'])}{gt_str})",
        fontweight="bold",
    )
    axes[2].grid(axis="x", alpha=0.3)
    for bar, pv in zip(bars, probs):
        axes[2].text(pv + 0.02, bar.get_y() + bar.get_height() / 2, f"{100 * pv:.1f}%", va="center", fontsize=8.5)

    plt.tight_layout()
    return fig


# ==============================================================================
# Streamlit Main Application
# ==============================================================================
def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🦴",
        layout="wide",
    )

    st.title(f"🦴 {APP_TITLE}")

    available_by_pipeline = {
        PIPELINE_NNUNET: get_available_folds(PIPELINE_NNUNET),
        PIPELINE_RFDETR: get_available_folds(PIPELINE_RFDETR),
        PIPELINE_UNET: get_available_folds(PIPELINE_UNET),
    }
    available_pipelines = [k for k, folds in available_by_pipeline.items() if folds]
    if not available_pipelines:
        st.error(
            "No complete fold checkpoint pairs found for any pipeline.\n\n"
            f"- Expected nnU-Net v2: `{NNUNET_RUNS_ROOT}/{{k}}_fold/checkpoint_best.pth` + `{CLS_EXPC_ROOT}/fold_{{k}}/best_expc_dinov5.pt`\n"
            f"- Expected RF-DETR: `{RFDETR_RUNS_ROOT}/{{k}}_fold/checkpoint_best_total.pth` + `{CLS_ROOT}/fold_{{k}}/best_ft_dinov5_rfdetr.pt`\n"
            f"- Expected 2D U-Net: `{UNET_RUNS_ROOT}/{{k}}_fold/best.pt` + `{CLS_UNET_ROOT}/runs/fold_{{k}}/best_ft_dinov5.pt`"
        )
        st.stop()

    gt_manifest = load_ground_truth_manifest()

    # ---------------- Sidebar Configuration ----------------
    with st.sidebar:
        st.header("⚙️ Model Configuration")
        selected_pipeline = st.selectbox(
            "Select End-to-End Pipeline",
            options=available_pipelines,
            index=0,
            format_func=lambda k: PIPELINE_LABELS[k],
        )
        available_folds = available_by_pipeline[selected_pipeline]
        selected_fold = st.selectbox(
            "Select Model Fold",
            options=available_folds,
            index=0,
            format_func=lambda k: f"Fold {k} ({k}_fold / fold_{k})",
        )
        if selected_pipeline == PIPELINE_RFDETR:
            conf_thresh = st.slider(
                "RF-DETR Confidence Threshold",
                min_value=0.10,
                max_value=0.80,
                value=0.30,
                step=0.05,
            )
        elif selected_pipeline == PIPELINE_UNET:
            conf_thresh = 0.30
            st.caption("2D U-Net (Baseline) runs sagittal softmax argmax (0.625 mm in-plane) + PIR post-processing.")
        else:
            conf_thresh = 0.30
            st.caption("nnU-Net v2 runs 3D full-resolution sliding-window softmax argmax + PIR post-processing.")

        use_tta = st.checkbox("Use 5-View Co-Aligned TTA (DINOv3 V5)", value=True)
        grade_rule = st.radio(
            "Primary Grade Decision Rule",
            options=["Rounded Expected Grade", "Argmax Grade"],
            index=0,
            help="Both Argmax and Rounded Expected Grade are shown in the results table.",
        )
        use_round_grade = grade_rule == "Rounded Expected Grade"

        st.divider()
        st.subheader("🖥️ Runtime & Checkpoints")
        gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        st.markdown(f"**Device:** `{DEVICE}` ({gpu_label})")
        if selected_pipeline == PIPELINE_NNUNET:
            st.markdown(f"**nnU-Net v2:** `nnU_net/runs/{selected_fold}_fold/checkpoint_best.pth`")
            st.markdown(f"**DINOv3 V5 (ExpC):** `07_DINOv3_ViT_Small_V5_nnU_net/fold_{selected_fold}/best_expc_dinov5.pt`")
        elif selected_pipeline == PIPELINE_UNET:
            st.markdown(f"**2D U-Net:** `Baseline/runs/{selected_fold}_fold/best.pt`")
            st.markdown(f"**DINOv3 V5 (U-Net):** `07_DINOv3_ViT_Small_V5_U_net/runs/fold_{selected_fold}/best_ft_dinov5.pt`")
        else:
            st.markdown(f"**RF-DETR:** `RF_DETR/runs/{selected_fold}_fold/checkpoint_best_total.pth`")
            st.markdown(f"**DINOv3 V5 (RF-DETR):** `07_DINOv3_ViT_Small_V5_RFDETR/fold_{selected_fold}/best_ft_dinov5_rfdetr.pt`")
        if gt_manifest is not None:
            st.success(f"GT manifest loaded ({len(gt_manifest)} scans from `merged_5fold.csv`)")
        else:
            st.warning("`merged_5fold.csv` not found — GT comparison disabled.")

    if selected_pipeline == PIPELINE_NNUNET:
        st.caption(
            "End-to-End Lumbar Spine MRI Pipeline — **Stage 1:** `nnU-Net v2 (3d_fullres ResEnc)` + `PIR` 3D Instance Post-Processing "
            "→ **Stage 2:** `DINOv3-ViT-Small V5 (ExpC)` (`EP + FiLM + Cosine Classifier`) Pfirrmann Grading (1–5)"
        )
    elif selected_pipeline == PIPELINE_UNET:
        st.caption(
            "End-to-End Lumbar Spine MRI Pipeline — **Stage 1:** `2D U-Net (Baseline B0)` + `PIR` 3D Instance Post-Processing "
            "→ **Stage 2:** `DINOv3-ViT-Small V5 (U-Net)` (`EP + FiLM + Cosine Classifier`) Pfirrmann Grading (1–5)"
        )
    else:
        st.caption(
            "End-to-End Lumbar Spine MRI Pipeline — **Stage 1:** `RFDETRSeg2XLarge` + `PIR` 3D Instance Post-Processing "
            "→ **Stage 2:** `DINOv3-ViT-Small V5 (RF-DETR)` (`EP + FiLM + Cosine Classifier`) Pfirrmann Grading (1–5)"
        )

    # ---------------- Load Selected Fold Models ----------------
    pipeline_label = PIPELINE_LABELS[selected_pipeline]
    with st.spinner(f"Loading Fold {selected_fold} {pipeline_label} onto {DEVICE}..."):
        bundle = load_fold_models(selected_pipeline, selected_fold)

    val_qwk = bundle["cls_val_metrics"].get("QWK")
    if val_qwk is not None:
        st.sidebar.info(f"Fold {selected_fold} Classifier Val QWK: **{val_qwk:.4f}** (Ep {bundle['cls_epoch']})")

    # ---------------- Select Raw .mha MRI Case (Bullet Selector) ----------------
    all_cases = get_available_cases(gt_manifest, selected_fold)
    if not all_cases:
        st.error(f"No `*_t2.mha` MRI files found in `{RAW_IMG_DIR}`.")
        st.stop()

    st.subheader("🩻 Select Sagittal Lumbar Spine MRI Case (`.mha`)")
    flt_col1, flt_col2 = st.columns([2, 1])
    with flt_col1:
        case_query = st.text_input(
            "Filter cases by Patient ID or filename",
            value="",
            placeholder="e.g. 234, 101, 53_t2",
            label_visibility="collapsed",
        ).strip().lower()
    with flt_col2:
        n_test = sum(1 for c in all_cases if c["split"] == "test")
        n_val = sum(1 for c in all_cases if c["split"] == "validation")
        n_trn = sum(1 for c in all_cases if c["split"] == "training")
        split_filter = st.selectbox(
            "Split Filter",
            options=["all", "test", "validation", "training"],
            index=0,
            format_func=lambda s: {
                "all": f"All T2 Cases ({len(all_cases)})",
                "test": f"Test Split ({n_test})",
                "validation": f"Fold {selected_fold} Validation ({n_val})",
                "training": f"Fold {selected_fold} Training ({n_trn})",
            }[s],
            label_visibility="collapsed",
        )

    filtered_cases = [
        c
        for c in all_cases
        if (split_filter == "all" or c["split"] == split_filter)
        and (not case_query or case_query in c["filename"].lower())
    ]
    filtered_filenames = [c["filename"] for c in filtered_cases]

    if not filtered_filenames:
        st.warning("No cases match the current filter. Clear the search box or switch the split filter.")
        st.stop()

    with st.container(height=230, border=True):
        selected_filename = st.radio(
            "Select MRI case",
            options=filtered_filenames,
            index=None,
            horizontal=True,
            label_visibility="collapsed",
            key="selected_mri_case_radio",
        )

    if selected_filename is None:
        st.info(
            f"Showing **{len(filtered_filenames)}** cases from `Spider_Dataset/images/`. "
            "Select a case bullet above (e.g. `234_t2.mha`) to run End-to-End Segmentation and Pfirrmann Grade Classification."
        )
        st.stop()

    mha_path = RAW_IMG_DIR / selected_filename
    if not mha_path.exists():
        st.error(f"Selected MRI file not found: `{mha_path}`")
        st.stop()

    series_stem = mha_path.stem
    cache_key = (
        selected_filename,
        mha_path.stat().st_mtime_ns,
        selected_pipeline,
        selected_fold,
        float(conf_thresh) if selected_pipeline == PIPELINE_RFDETR else None,
        bool(use_tta),
    )

    # ---------------- Execute Cached End-to-End Inference ----------------
    if st.session_state.get("last_inference_key") != cache_key:
        t0 = time.time()
        with st.status(
            f"Running End-to-End Inference on `{selected_filename}` ({pipeline_label} — Fold {selected_fold})...",
            expanded=True,
        ) as status:
            st.write(f"1️⃣ Reading raw `.mha` MRI volume (`{selected_filename}`)...")
            raw_img = sitk.ReadImage(str(mha_path))
            raw_meta = {
                "path": str(mha_path),
                "size": raw_img.GetSize(),
                "spacing": tuple(round(float(s), 4) for s in raw_img.GetSpacing()),
                "orientation": sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(raw_img.GetDirection()),
            }

            t_seg = time.time()
            if selected_pipeline == PIPELINE_NNUNET:
                st.write("2️⃣ Running Stage 1: nnU-Net v2 (3d_fullres ResEnc) + PIR 3D Post-Processing...")
                seg_out = run_nnunet_3d_segmentation(
                    nn_bundle=bundle["seg_model"],
                    raw_img=raw_img,
                    tile_step_size=0.5,
                )
            elif selected_pipeline == PIPELINE_UNET:
                st.write("2️⃣ Running Stage 1: 2D U-Net (Baseline) + PIR 3D Post-Processing...")
                seg_out = run_unet_3d_segmentation(
                    unet_model=bundle["seg_model"],
                    raw_img=raw_img,
                    batch_size=8,
                )
            else:
                st.write(f"2️⃣ Running Stage 1: RF-DETR 3D Segmentation + PIR ({raw_img.GetSize()[0]} / LPS slices)...")
                seg_out = run_rfdetr_3d_segmentation(
                    seg_model=bundle["seg_model"],
                    raw_img=raw_img,
                    conf_thresh=conf_thresh,
                    batch_size=4,
                )
            seg_sec = time.time() - t_seg

            t_cls = time.time()
            cls_tag = {
                PIPELINE_NNUNET: "DINOv3-ViT-Small V5 (ExpC)",
                PIPELINE_UNET: "DINOv3-ViT-Small V5 (U-Net)",
                PIPELINE_RFDETR: "DINOv3-ViT-Small V5 (RF-DETR)",
            }[selected_pipeline]
            st.write(f"3️⃣ Running Stage 2: Formula B ROI Extraction + {cls_tag} Pfirrmann Grading...")
            cls_out = run_dinov5_classification(
                cls_model=bundle["cls_model"],
                cls_cfg=bundle["cls_cfg"],
                scaler_stats=bundle["scaler_stats"],
                raw_img=raw_img,
                pred_raw_msk=seg_out["pred_raw_img"],
                use_tta=use_tta,
                ivd_idx_offset=int(bundle["ivd_idx_offset"]),
            )
            cls_sec = time.time() - t_cls

            st.write("4️⃣ Preparing downloadable 3D `.mha` mask & reference metrics...")
            pred_mha_bytes = serialize_sitk_to_mha_bytes(seg_out["pred_raw_img"])
            gt_seg_dice = compute_optional_gt_seg_dice(series_stem, seg_out["sem_3d_lsp"])

            total_sec = time.time() - t0
            status.update(
                label=f"✅ Completed End-to-End Inference in {total_sec:.1f}s (Seg: {seg_sec:.1f}s | Cls: {cls_sec:.1f}s)",
                state="complete",
                expanded=False,
            )

        st.session_state["last_inference_key"] = cache_key
        st.session_state["last_inference_result"] = {
            "series_stem": series_stem,
            "filename": selected_filename,
            "raw_meta": raw_meta,
            "seg_out": {
                "vol_u8_lsp": seg_out["vol_u8_lsp"],
                "sem_3d_lsp": seg_out["sem_3d_lsp"],
                "pred_inst_lsp": seg_out["pred_inst_lsp"],
                "sp_lsp": seg_out["sp_lsp"],
            },
            "cls_out": cls_out,
            "pred_mha_bytes": pred_mha_bytes,
            "gt_seg_dice": gt_seg_dice,
            "timing": {"seg_sec": seg_sec, "cls_sec": cls_sec, "total_sec": total_sec},
        }

    res = st.session_state["last_inference_result"]
    seg_out = res["seg_out"]
    cls_out = res["cls_out"]
    pred_inst = seg_out["pred_inst_lsp"]

    comp_df, patient_info = build_predict_vs_gt_table(
        disc_results=cls_out["disc_results"],
        gt_manifest=gt_manifest,
        series_stem=res["series_stem"],
        fold_idx=selected_fold,
        use_round_grade=use_round_grade,
        pipeline_key=selected_pipeline,
    )

    n_vert = len([u for u in np.unique(pred_inst) if 1 <= u < 100])
    n_disc = len([u for u in np.unique(pred_inst) if u >= 201])
    has_canal = bool((pred_inst == 100).any())
    n_severe = int((comp_df["Pred_Grade"].dropna() >= 4).sum()) if len(comp_df) else 0

    # ---------------- Top KPI Summary ----------------
    st.subheader(f"📋 Results for `{res['filename']}` — {pipeline_label} (Fold {selected_fold})")

    kpi_cols = st.columns(5)
    kpi_cols[0].metric("Vertebrae Detected", f"{n_vert}")
    kpi_cols[1].metric("Discs Detected", f"{n_disc}")
    kpi_cols[2].metric("Severe Discs (G4–5)", f"{n_severe}")
    kpi_cols[3].metric("Spinal Canal", "Detected" if has_canal else "Absent")
    kpi_cols[4].metric("Total Runtime", f"{res['timing']['total_sec']:.1f}s")

    # ---------------- Predict vs. Ground Truth Banner ----------------
    if patient_info is not None:
        split_badge = patient_info["split_in_fold"].upper()
        st.markdown(
            f"**Ground Truth Matched in `merged_5fold.csv`:** Patient `{patient_info['patient_id']}` | "
            f"Fold {selected_fold} Split: **`{split_badge}`** | "
            f"MR Type: `{patient_info['mr_acq_type']}` | Scanner: `{patient_info['manufacturer']}`"
        )
        gt_cols = st.columns(5)
        gt_cols[0].metric(
            "Disc Detection Coverage",
            f"{patient_info['n_matched_gt']}/{patient_info['n_gt_discs']}",
            f"{patient_info['coverage_pct']:.1f}%",
        )
        gt_cols[1].metric(
            "Exact Accuracy",
            f"{100 * patient_info['exact_acc']:.1f}%" if not math.isnan(patient_info["exact_acc"]) else "N/A",
        )
        gt_cols[2].metric(
            "Within ±1 Grade Acc",
            f"{100 * patient_info['within1_acc']:.1f}%" if not math.isnan(patient_info["within1_acc"]) else "N/A",
        )
        gt_cols[3].metric(
            "MAE (Grade)",
            f"{patient_info['mae']:.3f}" if not math.isnan(patient_info["mae"]) else "N/A",
        )
        gt_cols[4].metric(
            "Scan QWK",
            f"{patient_info['qwk']:.3f}" if not math.isnan(patient_info["qwk"]) else "N/A",
        )

        if res["gt_seg_dice"] is not None:
            d = res["gt_seg_dice"]
            st.caption(
                f"Reference 3D Segmentation Dice (vs. local GT `.mha` mask): "
                f"**Vertebra:** `{d['vertebra']:.4f}` | **Disc:** `{d['disc']:.4f}` | **Canal:** `{d['canal']:.4f}`"
            )
    else:
        st.info(
            f"`{res['series_stem']}` was not found in `merged_5fold.csv` — displaying pure End-to-End predictions (no Ground Truth available)."
        )

    # ---------------- Main Visualization Tabs ----------------
    tab_overview, tab_inspector, tab_export = st.tabs(
        [
            "🖼️ Spine View & Predict vs. Ground Truth",
            "🔍 Per-Disc ROI & Probability Inspector",
            "💾 Downloads & Scan Metadata",
        ]
    )

    with tab_overview:
        disc_areas = (seg_out["sem_3d_lsp"] == BaseCfg.DISC).sum(axis=(1, 2))
        default_z = int(np.argmax(disc_areas)) if disc_areas.max() > 0 else seg_out["vol_u8_lsp"].shape[0] // 2

        ctrl_col1, ctrl_col2 = st.columns([3, 1])
        with ctrl_col1:
            slice_idx = st.slider(
                "Sagittal Slice Index",
                min_value=0,
                max_value=int(seg_out["vol_u8_lsp"].shape[0] - 1),
                value=default_z,
                key=f"slice_slider_{series_stem}_{selected_pipeline}_{selected_fold}",
            )
        with ctrl_col2:
            show_labels = st.checkbox("Show Grade Callouts on Spine", value=True)

        fig_sag = render_sagittal_comparison_figure(
            vol_u8_lsp=seg_out["vol_u8_lsp"],
            sem_3d_lsp=seg_out["sem_3d_lsp"],
            pred_inst_lsp=pred_inst,
            slice_idx=slice_idx,
            comp_df=comp_df,
            show_labels=show_labels,
            pipeline_key=selected_pipeline,
        )
        st.pyplot(fig_sag, use_container_width=True)
        plt.close(fig_sag)

        if len(comp_df) > 0:
            st.divider()
            st.subheader("📊 Predict vs. Ground Truth Pfirrmann Grade per Disc")
            fig_bar = render_predict_vs_gt_chart(comp_df, pipeline_label=pipeline_label)
            st.pyplot(fig_bar, use_container_width=True)
            plt.close(fig_bar)

            display_cols = [
                "IVD_Level",
                "Mask_ID",
                "Pred_Grade",
                "GT_Grade",
                "Abs_Error",
                "Match_Status",
                "Pred_Round",
                "Pred_Argmax",
                "Expected_Grade",
                "Confidence_%",
                "Severity",
                "Thickness_mm",
                "Flatness",
                "Disc_Vert_Ratio",
                "P(G1)",
                "P(G2)",
                "P(G3)",
                "P(G4)",
                "P(G5)",
            ]
            st.dataframe(
                comp_df[display_cols],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.warning("No intervertebral discs were detected in the predicted 3D segmentation mask.")

    with tab_inspector:
        detected_df = comp_df.dropna(subset=["Pred_Grade"]).reset_index(drop=True)
        if len(detected_df) == 0:
            st.warning("No detected discs available to inspect.")
        else:
            ivd_options = detected_df["ivd_label"].astype(int).tolist()
            selected_ivd = st.selectbox(
                "Select Detected Disc to Inspect",
                options=ivd_options,
                format_func=lambda v: f"IVD {v} (Mask {200 + v})",
            )
            row_sel = detected_df[detected_df["ivd_label"] == selected_ivd].iloc[0]
            rgb_arr, msk_arr = cls_out["roi_previews"][selected_ivd]

            fig_disc = render_disc_inspector_figure(rgb_arr, msk_arr, row_sel, pipeline_key=selected_pipeline)
            st.pyplot(fig_disc, use_container_width=True)
            plt.close(fig_disc)

            pg = int(row_sel["Pred_Grade"])
            st.markdown(f"**Clinical Interpretation (Predicted):** {GRADE_DESCRIPTIONS[pg]}")
            if pd.notna(row_sel["GT_Grade"]):
                gtg = int(row_sel["GT_Grade"])
                st.markdown(f"**Ground Truth (`merged_5fold.csv`):** {GRADE_DESCRIPTIONS[gtg]} ({row_sel['Match_Status']})")

            m_cols = st.columns(4)
            m_cols[0].metric("Disc Thickness", f"{row_sel['Thickness_mm']:.2f} mm")
            m_cols[1].metric("Flatness Ratio", f"{row_sel['Flatness']:.3f}")
            m_cols[2].metric("Disc / Adj. Vert Height", f"{row_sel['Disc_Vert_Ratio']:.3f}")
            m_cols[3].metric("Expected Grade", f"{row_sel['Expected_Grade']:.3f}")

    with tab_export:
        st.subheader("💾 Export End-to-End Outputs")
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="⬇️ Download Predicted 3D Mask (.mha)",
                data=res["pred_mha_bytes"],
                file_name=f"{res['series_stem']}_fold{selected_fold}_{selected_pipeline}_pred_mask.mha",
                mime="application/octet-stream",
                use_container_width=True,
            )
        with dl_col2:
            csv_bytes = comp_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Pfirrmann Grading Report (.csv)",
                data=csv_bytes,
                file_name=f"{res['series_stem']}_fold{selected_fold}_{selected_pipeline}_pfirrmann_report.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.divider()
        st.subheader("🔬 Technical Metadata")
        meta_col1, meta_col2 = st.columns(2)
        with meta_col1:
            st.markdown("**Selected Raw MRI Geometry**")
            st.json(res["raw_meta"])
        with meta_col2:
            st.markdown("**Formula B Normalization & Timing**")
            meta_json = {
                **cls_out["norm_stats"],
                "pipeline": pipeline_label,
                "fold": selected_fold,
                "seg_time_sec": round(res["timing"]["seg_sec"], 2),
                "cls_time_sec": round(res["timing"]["cls_sec"], 2),
                "total_time_sec": round(res["timing"]["total_sec"], 2),
                "use_5view_tta": use_tta,
            }
            if selected_pipeline == PIPELINE_RFDETR:
                meta_json["rfdetr_conf_thresh"] = conf_thresh
            st.json(meta_json)


if __name__ == "__main__":
    main()
