# End-to-End Lumbar Spine MRI Segmentation & Pfirrmann Grading

**CI7104 Computer Vision — Group Project (NIDA)**

An end-to-end automated deep learning pipeline for **3D lumbar spine MRI instance segmentation** and **intervertebral disc (IVD) Pfirrmann degeneration grading (Grades 1–5)** on the **SPIDER** lumbar spine dataset (`210` sagittal T2-weighted MRI scans, strict 5-fold patient-level cross-validation with zero patient leakage: `191` development patients + `19` held-out test patients).

We systematically benchmark **three distinct Stage-1 segmentation front-ends** under a unified deterministic **PIR 3D post-processing** contract, coupled with a shared **Stage-2 DINOv3-ViT-Small V5** ordinal grader and deployed via an interactive single-file **Streamlit** application (`source_code/app.py`).

---

## Table of Contents
1. [System Architecture](#system-architecture)
2. [Repository Structure](#repository-structure)
3. [Unified 3-Front-End Benchmark Results (95% Bootstrap CI)](#unified-3-front-end-benchmark-results-95-bootstrap-ci)
4. [Environment Setup](#environment-setup)
5. [Training & Reproducing Pretrained Weights](#training--reproducing-pretrained-weights)
6. [Running the Interactive Streamlit App](#running-the-interactive-streamlit-app)
7. [Dataset & Citation](#dataset--citation)
8. [Team Members](#team-members)

---

## System Architecture

### Stage 1 — 3D Spine Segmentation Front-Ends + Unified PIR Post-Processing
All three segmentation front-ends predict 4-class semantic maps (`0 = background`, `1 = vertebra`, `2 = intervertebral disc`, `3 = spinal canal`), which are converted into bottom-up SPIDER instance IDs (`1..99` vertebrae, `100` spinal canal, `201..209` discs) via deterministic **PIR 3D post-processing** (`semantic_to_spider_instances`: canal priority, 6-connectivity volume filtering, anatomical vertebral midline corridor, 3D EDT + watershed splitting of merged components, IVD-guided vertebra splitting, and same-level fragment merging):

| Front-End | Architecture | Input Strategy | Key Traits |
| :--- | :--- | :--- | :--- |
| **3D nnU-Net v2 (Default)** | `ResidualEncoderUNet` (`3d_fullres`, 7 stages) | 3D sliding-window patches (`16 × 320 × 256`), `NoMirroring` | Highest disc coverage (`138/139` on test) & lowest end-to-end MAE |
| **2D U-Net (Baseline B0)** | Plain 2D Conv-IN-LeakyReLU U-Net (`base=32`, 6 levels) | Sagittal 2D slices resampled in-plane to `0.625 mm` | Fast (~3s/scan), strong baseline with minimal zero-shot domain drop |
| **RF-DETR Seg** | `RFDETRSeg2XLarge` (transformer instance segmentation) | Upright 3D-Slicer sagittal 2D slices (`[1, 99]` clip) | End-to-end instance detector; benefits strongly from PIR fragment merging |

### Stage 2 — DINOv3-ViT-Small V5 Pfirrmann Grader

![Grader Architecture](img/Grader_Architecture.png)

- **Inputs (per disc, Option 2 strict `mask_id = 200 + ivd_idx`)**:
  - **2.5D T2 Crop (`384 × 384 × 3`, Formula B)**: Three sagittal slices (`z_mid − 3.3 mm`, `z_mid`, `z_mid + 3.3 mm`) normalized via spine-anchored `[2, 98]` percentile clipping (`γ = 0.88`).
  - **Co-Aligned Dual Bitmasks**: Target disc mask + surrounding spine context mask.
  - **7 Morphological & Intensity Tabular Features + IVD Level Embedding (`16-d`)**: Disc thickness (mm), length (mm), flatness ratio, area fill ratio, disc-to-adjacent-vertebra height ratio, normalized median intensity (`p50`), and IQR.
- **Backbone & Dual-Mask Efficient Probing (`384-d`)**:
  - **DINOv3 ViT-S/16** with the last 2 transformer blocks unfrozen (`Blocks 10–11 + Norm`) and multi-layer taps `(-7, -4, -1)`.
  - Fuses **CLS Projection (`96-d`)** + **Disc Masked Cross-Attention (`4` queries → `192-d`)** + **Context Masked Cross-Attention (`2` queries → `96-d`)**.
- **FiLM Conditioning & Scaled Cosine Head**:
  - Morphology & IVD-level features modulate visual tokens via FiLM (`vis · (1 + 0.5 tanh γ) + β`), followed by a `128-d` bottleneck, **L2-normalized 5-class cosine prototypes**, **5-view co-aligned Test-Time Augmentation (TTA)**, and **Rounded Expected Grade** (`E[y] = Σ k · P(y = k)`).
  - Optionally refined across all discs of a patient via a **Bidirectional GRU** sequence stage (in offline evaluation scripts).

---

## Repository Structure

> **Note:** Pretrained model weights (`.pt` / `.pth`) and raw SPIDER `.mha` volumes are **not** included in this repository (not publicly hosted). Only source code (`.py`, `.ipynb`) and architecture assets are committed; see [Training & Reproducing Pretrained Weights](#training--reproducing-pretrained-weights) to train and generate weights locally.

```text
├── README.md
├── img/
│   └── Grader_Architecture.png
└── source_code/
    ├── app.py                                                       # Single-file Streamlit app (all 3 pipelines, Folds 1–5)
    ├── Segment_Model/
    │   ├── Baseline/                                                # 2D U-Net (B0) + official 3D evaluation metrics & CCA
    │   │   ├── __init__.py
    │   │   ├── config.py
    │   │   ├── data.py
    │   │   ├── instances.py
    │   │   ├── metrics.py
    │   │   ├── model.py
    │   │   ├── predict.py
    │   │   ├── selftest.py
    │   │   └── train.py
    │   ├── nnU_net/
    │   │   └── train_spider_seg_nnunetv2_colab.ipynb                # 5-fold 3D nnU-Net v2 ResEnc + PIR post-processing
    │   └── RF_DETR/
    │       └── train_rfdetr_seg_5fold.ipynb                         # 5-fold RFDETRSeg2XLarge + PIR 3D mask export
    └── Classification_Model/
        ├── train_dinov3_vits16_pfirrmann_5fold_v5.ipynb             # GT-trained DINOv3-ViT-Small V5 (Arm 1 / Arm 2 base)
        ├── train_dinov3_vits16_pfirrmann_5fold_v5_rfdetr.ipynb      # RF-DETR-adapted DINOv3 V5 (Arm 3 RF-DETR)
        ├── eval_gt_model_on_rfdetr_test_5fold.ipynb                 # Unified 3-Way All-Front-Ends Evaluation (95% CI)
        ├── 07_DINOv3_ViT_Small_V5_nnU_net/
        │   └── train_dinov3_v5_expc_seg_adapted_local4060.ipynb     # Exp C nnU-Net-adapted DINOv3 V5 (Arm 3 nnU-Net)
        └── 07_DINOv3_ViT_Small_V5_U_net/                            # 2D U-Net 5-fold segmentation & V5 E2E scripts
            ├── level_oracle_v5.py
            ├── phai_v5_code_snapshot.py
            ├── readout_both.py
            ├── run_e2e.py
            ├── run_e2e_5fold.py
            ├── run_e2e_v5.py
            ├── seg_folds.py
            ├── v5_port.py
            └── v5_train.py
```

---

## Unified 3-Front-End Benchmark Results (95% Bootstrap CI)

All three front-ends were evaluated under the **exact same unified protocol** in `source_code/Classification_Model/eval_gt_model_on_rfdetr_test_5fold.ipynb`:
- **Unified PIR 3D post-processing** (`semantic_to_spider_instances` with default `PP`) across all three front-ends
- **Strict Option 2 disc lookup** (`mask_id = 200 + ivd_idx`) and **5-view co-aligned TTA**
- **Patient-Cluster Bootstrap 95% CI** (`B = 2,000`, `seed = 42`, percentile `[2.5%, 97.5%]`, resampling whole patients with replacement; `*` indicates paired 95% CI excludes `0`)
- **Three Arms**:
  - **Arm 1 (Oracle)**: GT-trained DINOv3 V5 evaluated on Ground Truth masks
  - **Arm 2 (Zero-Shot Transfer)**: GT-trained DINOv3 V5 evaluated on predicted PIR masks
  - **Arm 3 (End-to-End Trained)**: Front-end-adapted DINOv3 V5 evaluated on predicted PIR masks

### 1. Validation / 5-Fold Out-of-Fold (191 Unique Patients, 1,322 GT Graded Discs)

| Front-End | Arm | Discs | QWK (Argmax) | QWK (Round) | Acc (Round) | MAE | Within-1 | Sev→Norm (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GT Masks** | **Arm 1: Oracle** | 1314/1322 | `0.8267 [0.7946, 0.8533]` | `0.8351 [0.8037, 0.8600]` | `0.6301 [0.5932, 0.6651]` | `0.4285 [0.3857, 0.4759]` | `0.9612 [0.9466, 0.9734]` | `1.93 [0.67, 3.57]` |
| **3D nnU-Net v2 (PIR)** | **Arm 2: Zero-Shot** | **1312/1322** | `0.7942 [0.7583, 0.8254]` | `0.8003 [0.7645, 0.8305]` | `0.6067 [0.5694, 0.6410]` | `0.4710 [0.4254, 0.5208]` | `0.9482 [0.9323, 0.9625]` | `3.14 [1.50, 5.32]` |
| **3D nnU-Net v2 (PIR)** | **Arm 3: End-to-End** | **1312/1322** | `0.7905 [0.7555, 0.8200]` | `0.7821 [0.7463, 0.8126]` | `0.5892 [0.5536, 0.6248]` | `0.4718 [0.4280, 0.5203]` | `0.9459 [0.9304, 0.9599]` | `2.66 [1.09, 4.70]` |
| **2D U-Net (PIR)** | **Arm 2: Zero-Shot** | 1305/1322 | **`0.7984 [0.7606, 0.8289]`** | **`0.8097 [0.7734, 0.8393]`** | **`0.6215 [0.5838, 0.6551]`** | `0.4690 [0.4232, 0.5193]` | `0.9517 [0.9368, 0.9661]` | `2.42 [0.99, 4.19]` |
| **2D U-Net (PIR)** | **Arm 3: End-to-End** | 1305/1322 | `0.7972 [0.7596, 0.8284]` | `0.7929 [0.7555, 0.8246]` | `0.6023 [0.5662, 0.6366]` | **`0.4613 [0.4186, 0.5054]`** | **`0.9556 [0.9417, 0.9680]`** | `2.42 [1.00, 4.21]` |
| **RF-DETR (PIR)** | **Arm 2: Zero-Shot** | 1309/1322 | `0.7939 [0.7607, 0.8210]` | `0.7978 [0.7660, 0.8243]` | `0.5943 [0.5585, 0.6271]` | `0.4714 [0.4310, 0.5162]` | `0.9496 [0.9357, 0.9623]` | `2.42 [1.08, 4.04]` |
| **RF-DETR (PIR)** | **Arm 3: End-to-End** | 1309/1322 | `0.7965 [0.7643, 0.8235]` | `0.8015 [0.7698, 0.8274]` | `0.5913 [0.5563, 0.6239]` | `0.4714 [0.4316, 0.5130]` | `0.9526 [0.9394, 0.9653]` | **`1.93 [0.65, 3.48]`** |

### 2. Held-Out Test Set — Full (19 Fixed Patients, 139 GT Discs, 5-Fold Ensemble)

| Front-End | Arm | Discs | QWK (Argmax) | QWK (Round) | Acc (Round) | MAE | Within-1 | Sev→Norm (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GT Masks** | **Arm 1: Oracle** | 138/139 | `0.7426 [0.5392, 0.8833]` | `0.7923 [0.6445, 0.8963]` | `0.6377 [0.5248, 0.7518]` | `0.4855 [0.2954, 0.7500]` | `0.9130 [0.8095, 0.9846]` | `0.00 [0.00, 0.00]` |
| **3D nnU-Net v2 (PIR)** | **Arm 2: Zero-Shot** | **138/139** | `0.7173 [0.4791, 0.8809]` | `0.7000 [0.4653, 0.8689]` | `0.5870 [0.4783, 0.6912]` | `0.5072 [0.3043, 0.7958]` | `0.9058 [0.7974, 0.9781]` | `0.00 [0.00, 0.00]` |
| **3D nnU-Net v2 (PIR)** | **Arm 3: End-to-End** | **138/139** | **`0.7354 [0.5363, 0.8859]`** | `0.7092 [0.4966, 0.8695]` | **`0.6159 [0.5000, 0.7338]`** | **`0.4783 [0.2701, 0.7500]`** | **`0.9130 [0.8102, 0.9850]`** | **`0.00 [0.00, 0.00]`** |
| **2D U-Net (PIR)** | **Arm 2: Zero-Shot** | 137/139 | `0.7156 [0.4659, 0.8842]` | `0.6942 [0.4429, 0.8695]` | `0.5912 [0.4892, 0.6934]` | `0.5036 [0.2908, 0.8072]` | `0.8978 [0.7730, 0.9779]` | `0.00 [0.00, 0.00]` |
| **2D U-Net (PIR)** | **Arm 3: End-to-End** | 137/139 | `0.7220 [0.4855, 0.8827]` | **`0.7354 [0.5230, 0.8871]`** | `0.5985 [0.4885, 0.7163]` | `0.5182 [0.3071, 0.8000]` | `0.9124 [0.7895, 0.9926]` | **`0.00 [0.00, 0.00]`** |
| **RF-DETR (PIR)** | **Arm 2: Zero-Shot** | 136/139 | `0.6836 [0.4419, 0.8550]` | `0.6690 [0.4129, 0.8529]` | `0.5515 [0.4366, 0.6692]` | `0.5515 [0.3597, 0.8286]` | `0.8897 [0.7704, 0.9695]` | `1.67 [0.00, 6.25]` |
| **RF-DETR (PIR)** | **Arm 3: End-to-End** | 136/139 | `0.6800 [0.4367, 0.8532]` | `0.6831 [0.4257, 0.8661]` | `0.5809 [0.4662, 0.7007]` | `0.5735 [0.3776, 0.8532]` | `0.8971 [0.7786, 0.9722]` | **`0.00 [0.00, 0.00]`** |

### 3. Held-Out Test Set — Without Patient 234 (18 Patients, 130 GT Discs, 5-Fold Ensemble)
*(Patient `234_t2` is a severe anatomical outlier scan with 9 graded discs; reporting both with and without Patient 234 isolates systematic grading performance.)*

| Front-End | Arm | Discs | QWK (Argmax) | QWK (Round) | Acc (Round) | MAE | Within-1 | Sev→Norm (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GT Masks** | **Arm 1: Oracle** | 129/130 | `0.8438 [0.7540, 0.8944]` | `0.8613 [0.7821, 0.9065]` | `0.6744 [0.5760, 0.7667]` | `0.3721 [0.2707, 0.4839]` | `0.9612 [0.9313, 0.9851]` | `0.00 [0.00, 0.00]` |
| **3D nnU-Net v2 (PIR)** | **Arm 2: Zero-Shot** | **129/130** | `0.8358 [0.7332, 0.8951]` | `0.8146 [0.6870, 0.8857]` | `0.6202 [0.5246, 0.7132]` | `0.3798 [0.2756, 0.4921]` | `0.9535 [0.9134, 0.9847]` | `0.00 [0.00, 0.00]` |
| **3D nnU-Net v2 (PIR)** | **Arm 3: End-to-End** | **129/130** | `0.8359 [0.7291, 0.8990]` | `0.8149 [0.6901, 0.8851]` | **`0.6512 [0.5496, 0.7482]`** | **`0.3643 [0.2391, 0.4847]`** | `0.9612 [0.9328, 0.9857]` | **`0.00 [0.00, 0.00]`** |
| **2D U-Net (PIR)** | **Arm 2: Zero-Shot** | 128/130 | **`0.8420 [0.7471, 0.8994]`** | `0.8178 [0.6922, 0.8861]` | `0.6250 [0.5417, 0.7087]` | `0.3672 [0.2672, 0.4720]` | `0.9531 [0.9134, 0.9846]` | `0.00 [0.00, 0.00]` |
| **2D U-Net (PIR)** | **Arm 3: End-to-End** | 128/130 | `0.8391 [0.7348, 0.8979]` | **`0.8392 [0.7309, 0.8984]`** | `0.6328 [0.5333, 0.7314]` | `0.3906 [0.2794, 0.5040]` | **`0.9688 [0.9297, 1.0000]`** | **`0.00 [0.00, 0.00]`** |
| **RF-DETR (PIR)** | **Arm 2: Zero-Shot** | 127/130 | `0.7982 [0.6755, 0.8703]` | `0.7905 [0.6447, 0.8713]` | `0.5827 [0.4800, 0.6963]` | `0.4252 [0.3359, 0.5159]` | `0.9449 [0.9127, 0.9764]` | `1.69 [0.00, 6.25]` |
| **RF-DETR (PIR)** | **Arm 3: End-to-End** | 127/130 | `0.7983 [0.6822, 0.8673]` | `0.8109 [0.7008, 0.8788]` | `0.6142 [0.5118, 0.7197]` | `0.4488 [0.3582, 0.5372]` | `0.9528 [0.9212, 0.9839]` | **`0.00 [0.00, 0.00]`** |

### 4. Paired Cost of Predicted Masks (`Δ QWK_Round = Arm 2 − Arm 1`, Unified PIR)

| Front-End | Δ QWK_Round, Dev OOF [95% CI] | Δ QWK_Round, Test Full [95% CI] | Δ QWK_Round, Test No Pt 234 [95% CI] | Folds Agreeing (dev.) |
| :--- | :---: | :---: | :---: | :---: |
| **2D U-Net (PIR)** | **`-0.0254 [-0.0453, -0.0074] *`** | `-0.0980 [-0.2211, -0.0090] *` | **`-0.0435 [-0.1227, -0.0011] *`** | `4/5` |
| **3D nnU-Net v2 (PIR)** | `-0.0347 [-0.0608, -0.0123] *` | **`-0.0922 [-0.2018, -0.0111] *`** | `-0.0467 [-0.1267, -0.0036] *` | `5/5` |
| **RF-DETR (PIR)** | `-0.0373 [-0.0526, -0.0228] *` | `-0.1233 [-0.2450, -0.0310] *` | `-0.0708 [-0.1661, -0.0197] *` | `5/5` |

### Key Takeaways
- **PIR 3D Post-Processing Eliminates Level Shifts**: Applying deterministic PIR post-processing to RF-DETR cut disc splits by **3.4×** (`2.45% → 0.72%`), raising `Disc_StrictOK_%` by **+8.77%** and `ZeroShift_Series_%` by **+6.32%**, driving a `+0.036` to `+0.070` QWK jump on Test.
- **Zero Severe-to-Normal Errors on Test Across All Adapted Pipelines**: Every End-to-End adapted pipeline (**Arm 3**) achieved **`0.00%` Severe-to-Normal error** on the held-out test set while improving `QWK (Round)` and `Accuracy (Round)` over Zero-Shot (**Arm 2**).
- **Strongest Front-Ends**: **3D nnU-Net v2 (PIR) + ExpC** achieved `138/139` test disc coverage (matching GT Oracle), highest `QWK (Argmax)` (`0.7354` Full / `0.8359` No Pt 234), highest `Acc (Round)` (`0.6512` No Pt 234), and lowest `MAE` (`0.4783` Full / `0.3643` No Pt 234); **2D U-Net (PIR) + V5** achieved the highest test `QWK (Round)` (`0.7354` Full / `0.8392` No Pt 234) and `Within-1` (`0.9688` No Pt 234).

---

## Environment Setup

Tested on **Windows / Linux** with **Python 3.12**, **PyTorch (CUDA)**, and an **NVIDIA RTX 4060 (8 GB VRAM)** (BF16 AMP):

```bash
conda create -n image_analysis python=3.12 -y
conda activate image_analysis

# Core deep learning & medical imaging stack
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install SimpleITK numpy pandas scipy scikit-learn scikit-image opencv-python pillow matplotlib tqdm
pip install transformers streamlit

# Segmentation front-end packages
pip install nnunetv2          # For 3D nnU-Net v2 (ResEnc)
pip install rfdetr supervision pycocotools  # For RFDETRSeg2XLarge
```

---

## Training & Reproducing Pretrained Weights

Because pretrained checkpoints are not hosted publicly, you can reproduce all Stage-1 and Stage-2 weights directly from the SPIDER dataset (`images/*.mha`, `masks/*.mha`, `radiological_gradings.csv`) and the 5-fold patient split manifest (`merged_5fold.csv`):

| Stage | Model | Notebook / Script |
| :--- | :--- | :--- |
| **Stage 1** | 3D nnU-Net v2 (`3d_fullres` ResEnc + PIR) | `source_code/Segment_Model/nnU_net/train_spider_seg_nnunetv2_colab.ipynb` |
| **Stage 1** | 2D U-Net Baseline (`B0`, 5-fold) | `source_code/Classification_Model/07_DINOv3_ViT_Small_V5_U_net/seg_folds.py` & `source_code/Segment_Model/Baseline/train.py` |
| **Stage 1** | RF-DETR (`RFDETRSeg2XLarge` + PIR, 5-fold) | `source_code/Segment_Model/RF_DETR/train_rfdetr_seg_5fold.ipynb` |
| **Stage 2** | DINOv3-ViT-Small V5 (GT Masks — Arm 1/2) | `source_code/Classification_Model/train_dinov3_vits16_pfirrmann_5fold_v5.ipynb` |
| **Stage 2** | DINOv3-ViT-Small V5 ExpC (nnU-Net-Adapted) | `source_code/Classification_Model/07_DINOv3_ViT_Small_V5_nnU_net/train_dinov3_v5_expc_seg_adapted_local4060.ipynb` |
| **Stage 2** | DINOv3-ViT-Small V5 (2D U-Net-Adapted) | `source_code/Classification_Model/07_DINOv3_ViT_Small_V5_U_net/v5_train.py` |
| **Stage 2** | DINOv3-ViT-Small V5 (RF-DETR-Adapted) | `source_code/Classification_Model/train_dinov3_vits16_pfirrmann_5fold_v5_rfdetr.ipynb` |
| **Evaluation** | Unified 3-Way All-Front-Ends Benchmark (95% CI) | `source_code/Classification_Model/eval_gt_model_on_rfdetr_test_5fold.ipynb` |

### Expected Local Directory Layout for `app.py`
Once you have downloaded the SPIDER dataset and trained checkpoints locally, place them alongside `source_code/app.py` using this structure:

```text
source_code/
├── app.py
├── merged_5fold.csv
├── Spider_Dataset/
│   ├── images/*.mha
│   └── masks/*.mha                                                        # Optional: enables live 3D Dice reference
├── Segment_Model/
│   ├── nnU_net/runs/{1_fold..5_fold}/checkpoint_best.pth
│   ├── Baseline/runs/{1_fold..5_fold}/best.pt
│   └── RF_DETR/runs/{1_fold..5_fold}/checkpoint_best_total.pth
└── Classification_Model/
    ├── 07_DINOv3_ViT_Small_V5_nnU_net/fold_{1..5}/best_expc_dinov5.pt
    ├── 07_DINOv3_ViT_Small_V5_U_net/runs/fold_{1..5}/best_ft_dinov5.pt
    └── 07_DINOv3_ViT_Small_V5_RFDETR/fold_{1..5}/best_ft_dinov5_rfdetr.pt
```

---

## Running the Interactive Streamlit App

```bash
cd source_code
streamlit run app.py
```

### App Features
- **3-Pipeline Switcher** (sidebar): Switch seamlessly between **3D nnU-Net v2 + DINOv3 V5 (ExpC)** *(default)*, **RF-DETR + DINOv3 V5 (RF-DETR)**, and **2D U-Net + DINOv3 V5 (U-Net)**, plus **Fold 1–5** selection and optional **5-view TTA** toggle.
- **210-Case Bullet Selector**: Filter by Patient ID or fold split (`All T2`, `Test`, `Validation`, `Training`) and click any case bullet (e.g. `101_t2.mha`, `234_t2.mha`) to run end-to-end segmentation + Pfirrmann grading immediately.
- **Offline DINOv3 Loading**: Instantiates `DINOv3ViTModel` offline directly from local `.pt` checkpoints (zero Hugging Face token or internet needed at inference time).
- **Rich Clinical Inspection & Exports**:
  - Upright 3D-Slicer sagittal MRI overlay with per-disc Pfirrmann grade callouts (`Pred` vs. `GT`)
  - Per-disc Predict vs. Ground Truth bar chart & scan-level metrics (`Coverage`, `Exact Acc`, `Within ±1`, `MAE`, `QWK`, and optional 3D Segmentation Dice)
  - Per-disc `384 × 384` Formula B ROI, dual bitmask overlay, morphological measurements, and 5-grade probability chart
  - One-click download of the predicted 3D `.mha` SPIDER mask and `.csv` Pfirrmann grading report.

---

## Dataset, Pretrained Models & Citations

### Dataset — SPIDER Lumbar Spine MRI
> van der Graaf, J. W., van Hooff, M. L., Buckens, C. F. M., Rutten, M., van Susante, J. L. C., Kroeze, R. J., de Kleuver, M., van Ginneken, B., & Lessmann, N. (2024). *Lumbar spine segmentation in MR images: a dataset and a public benchmark*. **Scientific Data**, 11, 264. https://doi.org/10.1038/s41597-024-03090-w

### Pretrained Classification Backbone — DINOv3 (`facebook/dinov3-vits16-pretrain-lvd1689m`)
> Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., Khalidov, V., Szafraniec, M., Yi, S., Ramamonjisoa, M., Massa, F., Haziza, D., Wehrstedt, L., Wang, J., Darcet, T., Moutakanni, T., Sentana, L., Roberts, C., Vedaldi, A., Tolan, J., Brandt, J., Couprie, C., Mairal, J., Jégou, H., Labatut, P., & Bojanowski, P. (2025). *DINOv3*. Meta AI Research. https://arxiv.org/abs/2508.10104  
> Hugging Face checkpoint: https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m

### Pretrained Segmentation Model — RF-DETR (`RFDETRSeg2XLarge`)
> Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., & Peri, N. (2026). *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*. **ICLR 2026**. https://arxiv.org/abs/2511.09554  
> GitHub repository: https://github.com/roboflow/rf-detr

### Segmentation Framework — nnU-Net v2 (Residual Encoder)
> Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*. **Nature Methods**, 18, 203–211. https://doi.org/10.1038/s41592-020-01008-z
>
> Isensee, F., Wald, T., Ulrich, C., Baumgartner, M., Roy, S., Maier-Hein, K., & Jaeger, P. F. (2024). *nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation*. **MICCAI 2024**. https://arxiv.org/abs/2404.09556  
> GitHub repository: https://github.com/MIC-DKFZ/nnUNet

---

## Team Members

**Course:** CI7104 Computer Vision — National Institute of Development Administration (NIDA)

| Member | Role / Primary Contributions |
| :--- | :--- |
| **6720411003 Boonvichit Warisut** | Stage-1 3D nnU-Net v2 (ResEnc), PIR 3D Post-Processing, Stage-2 DINOv3-ViT-Small V5 & Exp C |
| **6720411001 Witheetat Amatyakul** | Stage-1 2D U-Net (Baseline B0), 3D Instance Evaluation Metrics (`Baseline/metrics.py`), End-to-End U-Net Pipeline & Unified 3-Way 95% CI Benchmark & Feature importance |
| **6720412002 Keeta Kimila** | Stage-1 RF-DETR (`RFDETRSeg2XLarge`), End-to-End RF-DETR Training , Streamlit App (`app.py`) |
