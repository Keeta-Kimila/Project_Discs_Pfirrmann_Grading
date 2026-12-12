"""Paths and fixed settings shared by every notebook. Values here implement EXPERIMENTS.md sections 1-3."""
import os
from pathlib import Path

ON_COLAB = Path("/content").exists()

# ---- project root on the shared Drive (Karn/Key: shortcut in My Drive; Phai: original path) ----
_ROOT_CANDIDATES = [
    Path("/content/drive/MyDrive/COMVI_Project"),
    Path("/content/drive/MyDrive/1.69 Master/Computer Vision/COMVI_Project"),
    Path("G:/.shortcut-targets-by-id/1w14HarmQjWlyXbriE_ek9fn1iQ6zUGsL/COMVI_Project"),
    Path("G:/My Drive/COMVI_Project"),
]
PROJECT_ROOT = next((p for p in _ROOT_CANDIDATES if p.exists()), None)

MEMBER = "karn"
# The team rules allow writes only inside workspaces/<member>/ (plus appending rows to experiments_log.csv).
WORKSPACE = PROJECT_ROOT / "workspaces" / MEMBER if PROJECT_ROOT else Path("workspace_local")
EXPERIMENTS_LOG = PROJECT_ROOT / "experiments_log.csv" if PROJECT_ROOT else None

# Raw SPIDER zips (the 4 Zenodo files): Phai's shared copy first, then a workspace copy as fallback.
RAW_ZIP_DIRS = [p for p in [PROJECT_ROOT / "shared_data" / "raw" / "Spider_Dataset" if PROJECT_ROOT else None,
                            WORKSPACE / "data" / "SPIDER"] if p is not None]
RUNS_DIR = WORKSPACE / "runs"          # checkpoints, predictions, metric tables (one folder per run)
SPLIT_FILE = WORKSPACE / "split.json"

# Fast local disk for unzipped data and the preprocessed cache (rebuilt each Colab session).
LOCAL = Path("/content/spider") if ON_COLAB else Path(os.environ.get("SPIDER_LOCAL", "C:/dev/spine-data/local"))
RAW_DIR = LOCAL / "raw"                # images/*.mha, masks/*.mha, overview.csv, radiological_gradings.csv
CACHE_DIR = LOCAL / "cache"            # preprocessed .npz per series

ZENODO = "https://zenodo.org/records/10159290/files/"
ZENODO_FILES = ["images.zip", "masks.zip", "overview.csv", "radiological_gradings.csv"]

# ---- data rules (EXPERIMENTS.md section 1) ----
SPLIT_SEED = 42
VAL_FRACTION = 0.20                    # of SPIDER *training* patients
USE_SPACE = False                      # T2 SPACE series are excluded from all main runs
INPLANE_MM = 0.625                     # in-plane resampling target (median of T1/T2 series)
CLIP_PCT = (0.5, 99.5)                 # intensity clipping percentiles before z-scoring

# Semantic training classes
BG, VERT, DISC, CANAL = 0, 1, 2, 3
CLASS_NAMES = {VERT: "vertebra", DISC: "disc", CANAL: "canal"}
N_CLASSES = 4

# ---- metric rules (EXPERIMENTS.md section 3) ----
COV_MERGE = 0.5        # cov(g,p) needed on two references for a merge
PUR_SPLIT = 0.5        # purity of each fragment for a split
COV_SPLIT = 0.1        # minimum coverage of each fragment for a split
COV_FOUND = 0.5        # below this for every prediction -> missed
IOU_MATCH = 0.5        # one-to-one match for "correct"
VERSE_MM = 20.0        # VerSe-style identification radius
MIN_COMPONENT_MM3 = {VERT: 1000.0, DISC: 200.0}   # placeholders; tuned on val, then frozen
