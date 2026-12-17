"""Paths, class lists and file names shared by all notebooks."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

RAW_FILE = DATA_DIR / "LSWMD.pkl"          # WM-811K, downloaded by hand (see README)
X_FILE = DATA_DIR / "X64.npy"              # all wafer maps, resized to 64 x 64
META_FILE = DATA_DIR / "meta.pkl"          # one row per wafer: label, split, lot, ...

AE_WEIGHTS = DATA_DIR / "autoencoder.pt"
EMB_WEIGHTS = DATA_DIR / "embedder_9cls.pt"                 # trained on all 8 patterns + none
EMB_NO_SCRATCH_WEIGHTS = DATA_DIR / "embedder_8cls_no_scratch.pt"   # Scratch held out
EMB_3CH_WEIGHTS = DATA_DIR / "embedder_3ch.pt"              # ablation: extra error channel
PROTOTYPES = DATA_DIR / "prototypes_9cls.npy"
PIPELINE_CONFIG = DATA_DIR / "pipeline_config.json"
RESULTS_TEST = DATA_DIR / "results_test_pipeline.csv"
RESULTS_UNLABELED = DATA_DIR / "results_unlabeled.pkl"

PATTERNS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
CLASSES = ["none"] + PATTERNS                              # 9 classes, index 0 = normal
CLASSES_NO_SCRATCH = [c for c in CLASSES if c != "Scratch"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
