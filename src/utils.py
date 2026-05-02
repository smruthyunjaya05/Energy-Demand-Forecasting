"""
utils.py — Shared constants, paths, and helpers for the Edge AI project.
All other modules import from here to keep paths and config in one place.

Directory layout this file assumes:
  <project_root>/
    src/           <- this file lives here
      utils.py
    data/
      powerconsumption.csv
    model/         <- generated model artifacts
    results/       <- generated plots and reports
    ui/            <- web dashboard frontend
"""

import os

# ── Project root (two levels up from src/utils.py) ───────────────────────────
# src/utils.py  ->  src/  ->  project_root/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Directory paths ───────────────────────────────────────────────────────────
DATA_DIR    = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR   = os.path.join(PROJECT_ROOT, "model")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# ── File paths ────────────────────────────────────────────────────────────────
DATASET_PATH        = os.path.join(DATA_DIR,   "powerconsumption.csv")
KERAS_MODEL_PATH    = os.path.join(MODEL_DIR,  "energy_model.keras")
TFLITE_MODEL_PATH   = os.path.join(MODEL_DIR,  "energy_model.tflite")
SCALER_PATH         = os.path.join(MODEL_DIR,  "scaler.pkl")
PROCESSED_DATA_PATH = os.path.join(MODEL_DIR,  "processed_data.npz")

# ── Feature / target columns ──────────────────────────────────────────────────
# Six input features used for sequence creation
FEATURE_COLS = [
    "Temperature",
    "Humidity",
    "WindSpeed",
    "PowerConsumption_Zone1",
    "PowerConsumption_Zone2",
    "PowerConsumption_Zone3",
]

# Three target columns (next-hour prediction)
TARGET_COLS = [
    "PowerConsumption_Zone1",
    "PowerConsumption_Zone2",
    "PowerConsumption_Zone3",
]

# ── Sequence hyper-parameters ─────────────────────────────────────────────────
SEQ_LEN    = 24   # Look-back window: 24 hours
N_FEATURES = 6    # Number of input features
N_TARGETS  = 3    # Number of output targets (Zone 1, 2, 3)

# ── Train / test split ────────────────────────────────────────────────────────
TRAIN_RATIO = 0.80  # 80 % training, 20 % testing

# ── Training hyper-parameters ─────────────────────────────────────────────────
EPOCHS     = 50
BATCH_SIZE = 32
PATIENCE   = 10   # Early-stopping patience (epochs without improvement)

# ── Ensure output directories exist ──────────────────────────────────────────
def ensure_dirs():
    """Create data/, model/, and results/ directories if they don't exist."""
    os.makedirs(DATA_DIR,    exist_ok=True)
    os.makedirs(MODEL_DIR,   exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Pretty printing helper ────────────────────────────────────────────────────
def section(title: str):
    """Print a section header to the console."""
    bar = "-" * 60
    print(f"\n{bar}")
    print(f"  {title}")
    print(f"{bar}")
