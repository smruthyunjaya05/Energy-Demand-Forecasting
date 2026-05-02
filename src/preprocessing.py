"""
preprocessing.py — Data loading, resampling, normalization, and sequence creation.

Steps:
  1. Load dataset and parse DateTime column.
  2. Set DateTime as time-series index.
  3. Resample from 10-minute to hourly (mean aggregation).
  4. Handle missing values via linear interpolation then drop remaining NaN.
  5. Select the 6 feature columns required by the spec.
  6. Apply MinMaxScaler (fit on train split, transform both splits).
  7. Create sliding-window sequences: X → (24, 6), y → (3,).
  8. Save scaler and processed arrays so other modules can reuse them.

Run standalone:
    python preprocessing.py
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

from utils import (
    DATASET_PATH, SCALER_PATH, PROCESSED_DATA_PATH,
    FEATURE_COLS, TARGET_COLS,
    SEQ_LEN, TRAIN_RATIO,
    ensure_dirs, section,
)


# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATASET
# ──────────────────────────────────────────────────────────────────────────────

def load_dataset(path: str = DATASET_PATH) -> pd.DataFrame:
    """Load CSV, parse Datetime column, and set it as the index."""
    section("Step 1 — Loading Dataset")
    df = pd.read_csv(path)

    # Strip surrounding quotes from column names (some CSVs have them)
    df.columns = df.columns.str.strip().str.strip('"')

    # Convert the DateTime string column to proper datetime objects
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df.set_index("Datetime", inplace=True)
    df.sort_index(inplace=True)

    print(f"  Loaded  : {len(df):,} rows  |  {df.shape[1]} columns")
    print(f"  Range   : {df.index.min()}  →  {df.index.max()}")
    print(f"  Columns : {list(df.columns)}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 2. RESAMPLE TO HOURLY
# ──────────────────────────────────────────────────────────────────────────────

def resample_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample 10-minute data to 1-hour intervals using mean aggregation."""
    section("Step 2 — Resampling to Hourly")
    df_hourly = df.resample("h").mean()
    print(f"  Before  : {len(df):,} rows (10-min intervals)")
    print(f"  After   : {len(df_hourly):,} rows (hourly intervals)")
    return df_hourly


# ──────────────────────────────────────────────────────────────────────────────
# 3. HANDLE MISSING VALUES
# ──────────────────────────────────────────────────────────────────────────────

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Linearly interpolate NaN values, then drop any still-remaining NaN."""
    section("Step 3 — Handling Missing Values")
    missing_before = df.isnull().sum().sum()
    df = df.interpolate(method="linear", limit_direction="both")
    df = df.dropna()
    missing_after = df.isnull().sum().sum()
    print(f"  NaN before interpolation : {missing_before}")
    print(f"  NaN after  interpolation : {missing_after}")
    print(f"  Remaining rows           : {len(df):,}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 4. SELECT FEATURES
# ──────────────────────────────────────────────────────────────────────────────

def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the 6 feature columns specified in the project requirements."""
    section("Step 4 — Selecting Feature Columns")
    df = df[FEATURE_COLS].copy()
    print(f"  Features selected : {FEATURE_COLS}")
    print(f"  DataFrame shape   : {df.shape}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 5. NORMALIZE
# ──────────────────────────────────────────────────────────────────────────────

def normalize(df: pd.DataFrame, train_size: int):
    """
    Fit MinMaxScaler on training data only, then transform both splits.

    Returns:
        scaled_data  : np.ndarray of shape (N, 6), fully scaled
        scaler       : fitted MinMaxScaler (saved to disk)
    """
    section("Step 5 — Normalization (MinMaxScaler)")
    scaler = MinMaxScaler()

    # Fit only on training rows to avoid data leakage
    scaler.fit(df.values[:train_size])
    scaled = scaler.transform(df.values)

    # Persist scaler for inference-time inverse-transform
    joblib.dump(scaler, SCALER_PATH)
    print(f"  Scaler fitted on {train_size:,} training rows")
    print(f"  Scaler saved to  : {SCALER_PATH}")
    return scaled, scaler


# ──────────────────────────────────────────────────────────────────────────────
# 6. CREATE SEQUENCES
# ──────────────────────────────────────────────────────────────────────────────

def create_sequences(data: np.ndarray, seq_len: int = SEQ_LEN):
    """
    Build sliding-window sequences for time-series forecasting.

    For each time step t:
      X[i] = data[t : t+seq_len]          shape: (seq_len, N_FEATURES)
      y[i] = data[t+seq_len, 3:6]         shape: (3,)   — Zone 1, 2, 3 only

    Returns:
        X : np.ndarray  (N_samples, 24, 6)
        y : np.ndarray  (N_samples, 3)
    """
    section("Step 6 — Creating Sequences")

    # Target column indices inside FEATURE_COLS (Zone1=3, Zone2=4, Zone3=5)
    target_indices = [FEATURE_COLS.index(col) for col in TARGET_COLS]

    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])            # 24-step window
        y.append(data[i + seq_len, target_indices]) # Next-hour zone values

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    print(f"  X shape : {X.shape}  (samples, seq_len, features)")
    print(f"  y shape : {y.shape}  (samples, 3 zones)")
    return X, y


# ──────────────────────────────────────────────────────────────────────────────
# 7. TRAIN / TEST SPLIT
# ──────────────────────────────────────────────────────────────────────────────

def train_test_split_ts(X: np.ndarray, y: np.ndarray, ratio: float = TRAIN_RATIO):
    """
    Split X and y into train / test sets without shuffling
    (crucial for time-series to avoid look-ahead bias).
    """
    section("Step 7 — Train / Test Split")
    split = int(len(X) * ratio)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"  Train samples : {len(X_train):,}  ({ratio*100:.0f}%)")
    print(f"  Test  samples : {len(X_test):,}  ({(1-ratio)*100:.0f}%)")
    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def run_preprocessing():
    """Execute the full preprocessing pipeline and save outputs."""
    ensure_dirs()

    # Step 1-4: load → resample → clean → select
    df = load_dataset()
    df = resample_hourly(df)
    df = handle_missing(df)
    df = select_features(df)

    # Determine train boundary for scaler fitting
    train_size = int(len(df) * TRAIN_RATIO)

    # Step 5: normalize
    scaled, scaler = normalize(df, train_size)

    # Step 6: create sequences
    X, y = create_sequences(scaled)

    # Step 7: train/test split
    X_train, X_test, y_train, y_test = train_test_split_ts(X, y)

    # Persist processed arrays so training script can load them directly
    np.savez(
        PROCESSED_DATA_PATH,
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
    )
    section("Preprocessing Complete")
    print(f"  Processed data saved to : {PROCESSED_DATA_PATH}")
    print(f"  Scaler saved to         : {SCALER_PATH}")

    return X_train, X_test, y_train, y_test, scaler


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_preprocessing()
