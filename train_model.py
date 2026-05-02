"""
train_model.py — Build and train the lightweight Edge AI dense neural network.

Architecture (as specified):
    Input (24, 6) → Flatten → Dense(64, relu) → Dense(32, relu) → Dense(3)

Training settings:
    - Loss     : MSE
    - Metrics  : MAE
    - Optimizer: Adam
    - Epochs   : 50 (with early stopping, patience=10)
    - Batch    : 32

Outputs:
    model/energy_model.keras        — saved Keras model
    results/training_history.png    — loss + MAE curves

Run standalone:
    python train_model.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend (safe for all OS)
import matplotlib.pyplot as plt
import tensorflow as tf

from utils import (
    KERAS_MODEL_PATH, PROCESSED_DATA_PATH, RESULTS_DIR,
    SEQ_LEN, N_FEATURES, N_TARGETS,
    EPOCHS, BATCH_SIZE, PATIENCE,
    ensure_dirs, section,
)


# ──────────────────────────────────────────────────────────────────────────────
# MODEL DEFINITION
# ──────────────────────────────────────────────────────────────────────────────

def build_model(seq_len: int = SEQ_LEN, n_features: int = N_FEATURES,
                n_targets: int = N_TARGETS) -> tf.keras.Model:
    """
    Build the lightweight dense model as specified:
        Flatten → Dense(64, relu) → Dense(32, relu) → Dense(3)
    """
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(seq_len, n_features)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(n_targets),   # Linear output for regression
        ],
        name="edge_energy_forecaster",
    )
    return model


# ──────────────────────────────────────────────────────────────────────────────
# TRAINING
# ──────────────────────────────────────────────────────────────────────────────

def train(X_train: np.ndarray, y_train: np.ndarray,
          X_test: np.ndarray,  y_test: np.ndarray) -> tf.keras.Model:
    """Compile, train, and save the model. Returns the trained model."""

    section("Building Model")
    model = build_model()
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.summary()

    section("Training Model")
    callbacks = [
        # Save the best model checkpoint during training
        tf.keras.callbacks.ModelCheckpoint(
            filepath=KERAS_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        # Stop early if val_loss doesn't improve for PATIENCE epochs
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        # Reduce LR on plateau for smoother convergence
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    # Ensure the best model is saved (ModelCheckpoint handles this, but be explicit)
    model.save(KERAS_MODEL_PATH)
    section("Model Saved")
    print(f"  Keras model → {KERAS_MODEL_PATH}")

    return model, history


# ──────────────────────────────────────────────────────────────────────────────
# PLOT TRAINING HISTORY
# ──────────────────────────────────────────────────────────────────────────────

def plot_training_history(history):
    """Save training loss and MAE curves to results/training_history.png."""
    section("Plotting Training History")

    epochs_ran = len(history.history["loss"])
    ep = range(1, epochs_ran + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History — Edge AI Energy Forecaster", fontsize=14, fontweight="bold")

    # — Loss (MSE) —
    axes[0].plot(ep, history.history["loss"],     label="Train Loss (MSE)", color="#2196F3", linewidth=2)
    axes[0].plot(ep, history.history["val_loss"], label="Val Loss (MSE)",   color="#F44336", linewidth=2, linestyle="--")
    axes[0].set_title("Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # — MAE —
    axes[1].plot(ep, history.history["mae"],     label="Train MAE", color="#4CAF50", linewidth=2)
    axes[1].plot(ep, history.history["val_mae"], label="Val MAE",   color="#FF9800", linewidth=2, linestyle="--")
    axes[1].set_title("Mean Absolute Error (MAE)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "training_history.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Training history plot → {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def run_training():
    """Load processed data and run the full training pipeline."""
    ensure_dirs()

    # Load preprocessed arrays saved by preprocessing.py
    section("Loading Preprocessed Data")
    data = np.load(PROCESSED_DATA_PATH)
    X_train = data["X_train"]
    X_test  = data["X_test"]
    y_train = data["y_train"]
    y_test  = data["y_test"]
    print(f"  X_train : {X_train.shape}  |  y_train : {y_train.shape}")
    print(f"  X_test  : {X_test.shape}   |  y_test  : {y_test.shape}")

    # Train
    model, history = train(X_train, y_train, X_test, y_test)

    # Plot
    plot_training_history(history)

    return model


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_training()
