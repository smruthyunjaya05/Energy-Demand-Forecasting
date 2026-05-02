"""
inference.py — Run TFLite inference on the test set and evaluate predictions.

Steps:
  1. Load the TFLite model and allocate tensors.
  2. Load the scaler and processed test data.
  3. Run inference on the full test set.
  4. Inverse-transform predictions and actuals to original scale.
  5. Compute MAE and RMSE per zone.
  6. Generate actual vs predicted plots for all three zones.
  7. Save evaluation metrics to results/metrics_report.txt (appended).

Run standalone:
    python inference.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
import joblib

from utils import (
    TFLITE_MODEL_PATH, SCALER_PATH, PROCESSED_DATA_PATH,
    RESULTS_DIR, FEATURE_COLS, TARGET_COLS,
    ensure_dirs, section,
)


# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD TFLITE INTERPRETER
# ──────────────────────────────────────────────────────────────────────────────

def load_interpreter(tflite_path: str = TFLITE_MODEL_PATH):
    """Load and allocate the TFLite interpreter."""
    section("Loading TFLite Interpreter")
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print(f"  Model path     : {tflite_path}")
    print(f"  Input  shape   : {input_details[0]['shape']}")
    print(f"  Output shape   : {output_details[0]['shape']}")
    return interpreter, input_details, output_details


# ──────────────────────────────────────────────────────────────────────────────
# 2. RUN BATCH INFERENCE
# ──────────────────────────────────────────────────────────────────────────────

def run_inference(interpreter, input_details, output_details,
                  X_test: np.ndarray) -> np.ndarray:
    """
    Run inference sample-by-sample on the test set.
    TFLite interpreters typically accept one sample at a time (batch size = 1).

    Returns:
        predictions : np.ndarray  (N_test, 3)
    """
    section("Running Inference on Test Set")
    predictions = []

    for i, sample in enumerate(X_test):
        # Add batch dimension: (24, 6) → (1, 24, 6)
        inp = sample[np.newaxis, :, :].astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], inp)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details[0]["index"])
        predictions.append(out[0])

        if (i + 1) % 500 == 0:
            print(f"  Processed {i+1}/{len(X_test)} samples...")

    predictions = np.array(predictions, dtype=np.float32)
    print(f"  Inference complete. Predictions shape: {predictions.shape}")
    return predictions


# ──────────────────────────────────────────────────────────────────────────────
# 3. INVERSE TRANSFORM
# ──────────────────────────────────────────────────────────────────────────────

def inverse_transform_targets(scaler, y_scaled: np.ndarray) -> np.ndarray:
    """
    Inverse-transform the scaled zone values back to original units (Wh).

    The scaler was fitted on all 6 features. To inverse-transform only the
    3 target columns (Zone1, Zone2, Zone3 — indices 3, 4, 5), we create a
    dummy full-feature array, fill the target slots, then inverse-transform.
    """
    n_features = scaler.n_features_in_
    target_indices = [FEATURE_COLS.index(col) for col in TARGET_COLS]

    # Dummy full-feature array, zeroed
    dummy = np.zeros((len(y_scaled), n_features), dtype=np.float32)
    for i, idx in enumerate(target_indices):
        dummy[:, idx] = y_scaled[:, i]

    # Inverse-transform the full array, then extract target columns
    inv = scaler.inverse_transform(dummy)
    return inv[:, target_indices]


# ──────────────────────────────────────────────────────────────────────────────
# 4. EVALUATE METRICS
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute MAE and RMSE for each zone.

    Args:
        y_true : np.ndarray  (N, 3)  — actual values in original units
        y_pred : np.ndarray  (N, 3)  — predicted values in original units

    Returns:
        dict with mae_z1, mae_z2, mae_z3, rmse_z1, rmse_z2, rmse_z3
    """
    section("Evaluation Metrics (Original Scale)")
    metrics = {}
    zone_names = ["Zone 1", "Zone 2", "Zone 3"]

    for i, name in enumerate(zone_names):
        diff = y_true[:, i] - y_pred[:, i]
        mae  = np.mean(np.abs(diff))
        rmse = np.sqrt(np.mean(diff ** 2))
        metrics[f"mae_z{i+1}"]  = mae
        metrics[f"rmse_z{i+1}"] = rmse
        print(f"  {name}  →  MAE: {mae:>10.2f} Wh  |  RMSE: {rmse:>10.2f} Wh")

    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# 5. PLOT ACTUAL VS PREDICTED
# ──────────────────────────────────────────────────────────────────────────────

def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray,
                              metrics: dict, n_show: int = 200):
    """
    Plot actual vs predicted power consumption for all three zones.
    Only the first n_show test samples are shown for readability.

    Saves to results/actual_vs_predicted.png.
    """
    section("Generating Actual vs Predicted Plots")

    zone_names  = ["Zone 1", "Zone 2", "Zone 3"]
    zone_colors = [("#1565C0", "#EF5350"), ("#2E7D32", "#FF6F00"), ("#4A148C", "#F06292")]

    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
    fig.suptitle("Actual vs Predicted Power Consumption — Edge AI TFLite Model",
                 fontsize=14, fontweight="bold")

    n = min(n_show, len(y_true))
    x = np.arange(n)

    for i, (name, (c_actual, c_pred)) in enumerate(zip(zone_names, zone_colors)):
        ax = axes[i]
        ax.plot(x, y_true[:n, i], label=f"Actual {name}",    color=c_actual, linewidth=1.5, alpha=0.9)
        ax.plot(x, y_pred[:n, i], label=f"Predicted {name}", color=c_pred,   linewidth=1.5, alpha=0.8, linestyle="--")
        ax.set_ylabel("Power (Wh)")
        ax.set_title(
            f"{name}  |  MAE: {metrics[f'mae_z{i+1}']:.1f} Wh  |  RMSE: {metrics[f'rmse_z{i+1}']:.1f} Wh",
            fontsize=10,
        )
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel(f"Test Sample Index (first {n} of {len(y_true)} shown)")
    plt.tight_layout()

    out_path = os.path.join(RESULTS_DIR, "actual_vs_predicted.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Plot saved → {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# 6. SAVE METRICS TO REPORT
# ──────────────────────────────────────────────────────────────────────────────

def append_eval_metrics(metrics: dict):
    """Append evaluation metrics to results/metrics_report.txt."""
    report_path = os.path.join(RESULTS_DIR, "metrics_report.txt")
    bar = "-" * 60
    lines = [
        "",
        bar,
        "  EVALUATION METRICS (Test Set — Original Scale)",
        bar,
        f"  Zone 1  MAE  : {metrics['mae_z1']:>12.2f} Wh",
        f"  Zone 2  MAE  : {metrics['mae_z2']:>12.2f} Wh",
        f"  Zone 3  MAE  : {metrics['mae_z3']:>12.2f} Wh",
        bar,
        f"  Zone 1  RMSE : {metrics['rmse_z1']:>12.2f} Wh",
        f"  Zone 2  RMSE : {metrics['rmse_z2']:>12.2f} Wh",
        f"  Zone 3  RMSE : {metrics['rmse_z3']:>12.2f} Wh",
        bar,
    ]
    with open(report_path, "a") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Evaluation metrics appended → {report_path}")


# ──────────────────────────────────────────────────────────────────────────────
# DEMO: SINGLE SAMPLE INFERENCE
# ──────────────────────────────────────────────────────────────────────────────

def demo_single_inference(interpreter, input_details, output_details,
                          X_test: np.ndarray, y_test: np.ndarray, scaler):
    """Print a side-by-side comparison for one sample (index 0)."""
    section("Demo — Single Sample Inference")

    sample = X_test[0:1].astype(np.float32)
    interpreter.set_tensor(input_details[0]["index"], sample)
    interpreter.invoke()
    pred_scaled = interpreter.get_tensor(output_details[0]["index"])

    actual_scaled = y_test[0:1]   # Shape (1, 3)

    # Inverse-transform to original scale
    pred_orig   = inverse_transform_targets(scaler, pred_scaled)
    actual_orig = inverse_transform_targets(scaler, actual_scaled)

    zone_names = ["Zone 1", "Zone 2", "Zone 3"]
    print(f"  {'Zone':<10} {'Actual (Wh)':>14} {'Predicted (Wh)':>16} {'Error (Wh)':>12}")
    print(f"  {'─'*10} {'─'*14} {'─'*16} {'─'*12}")
    for i, name in enumerate(zone_names):
        actual = actual_orig[0, i]
        pred   = pred_orig[0, i]
        err    = actual - pred
        print(f"  {name:<10} {actual:>14.1f} {pred:>16.1f} {err:>12.1f}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def run_inference_pipeline():
    """Full inference evaluation pipeline."""
    ensure_dirs()

    # Load TFLite model
    interpreter, input_details, output_details = load_interpreter()

    # Load scaler and test data
    section("Loading Scaler and Test Data")
    scaler = joblib.load(SCALER_PATH)
    data   = np.load(PROCESSED_DATA_PATH)
    X_test = data["X_test"]
    y_test = data["y_test"]
    print(f"  X_test shape : {X_test.shape}")
    print(f"  y_test shape : {y_test.shape}")

    # Demo single inference
    demo_single_inference(interpreter, input_details, output_details, X_test, y_test, scaler)

    # Full test-set inference
    y_pred_scaled = run_inference(interpreter, input_details, output_details, X_test)

    # Inverse-transform back to original units
    section("Inverse-Transforming to Original Scale")
    y_pred_orig = inverse_transform_targets(scaler, y_pred_scaled)
    y_true_orig = inverse_transform_targets(scaler, y_test)

    # Evaluate
    metrics = compute_metrics(y_true_orig, y_pred_orig)

    # Plot
    plot_actual_vs_predicted(y_true_orig, y_pred_orig, metrics)

    # Append metrics to report file
    append_eval_metrics(metrics)

    return metrics


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_inference_pipeline()
