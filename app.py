"""
app.py - Flask API backend for the Edge AI Inference Dashboard.

Endpoints:
  GET  /api/status        - system status + model info
  POST /api/predict       - predict from manual feature inputs
  GET  /api/test-predict  - predict from latest test-set sample
  GET  /api/metrics       - edge AI metrics from metrics_report.txt
  GET  /api/history       - full test-set actual vs predicted data
  GET  /static/<path>     - serve frontend files

Run:
    python app.py
Then open: http://localhost:5000
"""

import os
import sys
import time
import json
import base64
import io
import statistics
import warnings

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

import numpy as np
import joblib
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ── Path setup — add src/ so all pipeline modules are importable ────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(PROJECT_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from utils import (
    TFLITE_MODEL_PATH, SCALER_PATH, PROCESSED_DATA_PATH,
    RESULTS_DIR, FEATURE_COLS, TARGET_COLS,
    SEQ_LEN, N_FEATURES,
)

# =============================================================================
# FLASK APP SETUP
# =============================================================================

app = Flask(__name__, static_folder=os.path.join(PROJECT_ROOT, "ui"), static_url_path="/")
CORS(app)

# =============================================================================
# GLOBAL MODEL OBJECTS  (loaded once at startup)
# =============================================================================

print("[Boot] Loading TFLite interpreter...")
_interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
_interpreter.allocate_tensors()
_input_details  = _interpreter.get_input_details()
_output_details = _interpreter.get_output_details()
print(f"[Boot] Model loaded: {TFLITE_MODEL_PATH}")

print("[Boot] Loading scaler...")
_scaler = joblib.load(SCALER_PATH)
print("[Boot] Scaler loaded.")

print("[Boot] Loading processed data...")
_data   = np.load(PROCESSED_DATA_PATH)
_X_test = _data["X_test"]   # (N, 24, 6)
_y_test = _data["y_test"]   # (N, 3)
print(f"[Boot] Test set: X={_X_test.shape}, y={_y_test.shape}")

MODEL_SIZE_MB = os.path.getsize(TFLITE_MODEL_PATH) / (1024 * 1024)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

_TARGET_INDICES = [FEATURE_COLS.index(col) for col in TARGET_COLS]


def _predict_scaled(sample_24x6: np.ndarray) -> np.ndarray:
    """Run TFLite inference on a (24, 6) scaled input. Returns (3,) scaled output."""
    inp = sample_24x6[np.newaxis, :, :].astype(np.float32)
    _interpreter.set_tensor(_input_details[0]["index"], inp)
    _interpreter.invoke()
    out = _interpreter.get_tensor(_output_details[0]["index"])
    return out[0]   # shape (3,)


def _inverse_targets(y_scaled: np.ndarray) -> np.ndarray:
    """Inverse-transform a (N, 3) scaled array back to original Wh."""
    n = len(y_scaled)
    dummy = np.zeros((n, _scaler.n_features_in_), dtype=np.float32)
    for i, idx in enumerate(_TARGET_INDICES):
        dummy[:, idx] = y_scaled[:, i]
    inv = _scaler.inverse_transform(dummy)
    return inv[:, _TARGET_INDICES]


def _measure_latency(n_runs: int = 50) -> float:
    """Return median inference latency (ms) over n_runs."""
    sample = _X_test[0:1].astype(np.float32)
    # warm-up
    for _ in range(5):
        _interpreter.set_tensor(_input_details[0]["index"], sample)
        _interpreter.invoke()
    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _interpreter.set_tensor(_input_details[0]["index"], sample)
        _interpreter.invoke()
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)
    return statistics.median(latencies)


def _chart_png(y_true_orig, y_pred_orig, n_show=150) -> str:
    """Render an actual-vs-predicted chart and return as base64 PNG string."""
    zone_names  = ["Zone 1", "Zone 2", "Zone 3"]
    actual_cols = ["#60a5fa", "#34d399", "#f472b6"]
    pred_cols   = ["#f97316", "#a78bfa", "#fbbf24"]

    n = min(n_show, len(y_true_orig))
    x = np.arange(n)

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#94a3b8")
        ax.spines["bottom"].set_color("#334155")
        ax.spines["top"].set_color("#334155")
        ax.spines["left"].set_color("#334155")
        ax.spines["right"].set_color("#334155")

    for i, name in enumerate(zone_names):
        ax = axes[i]
        ax.plot(x, y_true_orig[:n, i], color=actual_cols[i], lw=1.8,
                label="Actual", alpha=0.9)
        ax.plot(x, y_pred_orig[:n, i], color=pred_cols[i], lw=1.8,
                label="Predicted", linestyle="--", alpha=0.85)
        mae  = float(np.mean(np.abs(y_true_orig[:, i] - y_pred_orig[:, i])))
        rmse = float(np.sqrt(np.mean((y_true_orig[:, i] - y_pred_orig[:, i])**2)))
        ax.set_title(
            f"{name}  |  MAE: {mae:,.0f} Wh  |  RMSE: {rmse:,.0f} Wh",
            color="#e2e8f0", fontsize=10, pad=6,
        )
        ax.set_ylabel("Power (Wh)", color="#94a3b8", fontsize=9)
        ax.grid(color="#334155", alpha=0.5, linewidth=0.6)
        ax.legend(loc="upper right", fontsize=8,
                  facecolor="#1e293b", edgecolor="#334155",
                  labelcolor="#e2e8f0")

    axes[-1].set_xlabel(f"Test Sample Index (first {n} shown)", color="#94a3b8", fontsize=9)
    fig.suptitle("Actual vs Predicted Power Consumption — TFLite Edge Model",
                 color="#f1f5f9", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# =============================================================================
# API ROUTES
# =============================================================================

@app.route("/")
def index():
    """Serve the main dashboard HTML."""
    return send_from_directory("ui", "index.html")


@app.route("/api/status")
def api_status():
    """Return system status and model info."""
    return jsonify({
        "status": "online",
        "model_path": TFLITE_MODEL_PATH,
        "model_size_mb": round(MODEL_SIZE_MB, 6),
        "n_test_samples": int(len(_X_test)),
        "input_shape": [SEQ_LEN, N_FEATURES],
        "output_zones": TARGET_COLS,
        "feature_cols": FEATURE_COLS,
    })


@app.route("/api/metrics")
def api_metrics():
    """Return edge AI metrics (latency measured live, size from file)."""
    latency_ms = _measure_latency(n_runs=50)
    return jsonify({
        "model_size_mb":    round(MODEL_SIZE_MB, 6),
        "inference_time_ms": round(latency_ms, 4),
        "n_test_samples":   int(len(_X_test)),
        "constraints": {
            "size_limit_mb":    50.0,
            "latency_limit_ms": 100.0,
            "size_pass":  MODEL_SIZE_MB    <= 50.0,
            "latency_pass": latency_ms    <= 100.0,
        },
    })


@app.route("/api/test-predict")
def api_test_predict():
    """
    Run inference on a specific test-set sample.
    Query param: ?idx=<int>  (default 0)
    """
    try:
        idx = int(request.args.get("idx", 0))
        idx = max(0, min(idx, len(_X_test) - 1))

        t0 = time.perf_counter()
        pred_scaled = _predict_scaled(_X_test[idx])
        latency_ms  = (time.perf_counter() - t0) * 1000

        # Inverse-transform both prediction and ground truth
        pred_orig   = _inverse_targets(pred_scaled[np.newaxis, :])[0]
        actual_orig = _inverse_targets(_y_test[idx:idx+1])[0]

        return jsonify({
            "sample_index":   idx,
            "latency_ms":     round(latency_ms, 4),
            "predicted": {
                "zone1": round(float(pred_orig[0]), 2),
                "zone2": round(float(pred_orig[1]), 2),
                "zone3": round(float(pred_orig[2]), 2),
            },
            "actual": {
                "zone1": round(float(actual_orig[0]), 2),
                "zone2": round(float(actual_orig[1]), 2),
                "zone3": round(float(actual_orig[2]), 2),
            },
            "error": {
                "zone1": round(float(actual_orig[0] - pred_orig[0]), 2),
                "zone2": round(float(actual_orig[1] - pred_orig[1]), 2),
                "zone3": round(float(actual_orig[2] - pred_orig[2]), 2),
            },
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Run inference on manually provided feature values.

    Expects JSON body:
    {
      "temperature": float,
      "humidity":    float,
      "wind_speed":  float,
      "zone1":       float,  (previous hour Zone1, Wh)
      "zone2":       float,
      "zone3":       float
    }

    The single row is broadcast to fill the 24-step look-back window,
    simulating a steady-state input for demonstration purposes.
    """
    try:
        body = request.get_json(force=True)
        temp     = float(body.get("temperature", 15.0))
        humidity = float(body.get("humidity",    60.0))
        wind     = float(body.get("wind_speed",  0.08))
        z1       = float(body.get("zone1",       30000.0))
        z2       = float(body.get("zone2",       20000.0))
        z3       = float(body.get("zone3",       18000.0))

        # Build a single raw feature row and scale it
        raw_row = np.array([[temp, humidity, wind, z1, z2, z3]], dtype=np.float64)
        scaled_row = _scaler.transform(raw_row)[0]

        # Broadcast: fill all 24 time steps with the same row
        # (steady-state approximation for manual inputs)
        seq = np.tile(scaled_row, (SEQ_LEN, 1)).astype(np.float32)  # (24, 6)

        t0 = time.perf_counter()
        pred_scaled = _predict_scaled(seq)
        latency_ms  = (time.perf_counter() - t0) * 1000

        pred_orig = _inverse_targets(pred_scaled[np.newaxis, :])[0]

        return jsonify({
            "latency_ms": round(latency_ms, 4),
            "inputs": {
                "temperature": temp,
                "humidity":    humidity,
                "wind_speed":  wind,
                "zone1_prev":  z1,
                "zone2_prev":  z2,
                "zone3_prev":  z3,
            },
            "predicted": {
                "zone1": round(float(pred_orig[0]), 2),
                "zone2": round(float(pred_orig[1]), 2),
                "zone3": round(float(pred_orig[2]), 2),
                "total": round(float(pred_orig.sum()), 2),
            },
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/history")
def api_history():
    """
    Return actual vs predicted values for the first N test samples,
    plus a base64-encoded PNG chart.
    Query param: ?n=<int> (default 200, max 500)
    """
    try:
        n = min(int(request.args.get("n", 200)), 500)

        # Run batch inference on first N samples
        preds_scaled = np.array([
            _predict_scaled(_X_test[i]) for i in range(n)
        ], dtype=np.float32)

        y_pred_orig = _inverse_targets(preds_scaled)
        y_true_orig = _inverse_targets(_y_test[:n])

        # Compute per-zone metrics
        zones = {}
        for i, tag in enumerate(["zone1", "zone2", "zone3"]):
            diff = y_true_orig[:, i] - y_pred_orig[:, i]
            zones[tag] = {
                "mae":  round(float(np.mean(np.abs(diff))), 2),
                "rmse": round(float(np.sqrt(np.mean(diff**2))), 2),
                "actual":    y_true_orig[:, i].tolist(),
                "predicted": y_pred_orig[:, i].tolist(),
            }

        chart_b64 = _chart_png(y_true_orig, y_pred_orig, n_show=n)

        return jsonify({
            "n_samples": n,
            "zones": zones,
            "chart_png": chart_b64,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  EDGE AI INFERENCE DASHBOARD")
    print("  Open: http://localhost:5000")
    print("=" * 60 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
