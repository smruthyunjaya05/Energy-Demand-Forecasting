"""
run_pipeline.py -- Single entry-point to execute the complete Edge AI pipeline.

Execution order:
  1. src/preprocessing.py  -- load, resample, normalize, create sequences
  2. src/train_model.py    -- build and train the dense model
  3. src/convert_tflite.py -- convert to TFLite with quantization
  4. src/inference.py      -- run TFLite inference, compute metrics, plot results
  5. src/edge_metrics.py   -- measure and report Edge AI constraints

Usage:
    python run_pipeline.py
"""

import sys
import io
import time
import os

# ── Add src/ to path so all pipeline modules are importable ──────────────────
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# Force UTF-8 output (Windows compatibility)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Import TensorFlow early to avoid Windows DLL init issues on first import
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

from utils import section


def main():
    overall_start = time.time()

    print("\n" + "=" * 60)
    print("  EDGE AI ENERGY DEMAND FORECASTING -- FULL PIPELINE")
    print("  Tetouan Power Consumption Dataset")
    print("=" * 60)

    # Step 1: Preprocessing
    section("STAGE 1 / 5 -- PREPROCESSING")
    from preprocessing import run_preprocessing
    X_train, X_test, y_train, y_test, scaler = run_preprocessing()

    # Step 2: Training
    section("STAGE 2 / 5 -- MODEL TRAINING")
    from train_model import run_training
    model = run_training()

    # Step 3: TFLite Conversion
    section("STAGE 3 / 5 -- TFLITE CONVERSION")
    from convert_tflite import run_conversion
    size_mb = run_conversion()

    # Step 4: Inference & Evaluation
    section("STAGE 4 / 5 -- INFERENCE & EVALUATION")
    from inference import run_inference_pipeline
    eval_metrics = run_inference_pipeline()

    # Step 5: Edge AI Metrics
    section("STAGE 5 / 5 -- EDGE AI METRICS")
    from edge_metrics import run_edge_metrics
    edge_results = run_edge_metrics()

    # Summary
    elapsed = time.time() - overall_start
    bar = "=" * 60

    print(f"\n{bar}")
    print("  PIPELINE COMPLETE -- SUMMARY")
    print(bar)
    print(f"  Total runtime        : {elapsed:.1f} s")
    print()
    print("  Model Performance (Test Set):")
    print(f"    Zone 1  MAE  : {eval_metrics['mae_z1']:>10.2f} Wh")
    print(f"    Zone 2  MAE  : {eval_metrics['mae_z2']:>10.2f} Wh")
    print(f"    Zone 3  MAE  : {eval_metrics['mae_z3']:>10.2f} Wh")
    print(f"    Zone 1  RMSE : {eval_metrics['rmse_z1']:>10.2f} Wh")
    print(f"    Zone 2  RMSE : {eval_metrics['rmse_z2']:>10.2f} Wh")
    print(f"    Zone 3  RMSE : {eval_metrics['rmse_z3']:>10.2f} Wh")
    print()
    print("  Edge AI Constraints:")
    print(f"    Model Size     : {edge_results['model_size_mb']:.4f} MB")
    print(f"    Inference Time : {edge_results['inference_time_ms']:.3f} ms")
    print(f"    CPU Usage      : {edge_results['cpu_usage_pct']:.1f} %")

    if edge_results["passed"]:
        status = "PASS -- Meets Edge AI Constraints"
    else:
        status = "FAIL -- Does NOT meet constraints"
    print(f"    Status         : {status}")

    print()
    print("  Output Files:")
    print("    model/energy_model.keras")
    print("    model/energy_model.tflite")
    print("    model/scaler.pkl")
    print("    results/training_history.png")
    print("    results/actual_vs_predicted.png")
    print("    results/metrics_report.txt")
    print(bar)

    sys.exit(0 if edge_results["passed"] else 1)


if __name__ == "__main__":
    main()
