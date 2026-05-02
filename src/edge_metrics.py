"""
edge_metrics.py - Measure and report Edge AI performance constraints.

Metrics measured:
  - Model Size (MB)          - from file size of the .tflite binary
  - Inference Time (ms)      - median of 100 inference runs
  - CPU Usage (%)            - measured during inference burst using psutil

Edge AI Constraints (from spec):
  - Model Size  < 50 MB  (target < 5 MB)
  - Inference   < 100 ms
  - Runs fully offline (no cloud APIs)

Output format:
  ------------------------------------------------------------
  Model Size     : X.XX MB
  Inference Time : X.XX ms
  CPU Usage      : X.X %
  Status         : Meets Edge AI Constraints [PASS]
  ------------------------------------------------------------

Run standalone:
    python edge_metrics.py
"""

import os
import time
import statistics
import numpy as np
import psutil
import tensorflow as tf

from utils import (
    TFLITE_MODEL_PATH, PROCESSED_DATA_PATH, RESULTS_DIR,
    SEQ_LEN, N_FEATURES,
    ensure_dirs, section,
)

# --- Thresholds --------------------------------------------------------------
MAX_SIZE_MB     = 50.0    # Hard limit from spec
IDEAL_SIZE_MB   = 5.0     # Ideal target from spec
MAX_LATENCY_MS  = 100.0   # Hard limit from spec
N_WARMUP_RUNS   = 5       # Warm-up passes (not timed)
N_TIMING_RUNS   = 100     # Passes used for median latency


# =============================================================================
# 1. MODEL SIZE
# =============================================================================

def measure_model_size(tflite_path: str = TFLITE_MODEL_PATH) -> float:
    """Return the .tflite file size in megabytes."""
    size_bytes = os.path.getsize(tflite_path)
    size_mb    = size_bytes / (1024 * 1024)
    return size_mb


# =============================================================================
# 2. INFERENCE TIME
# =============================================================================

def measure_inference_time(interpreter, input_details, output_details,
                           sample_input: np.ndarray) -> float:
    """
    Run N_WARMUP_RUNS warm-up passes then N_TIMING_RUNS timed passes.
    Returns the median inference latency in milliseconds.
    """
    # Warm-up (JIT/cache warm-up - not counted)
    for _ in range(N_WARMUP_RUNS):
        interpreter.set_tensor(input_details[0]["index"], sample_input)
        interpreter.invoke()

    # Timed runs
    latencies = []
    for _ in range(N_TIMING_RUNS):
        t0 = time.perf_counter()
        interpreter.set_tensor(input_details[0]["index"], sample_input)
        interpreter.invoke()
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)   # Convert to ms

    return statistics.median(latencies)


# =============================================================================
# 3. CPU USAGE
# =============================================================================

def measure_cpu_usage(interpreter, input_details, output_details,
                      sample_input: np.ndarray) -> float:
    """
    Measure CPU usage (%) during a burst of inference calls.
    Uses psutil.cpu_percent() with an interval that spans the burst.
    """
    # Prime psutil measurement window
    psutil.cpu_percent(interval=None)

    # Run a short burst of inferences while measuring CPU
    N_BURST = 20
    for _ in range(N_BURST):
        interpreter.set_tensor(input_details[0]["index"], sample_input)
        interpreter.invoke()

    # Capture CPU % since the last call
    cpu = psutil.cpu_percent(interval=0.1)
    return cpu


# =============================================================================
# FULL METRICS REPORT
# =============================================================================

def run_edge_metrics() -> dict:
    """
    Load the TFLite model, run all measurements, print a formatted report,
    and save results to results/metrics_report.txt.

    Returns:
        dict with keys: model_size_mb, inference_time_ms, cpu_usage_pct, passed
    """
    ensure_dirs()

    section("Edge AI Metrics Evaluation")

    # Load TFLite interpreter
    print("  Loading TFLite interpreter...")
    interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()
    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Prepare a representative sample input
    # Use real test data if available; otherwise use zeros
    if os.path.exists(PROCESSED_DATA_PATH):
        data = np.load(PROCESSED_DATA_PATH)
        sample = data["X_test"][0:1].astype(np.float32)   # shape (1, 24, 6)
    else:
        sample = np.zeros((1, SEQ_LEN, N_FEATURES), dtype=np.float32)
        print("  WARNING: No processed data found - using zero input for metrics")

    # Measure metrics
    model_size_mb      = measure_model_size()
    inference_time_ms  = measure_inference_time(interpreter, input_details, output_details, sample)
    cpu_usage_pct      = measure_cpu_usage(interpreter, input_details, output_details, sample)

    # Evaluate constraints
    size_ok    = model_size_mb    <= MAX_SIZE_MB
    latency_ok = inference_time_ms <= MAX_LATENCY_MS
    all_ok     = size_ok and latency_ok

    size_verdict    = "[PASS]" if size_ok    else "[FAIL]"
    latency_verdict = "[PASS]" if latency_ok else "[FAIL]"
    status_text     = "Meets Edge AI Constraints" if all_ok else "Does NOT meet Edge AI Constraints"
    status_verdict  = "[PASS]" if all_ok else "[FAIL]"

    # Print formatted report
    bar = "-" * 60
    report_lines = [
        bar,
        "  EDGE AI PERFORMANCE METRICS",
        bar,
        f"  Model Size       : {model_size_mb:.4f} MB",
        f"  Inference Time   : {inference_time_ms:.3f} ms  (median of {N_TIMING_RUNS} runs)",
        f"  CPU Usage        : {cpu_usage_pct:.1f} %",
        bar,
        "  Constraints:",
        f"    Model Size  < {MAX_SIZE_MB} MB   -> {size_verdict}  ({model_size_mb:.4f} MB)",
        f"    Latency     < {MAX_LATENCY_MS} ms  -> {latency_verdict}  ({inference_time_ms:.3f} ms)",
        bar,
        f"  Status : {status_text} {status_verdict}",
        bar,
    ]

    for line in report_lines:
        print(line)

    # Save report to file
    report_path = os.path.join(RESULTS_DIR, "metrics_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        f.write("\n")
    print(f"\n  Report saved -> {report_path}")

    return {
        "model_size_mb"     : model_size_mb,
        "inference_time_ms" : inference_time_ms,
        "cpu_usage_pct"     : cpu_usage_pct,
        "passed"            : all_ok,
    }


# =============================================================================

if __name__ == "__main__":
    run_edge_metrics()
