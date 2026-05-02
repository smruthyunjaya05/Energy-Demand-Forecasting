"""
convert_tflite.py — Convert the trained Keras model to TensorFlow Lite format.

Conversion steps:
  1. Load the saved Keras model from model/energy_model.keras.
  2. Create a TFLiteConverter from the Keras model.
  3. Apply DEFAULT optimizations (dynamic-range quantization) to reduce size.
  4. Convert and write the .tflite file.
  5. Report the resulting model size in MB.

Edge AI Size Target: < 50 MB (ideally < 5 MB)

Run standalone:
    python convert_tflite.py
"""

import os
import tensorflow as tf

from utils import (
    KERAS_MODEL_PATH, TFLITE_MODEL_PATH,
    ensure_dirs, section,
)


# ──────────────────────────────────────────────────────────────────────────────
# CONVERSION
# ──────────────────────────────────────────────────────────────────────────────

def convert_to_tflite(keras_path: str = KERAS_MODEL_PATH,
                      tflite_path: str = TFLITE_MODEL_PATH) -> float:
    """
    Convert a saved Keras model to TFLite with dynamic-range quantization.

    Returns:
        model_size_mb (float): Size of the .tflite file in megabytes.
    """
    ensure_dirs()

    # Step 1 — Load the trained Keras model
    section("Step 1 — Loading Keras Model")
    model = tf.keras.models.load_model(keras_path)
    print(f"  Loaded : {keras_path}")
    model.summary()

    # Step 2 — Create TFLite converter
    section("Step 2 — Creating TFLite Converter")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Step 3 — Apply default optimizations (dynamic-range quantization)
    #          This shrinks the model size by ~4× with minimal accuracy loss.
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    print("  Optimization : tf.lite.Optimize.DEFAULT (dynamic-range quantization)")

    # Step 4 — Run conversion
    section("Step 3 — Converting to TFLite")
    tflite_model = converter.convert()
    print("  Conversion complete.")

    # Step 5 — Write the .tflite binary to disk
    os.makedirs(os.path.dirname(tflite_path), exist_ok=True)
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    # Report model size
    model_size_mb = os.path.getsize(tflite_path) / (1024 * 1024)
    section("Conversion Results")
    print(f"  TFLite model saved : {tflite_path}")
    print(f"  Model size         : {model_size_mb:.4f} MB")

    # Validate against Edge AI constraint
    max_size_mb = 50.0
    ideal_size_mb = 5.0
    if model_size_mb <= ideal_size_mb:
        print(f"  Size check         : ✅ {model_size_mb:.4f} MB < {ideal_size_mb} MB (ideal target met)")
    elif model_size_mb <= max_size_mb:
        print(f"  Size check         : ✅ {model_size_mb:.4f} MB < {max_size_mb} MB (constraint met)")
    else:
        print(f"  Size check         : ❌ {model_size_mb:.4f} MB exceeds {max_size_mb} MB limit!")

    return model_size_mb


# ──────────────────────────────────────────────────────────────────────────────
# VERIFY TFLITE MODEL (SANITY CHECK)
# ──────────────────────────────────────────────────────────────────────────────

def verify_tflite(tflite_path: str = TFLITE_MODEL_PATH):
    """
    Load the converted .tflite model and run a single dummy inference
    to verify it is functional before running full edge_metrics.
    """
    import numpy as np
    from utils import SEQ_LEN, N_FEATURES

    section("Verifying TFLite Model (Dummy Inference)")
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Create a dummy input matching the expected shape (1, 24, 6)
    dummy_input = np.random.rand(1, SEQ_LEN, N_FEATURES).astype(np.float32)
    interpreter.set_tensor(input_details[0]["index"], dummy_input)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])
    print(f"  Input  shape : {dummy_input.shape}")
    print(f"  Output shape : {output.shape}")
    print(f"  Dummy output : {output[0]}")
    print("  Verification : ✅ TFLite model runs successfully")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def run_conversion():
    """Execute conversion and verification."""
    size_mb = convert_to_tflite()
    verify_tflite()
    return size_mb


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_conversion()
