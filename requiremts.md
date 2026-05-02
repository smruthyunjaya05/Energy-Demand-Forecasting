# ⚡ Edge AI Project Specification

## Energy Demand Forecasting at Microgrid Level

---

## 👤 Student Details

* **Project ID:** 37
* **USN:** 1GA22AI040
* **Name:** S MRUTHYUNJAYA
* **Project Title:** Energy Demand Forecasting at Microgrid Level

---

## 📌 1. Project Overview

This project develops a **complete Edge AI system** for forecasting energy demand across a microgrid.

⚠️ The system must not only perform prediction, but also **explicitly demonstrate Edge AI characteristics**, including:

* On-device inference
* Low latency
* Small model footprint
* Efficient computation

---

## 🎯 2. Problem Statement

Design a system that:

* Predicts **power consumption for 3 zones**
* Runs fully **offline on a local device**
* Demonstrates **real-world Edge AI deployment behavior**

---

## ⚙️ 3. Enforced Constraints (MANDATORY)

* ✅ On-device inference only (no cloud APIs)
* ✅ Model size < 50 MB
* ✅ Latency < 100 ms
* ✅ Power efficiency scoring required

---

## 📊 4. Dataset

Tetouan City Power Consumption Dataset (SCADA-based, real-world data)

* 52,416 records
* 10-minute interval
* Multi-zone energy + weather data

---

## 🧠 5. Core Methodology

### Data Processing

* Convert datetime
* Resample to hourly
* Normalize

### Input

* Last 24 hours
* Features: Zone1, Zone2, Zone3, Temperature, Humidity, Wind

### Output

* Next hour prediction:
  (Zone1, Zone2, Zone3)

---

## 🤖 6. Model Design

Lightweight architecture:

* Flatten
* Dense (64)
* Dense (32)
* Dense (3)

Must be:

* Small
* Fast
* Edge-compatible

---

## 📦 7. Edge AI Implementation (CRITICAL SECTION)

⚠️ This section is **mandatory to prove Edge AI**

### 🔹 7.1 Model Optimization

* Convert model → TensorFlow Lite
* Apply:

  * Post-training quantization (recommended)

---

### 🔹 7.2 On-Device Inference

* Use TFLite Interpreter
* Run locally (no internet)

---

### 🔹 7.3 Edge Metrics to Measure

The system MUST measure and display:

#### 📏 Model Size

* File size of `.tflite` model

#### ⏱️ Latency

* Time taken per inference (ms)

#### 🧠 CPU Usage

* Measure system resource usage during inference

#### 🔋 Efficiency Indicator

* Combine:

  * latency
  * CPU usage
  * model size

---

### 🔹 7.4 Edge Benchmark Output (MANDATORY)

The system should print something like:

```plaintext
Model Size: 1.2 MB
Inference Time: 4.3 ms
CPU Usage: 12%
Status: Meets Edge AI Constraints ✅
```

---

### 🔹 7.5 Offline Validation

System must:

* Run without internet
* Demonstrate prediction using local model only

---

## ⚡ 8. Performance Requirements

| Metric     | Target   |
| ---------- | -------- |
| Model Size | < 50 MB  |
| Latency    | < 100 ms |
| Execution  | Offline  |
| Output     | 3 zones  |

---

## 📈 9. Evaluation

* MAE (Zone-wise)
* RMSE
* Latency
* Model size

---

## 📊 10. Visualization

* Actual vs Predicted graphs
* Optional: latency comparison chart

---

## 🧪 11. Advanced Edge Demonstration (IMPORTANT FOR MARKS)

At least ONE of the following must be shown:

### ✅ Option A: Quantization Comparison

* Normal model vs quantized model
* Show:

  * Size reduction
  * Speed improvement

---

### ✅ Option B: Latency Analysis

* Measure inference across multiple runs
* Show average latency

---

### ✅ Option C: Efficiency Reporting

* Combine:

  * latency
  * CPU usage
  * model size

---

## 🧰 12. Tech Stack

* Python
* TensorFlow / Keras
* TensorFlow Lite
* NumPy, Pandas, Matplotlib

---

## 📁 13. Project Structure

```plaintext
project/
│
├── data/
├── preprocessing.py
├── train_model.py
├── convert_tflite.py
├── inference.py
├── edge_metrics.py   ← IMPORTANT
├── model/
│   ├── model.h5
│   └── model.tflite
├── results/
└── README.md
```

---

## 📦 14. Deliverables

* ✔ Trained model
* ✔ TFLite model
* ✔ Edge metrics script
* ✔ Graphs
* ✔ Report

---

## 🎤 15. Viva Explanation (STRONG ANSWER)

“This project not only performs energy forecasting but also demonstrates Edge AI principles by deploying a lightweight model locally, measuring latency, model size, and computational efficiency, ensuring real-time performance without cloud dependency.”

---

## 🚀 Final Outcome

A **complete Edge AI system** that:

* Predicts multi-zone energy demand
* Runs fully offline
* Meets real-world deployment constraints
* Demonstrates measurable edge performance

---
