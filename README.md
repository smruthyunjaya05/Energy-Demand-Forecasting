# Edge AI — Energy Demand Forecasting

> **Predict next-hour power consumption for a three-zone microgrid using a TFLite edge model — fully offline, < 50 KB, < 1 ms latency.**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow Lite](https://img.shields.io/badge/TFLite-2.19-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite)
[![Flask](https://img.shields.io/badge/Flask-3.x-000000?style=flat&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)
[![Edge AI](https://img.shields.io/badge/Edge%20AI-Model%200.0148%20MB-blueviolet?style=flat)](#edge-ai-metrics)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [Dataset](#dataset)
4. [Model Design](#model-design)
5. [Edge AI Metrics](#edge-ai-metrics)
6. [Project Structure](#project-structure)
7. [Pipeline Flow](#pipeline-flow)
8. [Dashboard](#dashboard)
9. [Screenshots](#screenshots)
10. [Quick Start](#quick-start)
11. [API Reference](#api-reference)
12. [Results](#results)
13. [Tech Stack](#tech-stack)

---

## Project Overview

This project implements a **complete end-to-end Edge AI system** for energy demand forecasting at the microgrid level. Using the **Tetouan Power Consumption dataset** (Morocco, 2017), it trains a lightweight dense neural network, converts it to **TensorFlow Lite**, and deploys it with a full-stack web inference dashboard — all **100% offline**.

### Key Highlights

| Feature | Value |
|---------|-------|
| Dataset | Tetouan Power Consumption (~52k rows, 10-min intervals) |
| Resampled | Hourly (~8,736 rows) |
| Look-back window | 24 hours |
| Prediction horizon | Next 1 hour |
| Targets | Zone 1, Zone 2, Zone 3 power (Wh) |
| Model type | Lightweight Dense Network (Flatten → 64 → 32 → 3) |
| Deployment format | TensorFlow Lite (.tflite) |
| Model size | **0.0148 MB** (15 KB!) |
| Inference latency | **0.009 ms** (median) |
| Offline | ✅ 100% on-device, no cloud APIs |

---

## System Architecture

```mermaid
graph TB
    subgraph DATA["📊 Data Layer"]
        A[("powerconsumption.csv<br/>52,417 rows · 10-min")]
        B["preprocessing.py<br/>Resample → Hourly<br/>MinMaxScaler<br/>Sequences (24,6)→(3,)"]
        A --> B
    end

    subgraph ML["🧠 ML Pipeline"]
        C["train_model.py<br/>Dense(64)→Dense(32)→Dense(3)<br/>Loss: MSE | Metric: MAE"]
        D["convert_tflite.py<br/>Dynamic-Range Quantization<br/>Keras → .tflite"]
        B --> C --> D
    end

    subgraph EDGE["⚡ Edge Deployment"]
        E["energy_model.tflite<br/>15 KB · 0.009ms latency"]
        F["edge_metrics.py<br/>Size · Latency · CPU"]
        D --> E --> F
    end

    subgraph EVAL["📈 Evaluation"]
        G["inference.py<br/>TFLite Interpreter<br/>MAE · RMSE per Zone"]
        E --> G
    end

    subgraph WEB["🌐 Web Dashboard"]
        H["app.py<br/>Flask REST API"]
        I["ui/index.html<br/>Live Prediction<br/>Test Inspector<br/>History Chart"]
        E --> H --> I
    end

    style DATA fill:#1e3a5f,stroke:#60a5fa,color:#e2e8f0
    style ML fill:#1a3a2a,stroke:#34d399,color:#e2e8f0
    style EDGE fill:#2d1b4e,stroke:#a78bfa,color:#e2e8f0
    style EVAL fill:#3a2a1a,stroke:#fb923c,color:#e2e8f0
    style WEB fill:#1a2a3a,stroke:#f472b6,color:#e2e8f0
```

---

## Dataset

**Source:** [Tetouan City Power Consumption](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city) — UCI ML Repository

| Column | Description |
|--------|-------------|
| Datetime | 10-minute timestamp (Jan–Nov 2017) |
| Temperature | Ambient temperature (°C) |
| Humidity | Relative humidity (%) |
| WindSpeed | Wind speed (m/s) |
| PowerConsumption_Zone1 | Zone 1 load (Wh) |
| PowerConsumption_Zone2 | Zone 2 load (Wh) |
| PowerConsumption_Zone3 | Zone 3 load (Wh) |

### Preprocessing Pipeline

```mermaid
flowchart LR
    A["Raw CSV<br/>52,417 rows<br/>10-min"] -->|"parse Datetime"| B["DatetimeIndex"]
    B -->|"resample('h').mean()"| C["Hourly<br/>8,736 rows"]
    C -->|"interpolate + dropna"| D["Clean Data"]
    D -->|"select 6 features"| E["Feature Matrix<br/>(8736, 6)"]
    E -->|"MinMaxScaler<br/>fit on train only"| F["Normalized<br/>(8736, 6)"]
    F -->|"sliding window<br/>seq_len=24"| G["Sequences<br/>X:(8712,24,6)<br/>y:(8712,3)"]
    G -->|"80/20 split<br/>no shuffle"| H["Train: 6,969<br/>Test:  1,743"]

    style A fill:#1e293b,stroke:#475569
    style H fill:#1e3a5f,stroke:#60a5fa
```

---

## Model Design

### Architecture

```mermaid
graph LR
    I["Input<br/>(24, 6)"] --> F["Flatten<br/>→ 144"]
    F --> D1["Dense 64<br/>ReLU"]
    D1 --> D2["Dense 32<br/>ReLU"]
    D2 --> O["Dense 3<br/>Linear Output<br/>[Z1, Z2, Z3]"]

    style I fill:#1e3a5f,stroke:#60a5fa,color:#e2e8f0
    style O fill:#1a3a2a,stroke:#34d399,color:#e2e8f0
```

| Layer | Units | Parameters |
|-------|-------|-----------|
| Input | (24, 6) | — |
| Flatten | 144 | 0 |
| Dense + ReLU | 64 | 9,280 |
| Dense + ReLU | 32 | 2,080 |
| Dense (linear) | 3 | 99 |
| **Total** | — | **11,459** |

### Training Config

| Setting | Value |
|---------|-------|
| Loss | Mean Squared Error (MSE) |
| Metrics | Mean Absolute Error (MAE) |
| Optimizer | Adam |
| Epochs | 50 (with early stopping) |
| Batch Size | 32 |
| Early Stopping Patience | 10 |
| LR Scheduler | ReduceLROnPlateau (factor=0.5) |

---

## Edge AI Metrics

```mermaid
xychart-beta
    title "Edge AI Constraint Check"
    x-axis ["Model Size (MB)", "Latency (ms)", "Size Limit (MB)", "Latency Limit (ms)"]
    y-axis "Value" 0 --> 100
    bar [0.0148, 0.009, 50, 100]
```

| Metric | Measured | Limit | Status |
|--------|----------|-------|--------|
| **Model Size** | 0.0148 MB | < 50 MB | ✅ PASS |
| **Inference Time** | 0.009 ms | < 100 ms | ✅ PASS |
| **CPU Usage** | ~7% | — | ✅ Low |
| **Offline** | 100% | Required | ✅ PASS |
| **Format** | TFLite | TFLite | ✅ PASS |

> The TFLite model with dynamic-range quantization shrank from **161 KB** (Keras) to **15 KB** — a **10× size reduction** while maintaining accuracy.

---

## Project Structure

```
Energy-Demand-Forecasting/
│
├── README.md                    # Project documentation with mermaid diagrams
├── LICENSE                      # MIT License
├── .gitignore                   # Ignores model binaries, results, pycache
├── requirements.txt             # Python dependencies
│
├── run_pipeline.py              # Entry point — runs all 5 pipeline stages
├── app.py                       # Entry point — starts Flask inference dashboard
│
├── data/                        # Dataset directory
│   └── powerconsumption.csv     # Tetouan Power Consumption (52,417 rows, 10-min)
│
├── src/                         # All pipeline source modules
│   ├── __init__.py
│   ├── utils.py                 # Shared paths, constants, helpers
│   ├── preprocessing.py         # Load → resample → normalize → sequences
│   ├── train_model.py           # Model architecture and training
│   ├── convert_tflite.py        # Keras → TFLite conversion + quantization
│   ├── inference.py             # TFLite inference + evaluation + plots
│   └── edge_metrics.py          # Edge AI constraint checker
│
├── ui/                          # Web dashboard frontend
│   ├── index.html               # Dashboard HTML
│   ├── style.css                # Dark glassmorphism theme
│   └── app.js                   # Interactive JavaScript + Chart.js
│
├── model/                       # Generated model artifacts (git-ignored)
│   ├── energy_model.keras       # Trained Keras model (161 KB)
│   ├── energy_model.tflite      # TFLite model with quantization (15 KB)
│   ├── scaler.pkl               # Fitted MinMaxScaler
│   └── processed_data.npz      # Preprocessed train/test arrays
│
├── results/                     # Generated outputs (git-ignored)
│   ├── actual_vs_predicted.png  # Zone 1/2/3 comparison plots
│   ├── training_history.png     # Loss + MAE learning curves
│   └── metrics_report.txt       # Edge AI + evaluation metrics
│
└── docs/                        # Documentation assets
    ├── original_spec.md         # Original project specification
    └── screenshots/             # Dashboard screenshots for README
        ├── 01_dashboard_overview.png
        ├── 02_live_prediction.png
        ├── 03_test_inspector.png
        ├── 04_actual_vs_predicted.png
        └── 05_training_history.png
```

---

## Pipeline Flow

```mermaid
sequenceDiagram
    participant U as User
    participant P as preprocessing.py
    participant T as train_model.py
    participant C as convert_tflite.py
    participant I as inference.py
    participant E as edge_metrics.py

    U->>P: python run_pipeline.py
    P->>P: Load CSV → Resample → Normalize → Sequences
    P-->>T: X_train, X_test, y_train, y_test (NPZ)
    T->>T: Build Dense model → Fit 50 epochs
    T-->>C: energy_model.keras
    C->>C: TFLiteConverter + Optimize.DEFAULT
    C-->>I: energy_model.tflite (15 KB)
    I->>I: Run batch inference on test set
    I-->>U: actual_vs_predicted.png + metrics
    E->>E: Measure size, latency, CPU
    E-->>U: metrics_report.txt → ALL PASS ✅
```

---

## Dashboard

The project includes a full-stack **Flask + vanilla JS** web dashboard for interactive inference.

### Architecture

```mermaid
graph LR
    subgraph Browser["🌐 Browser (ui/)"]
        HTML["index.html"] --> CSS["style.css<br/>Dark Glassmorphism"]
        HTML --> JS["app.js<br/>Chart.js · Fetch API"]
    end

    subgraph Server["🖥️ Flask Server (app.py)"]
        R1["/api/status<br/>GET"]
        R2["/api/metrics<br/>GET — live latency"]
        R3["/api/predict<br/>POST — manual inputs"]
        R4["/api/test-predict<br/>GET — test sample"]
        R5["/api/history<br/>GET — batch chart"]
    end

    subgraph Model["⚡ Edge Model"]
        TF["TFLite Interpreter<br/>energy_model.tflite"]
        SC["MinMaxScaler<br/>scaler.pkl"]
    end

    JS -->|HTTP| R1
    JS -->|HTTP| R2
    JS -->|HTTP| R3
    JS -->|HTTP| R4
    JS -->|HTTP| R5
    R3 --> TF
    R4 --> TF
    R5 --> TF
    TF --> SC

    style Browser fill:#1e293b,stroke:#60a5fa,color:#e2e8f0
    style Server fill:#1a3a2a,stroke:#34d399,color:#e2e8f0
    style Model fill:#2d1b4e,stroke:#a78bfa,color:#e2e8f0
```

### Dashboard Features

| Panel | Description |
|-------|-------------|
| 🎛 KPI Cards | Live model size, latency, test count, constraint status |
| 🎛 Live Prediction | Enter sensor readings → instant next-hour Zone 1/2/3 forecast |
| 🔬 Test Inspector | Evaluate any test sample (0–1742); actual vs predicted table + bar chart |
| 📈 History Chart | Matplotlib actual-vs-predicted over 100–500 samples (base64 PNG) |
| 🛡 Scorecard | Edge AI constraint evaluation with PASS/FAIL badges |

---

## Screenshots

### Dashboard Overview
![Dashboard Overview](docs/screenshots/01_dashboard_overview.png)

### Live Prediction
![Live Prediction](docs/screenshots/02_live_prediction.png)

### Test Sample Inspector
![Test Inspector](docs/screenshots/03_test_inspector.png)

### Actual vs Predicted (Test Set)
![Actual vs Predicted](docs/screenshots/04_actual_vs_predicted.png)

### Training History
![Training History](docs/screenshots/05_training_history.png)

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/smruthyunjaya05/Energy-Demand-Forecasting.git
cd Energy-Demand-Forecasting
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Full Pipeline

```bash
python run_pipeline.py
```

This runs all 5 stages in sequence:
1. **Preprocessing** — load, resample, normalize, create sequences
2. **Training** — build and train the dense model (50 epochs)
3. **Conversion** — convert Keras → TFLite with quantization
4. **Inference** — evaluate on test set, generate plots
5. **Edge Metrics** — verify all constraints

Expected output:
```
============================================================
  PIPELINE COMPLETE -- SUMMARY
============================================================
  Total runtime        : ~43 s

  Model Performance (Test Set):
    Zone 1  MAE  :   1,165.77 Wh
    Zone 2  MAE  :   1,288.10 Wh
    Zone 3  MAE  :   1,155.05 Wh

  Edge AI Constraints:
    Model Size     : 0.0148 MB   [PASS]
    Inference Time : 0.011 ms    [PASS]
    Status         : PASS -- Meets Edge AI Constraints
============================================================
```

### 4. Launch the Inference Dashboard

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

### Run Individual Stages

```bash
python preprocessing.py   # Step 1 — Data pipeline
python train_model.py     # Step 2 — Train model
python convert_tflite.py  # Step 3 — TFLite conversion
python inference.py       # Step 4 — Evaluate + plots
python edge_metrics.py    # Step 5 — Edge constraints
```

---

## API Reference

Base URL: `http://localhost:5000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/status` | System status, model info |
| `GET` | `/api/metrics` | Live edge AI metrics |
| `POST` | `/api/predict` | Predict from manual inputs |
| `GET` | `/api/test-predict?idx=N` | Predict test sample N |
| `GET` | `/api/history?n=200` | Batch inference + chart PNG |

### POST /api/predict — Request Body

```json
{
  "temperature": 25.0,
  "humidity":    55.0,
  "wind_speed":  2.5,
  "zone1":       35000,
  "zone2":       22000,
  "zone3":       19000
}
```

### POST /api/predict — Response

```json
{
  "latency_ms": 0.142,
  "inputs": { "temperature": 25.0, "..." : "..." },
  "predicted": {
    "zone1": 35416.5,
    "zone2": 22183.2,
    "zone3": 19027.8,
    "total": 76627.5
  }
}
```

---

## Results

### Model Performance (Test Set — 1,743 samples)

| Zone | MAE (Wh) | RMSE (Wh) |
|------|----------|-----------|
| Zone 1 | 1,165.77 | 1,502.49 |
| Zone 2 | 1,288.10 | 1,698.86 |
| Zone 3 | 1,155.05 | 1,515.76 |

> MAE of ~1.2 kWh on a signal range of 10–45 kWh represents approximately **3–4% relative error**.

### Edge AI Constraint Summary

```
------------------------------------------------------------
  EDGE AI PERFORMANCE METRICS
------------------------------------------------------------
  Model Size       : 0.0148 MB
  Inference Time   : 0.011 ms  (median of 100 runs)
  CPU Usage        : 7.1 %
------------------------------------------------------------
  Model Size  < 50.0 MB   -> [PASS]  (0.0148 MB)
  Latency     < 100.0 ms  -> [PASS]  (0.011 ms)
------------------------------------------------------------
  Status : Meets Edge AI Constraints [PASS]
------------------------------------------------------------
```

---

## Tech Stack

| Category | Technology |
|----------|-----------|
| Language | Python 3.10 |
| ML Framework | TensorFlow 2.19 / Keras 3 |
| Edge Runtime | TensorFlow Lite |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Visualization | Matplotlib |
| Web Backend | Flask + Flask-CORS |
| Web Frontend | Vanilla HTML/CSS/JS + Chart.js |
| Serialization | joblib (scaler), NPZ (data) |
| System Metrics | psutil |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Author

**Mruthyunjaya S**  
GitHub: [@smruthyunjaya05](https://github.com/smruthyunjaya05)

---

*Built with ⚡ Edge AI — tiny model, real-time inference, zero cloud dependency.*
