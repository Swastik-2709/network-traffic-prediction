# Network Traffic Prediction

A machine learning project for forecasting network traffic volume using time-series analysis. Built for data analytics coursework — covers EDA, feature engineering, classical ML, and deep learning (LSTM).

## Project Overview

**Goal:** Predict future network byte volume (`bytes_total`) based on historical traffic patterns, protocol mix, and time-based features.

**Models implemented:**
| Model | Type | Use case |
|-------|------|----------|
| Naive persistence | Baseline | Benchmark — predict last observed value |
| Ridge Regression | Linear ML | Fast, interpretable |
| Random Forest | Ensemble ML | Handles non-linear patterns |
| Gradient Boosting | Ensemble ML | Strong tabular performance |
| LSTM | Deep learning | Sequential temporal dependencies |

## Project Structure

```
network-traffic-prediction/
├── config/config.yaml       # Hyperparameters and paths
├── data/                    # Generated traffic CSV (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb         # Exploratory data analysis
│   └── 02_model_comparison.ipynb
├── src/
│   ├── data_generator.py    # Synthetic traffic data
│   ├── preprocessing.py     # Feature engineering
│   ├── train.py             # Full training pipeline
│   ├── evaluate.py          # Metrics and plots
│   └── models/              # Baseline, ML, LSTM
├── models/                  # Saved trained models
├── outputs/                 # Metrics JSON and prediction plots
└── requirements.txt
```

## Quick Start

### 1. Create virtual environment

```bash
cd Projects/network-traffic-prediction
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train all models

```bash
python -m src.train
```

This will:
- Generate 10,000 rows of synthetic 5-minute interval traffic data
- Engineer lag and rolling features
- Train baseline, Ridge, Random Forest, Gradient Boosting, and LSTM
- Save models to `models/` and comparison plots to `outputs/figures/`

### 4. Explore in Jupyter

```bash
jupyter notebook notebooks/
```

## Metrics

Models are evaluated with:
- **RMSE** — Root Mean Squared Error (lower is better)
- **MAE** — Mean Absolute Error
- **R²** — Coefficient of determination
- **MAPE** — Mean Absolute Percentage Error

Results are saved to `outputs/metrics.json` after training.

## Using Your Own Data

Replace `data/network_traffic.csv` with your dataset. Required columns:

| Column | Description |
|--------|-------------|
| `timestamp` | Datetime of observation |
| `bytes_total` | Total bytes transferred (target) |
| `bytes_in`, `bytes_out` | Directional byte counts |
| `packets_total`, `packets_in`, `packets_out` | Packet counts |
| `tcp_ratio`, `udp_ratio`, `icmp_ratio` | Protocol distribution |
| `active_connections` | Concurrent connections |
| `hour`, `day_of_week`, `is_weekend` | Time features |

Update `config/config.yaml` if your target column or paths differ.

## Real-World Datasets

For coursework extensions, consider these public datasets:
- **CAIDA** — Internet traffic traces
- **UNSW-NB15** — Network intrusion (can extract volume features)
- **CICIDS2017** — Flow-level network data

## License

MIT — free for academic and personal use.
