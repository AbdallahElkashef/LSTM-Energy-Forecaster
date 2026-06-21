# Deep Sequence Modeling for Time-Series Forecasting

**Author:** Abdallah Amr Elkashef  
**Institution:** Assiut University  

## Project Overview
A PyTorch-based Long Short-Term Memory (LSTM) architecture engineered to forecast continuous, highly volatile time-series data. This repository establishes a verified baseline sequence model, rigorously separating CPU-heavy data engineering from GPU-accelerated deep learning to ensure production-ready inference scalability.

## Repository Architecture

```text
Time-Series-LSTM-Baseline/
├── data/
│   ├── raw/                              # Untouched Kaggle dataset (Auto-downloaded)
│   └── processed/
│       └── preprocessing_pipeline.pkl    # Frozen Decryption Chain (Scaler, PT, Anchor)
├── models/
│   └── lstm_baseline.pth                 # Frozen PyTorch weights (State Dict)
├── notebooks/
│   ├── 01_data_preprocessing.ipynb       # CPU Math: Cleaning, transformations, and freezing
│   └── 02_lstm_model_training.ipynb      # GPU Math: Thawing, windowing, and training
├── .gitignore                            
├── requirements.txt                      
└── README.md
```

> **Note:** Datasets and model weights are intentionally `.gitignored` to adhere to version control best practices.

## Pipeline Methodology
To ensure zero data leakage and maintain mathematical integrity between training and inference, this project utilizes a strict two-stage execution pipeline:

### 1. Data Engineering & The Decryption Chain
* **Automated Ingestion:** Smart-fallback logic dynamically pulls raw data via the Kaggle API.
* **Transformations:** Applies non-linear variance stabilization (Box-Cox) and stationarity transformations (Differencing).
* **State Preservation:** The entire mathematical state—including the Scikit-Learn standardizer, power transformer, and differencing anchor—is frozen into a unified joblib dictionary. This guarantees the inference engine can perfectly reverse the scaling and warp geometry back to physical units.

### 2. Sequence Modeling
* **Architecture:** Custom PyTorch LSTM instantiated with explicit hyperparameter dimension tracking to prevent shape mismatches.
* **Training Dynamics:** Utilizes 3D sliding window tensors and randomized batching to suppress macro-trend memorization, forcing the network to learn underlying temporal physics.
* **Inference Locking:** Model weights are serialized via `state_dict`, allowing rapid deployment using `torch.no_grad()` and `.eval()` locks.

## Installation & Execution

**1. Clone the repository:**
```bash
git clone https://github.com/YourUsername/Time-Series-LSTM-Baseline.git
cd Time-Series-LSTM-Baseline
```

**2. Replicate the Python environment:**
```bash
pip install -r requirements.txt
```

**3. Run the pipeline:**
* Execute `notebooks/01_data_preprocessing.ipynb` to dynamically fetch the data and build the frozen mathematical pipeline.
* Execute `notebooks/02_lstm_model_training.ipynb` to train the sequence model and view the Plotly evaluation dashboards.