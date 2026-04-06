# Graph Neural Networks with MLP/KAN for Provincial Air Temperature Prediction

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A PyTorch Geometric-based framework for spatiotemporal prediction of 2-meter air temperature across Chinese provinces using graph neural networks enhanced with either Multi-Layer Perceptron (MLP) or Kolmogorov-Arnold Network (KAN) readout heads.

## 📋 Table of Contents
- [Overview](#-overview)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Data Preparation](#-data-preparation)
- [Usage](#-usage)
- [Model Architecture](#-model-architecture)
- [Output & Visualization](#-output--visualization)
- [Reproducibility](#-reproducibility)
- [Citation](#-citation)
- [License](#-license)

## 🔍 Overview

**GraphTemp-Predictor** implements two graph-based deep learning architectures for predicting provincial-scale air temperature using multi-source environmental variables:

1. **GraphMLP**: GCN layers for spatial feature aggregation + MLP for node-wise regression
2. **GraphKAN**: GCN layers for spatial feature aggregation + KAN for enhanced non-linear modeling

The framework processes monthly provincial data (2005–2022) as a sequence of graphs, where:
- **Nodes** = 31 Chinese provinces
- **Edges** = Queen-contiguity spatial adjacency derived from GADM boundaries
- **Node features** = 12-dimensional environmental variables (soil moisture/temperature at multiple depths, NDVI, GPP, ET, geographic coordinates, and cyclical time encodings)

## ✨ Key Features

✅ **Dual architecture support**: Switch between GraphMLP and GraphKAN with minimal code changes  
✅ **Spatiotemporal graph construction**: Automatic adjacency matrix generation from geographic boundaries  
✅ **Publication-ready visualization**: Integrated mapping with standard China boundaries (including Taiwan Province and nine-dash line)  
✅ **Comprehensive evaluation**: RMSE, MAE, R² metrics + residual analysis + time series comparison  
✅ **Spatial diagnostics**: LISA cluster mapping for error spatial autocorrelation analysis  
✅ **Feature interpretability**: Permutation-based global feature importance ranking  
✅ **Reproducibility**: Fixed random seeds, deterministic CUDA operations, and metadata serialization  

## ⚙️ Installation

### Prerequisites
- Python 3.10 or higher
- CUDA-capable GPU (recommended for training; CPU mode supported)

### Step 1: Clone the repository
```bash
git clone https://github.com/[YourUsername]/GraphTemp-Predictor.git
cd GraphTemp-Predictor

### Step 2: Create and activate virtual environment
python -m venv graphtemp_env
source graphtemp_env/bin/activate  # Linux/macOS
# or
graphtemp_env\Scripts\activate  # Windows



### Step 3: Install dependencies
# Install PyTorch first (choose appropriate CUDA version)
# Visit https://pytorch.org/get-started/locally/ for the correct command
# Example for CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install remaining packages
pip install -r requirements.txt


### Data format requirements

The environmental Excel file must contain columns:
province: Province name
year, month, date: Temporal identifiers
temperature_2m: Target variable (°C)
Feature columns: latitude, longitude, soil_moisture_0_7cm, soil_moisture_100_289cm, soil_temperature_0_7cm, soil_temperature_100_289cm, ndvi, gpp, et


### Output files
After training, the following files are saved:
best_graphkan_model.pth / graphmlp_model.pth: Best model weights
graphkan_meta.pkl / graphmlp_meta.pkl: Scaler, feature columns, edge index, province mappings
spatial_mae_map_standard.png: Spatial distribution of test MAE (with nine-dash line)
lisa_mae_clusters_standard.png: LISA spatial autocorrelation clusters
obs_vs_pred.png: Observed vs. predicted scatter plot
residuals_analysis.png: Residual diagnostics
national_temp_timeseries.png: National average time series comparison
seasonal_error_heatmap.png: Seasonal error patterns by province
feature_importance_permutation.png: Global feature importance ranking


### KAN-GCN architecture
Input: [B×N, 12] features
   ↓
GCNConv(12 → 64) + ReLU
   ↓
GCNConv(64 → 64) + ReLU
   ↓
Reshape: [B, N, 64] → [N, B, 64]  # Per-province processing
   ↓
KAN([64, 32, 1]) applied independently per node
   ↓
Output: [B, N] temperature predictions


### MLP-GCN architecture
Input: [B×N, 12] features
   ↓
GCNConv(12 → 64) + ReLU
   ↓
GCNConv(64 → 64) + ReLU
   ↓
MLP: Linear(64→64) → ReLU → Linear(64→32) → ReLU → Linear(32→1)
   ↓
Output: [B, N] temperature predictions



### LISA analysis
Local Indicators of Spatial Association (Moran's I) classify provinces into:
HH: High-error cluster surrounded by high-error neighbors
LL: Low-error cluster surrounded by low-error neighbors
HL/ LH: Spatial outliers
NS: Not significant (p > 0.05)
