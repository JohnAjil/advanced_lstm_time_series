# Advanced Time Series Forecasting with LSTM (Production-ready)

This repository is an enhanced, production-oriented time series forecasting project designed to achieve high-quality results.

Features:
- Synthetic and real-data loader utilities
- Flexible LSTM model supporting configurable layers, dropout, bidirectionality
- Hyperparameter optimization with Optuna (Bayesian-like search)
- Explainability module using SHAP for sequence models
- Baseline comparison with ARIMA (statsmodels)
- Training utilities, checkpoints, and model export
- Evaluation metrics: RMSE, MAE, MAPE
- Unit tests (pytest) and GitHub Actions CI
- Dockerfile for reproducible environment

## Quick start
1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Generate synthetic data:
   ```bash
   python -m src.data.simulate --out ./data/synthetic.csv --n 1500
   ```
3. Run hyperparameter search (quick demo):
   ```bash
   python -m src.train --optimize --trials 20 --data ./data/synthetic.csv
   ```
4. Train final model using best params:
   ```bash
   python -m src.train --data ./data/synthetic.csv --output models/final.h5
   ```
5. Explain predictions:
   ```bash
   python -m src.explainability_shap --model models/final.h5 --data ./data/synthetic.csv
   ```

See the `src/` folder for details.
