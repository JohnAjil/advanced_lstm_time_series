"""Compute SHAP values for a trained Keras LSTM model on a windowed dataset."""
import argparse
import joblib
import numpy as np
import pandas as pd
import shap
from tensorflow.keras.models import load_model
from data_loader import load_series, create_sequences, scale_series

def explain(model_path, data_path, nsample=200):
    series = load_series(data_path)
    scaler = joblib.load(model_path + ".scaler.pkl")
    s = scaler.transform(series.reshape(-1,1)).flatten()
    window = 60
    X, y = create_sequences(s, window)
    # use a small background sample
    background = X[np.random.choice(len(X), min(nsample, len(X)), replace=False)]
    model = load_model(model_path)
    # SHAP DeepExplainer for TF - may require TF 2.x
    explainer = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(X[:50])  # explain first 50 examples
    # aggregate and save
    np.save("shap_values.npy", shap_values)
    print("Saved shap_values.npy")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, dest="model")
    parser.add_argument("--data", required=True, dest="data")
    args = parser.parse_args()
    explain(args.model, args.data)
