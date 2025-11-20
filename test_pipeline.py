import os
import tempfile
import numpy as np
from src.data.simulate import generate_series
from src.data_loader import load_series, create_sequences, scale_series
from src.models.lstm_model import build_lstm

def test_simulate_and_shapes():
    df = generate_series(200)
    assert 'y' in df.columns
    series = df['y'].values
    s, scaler = scale_series(series)
    X, y = create_sequences(s, window=24)
    assert X.shape[0] == len(series) - 24
    model = build_lstm(input_shape=X.shape[1:], units=8, n_layers=1)
    preds = model.predict(X[:2])
    assert preds.shape[0] == 2
