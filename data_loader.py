import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_series(path):
    df = pd.read_csv(path)
    if 'y' not in df.columns:
        raise ValueError('CSV must contain column named y')
    return df['y'].values.astype(float)

def create_sequences(series, window):
    X, y = [], []
    for i in range(len(series)-window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    X = np.array(X)
    y = np.array(y)
    return X[..., None], y  # add channel dim

def scale_series(series, scaler=None):
    scaler = scaler or MinMaxScaler()
    s = scaler.fit_transform(series.reshape(-1,1)).flatten()
    return s, scaler
