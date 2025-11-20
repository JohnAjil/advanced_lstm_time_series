"""Generate synthetic non-stationary seasonal time series for experiments."""
import numpy as np
import pandas as pd
import argparse

def generate_series(n=1000, seed=42):
    np.random.seed(seed)
    t = np.arange(n)
    # seasonal component with slowly changing amplitude and trend
    seasonal = (1 + 0.5*np.sin(2 * np.pi * t / 50)) * np.sin(2 * np.pi * t / 12)
    trend = 0.001 * t + 0.0005 * (t**1.1)
    noise = 0.5 * np.random.randn(n) * (1 + 0.001*t)
    series = 10 + trend + seasonal + noise
    return pd.DataFrame({"y": series})

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synthetic.csv")
    parser.add_argument("--n", type=int, default=1200)
    args = parser.parse_args()
    df = generate_series(args.n)
    df.to_csv(args.out, index=False)
    print("Saved synthetic data to", args.out)
