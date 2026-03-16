import numpy as np
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def generate_series(n_points: int = 4000, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 80, n_points)

    signal = (
        0.65 * np.sin(0.9 * t)
        + 0.25 * np.sin(2.3 * t + 0.5)
        + 0.10 * np.sin(5.0 * t)
    )
    trend = 0.0015 * t
    noise = 0.12 * rng.normal(size=n_points)

    y = signal + trend + noise
    y = y.astype(np.float32)
    return y


def make_windows(series: np.ndarray, seq_len: int = 40):
    X, y = [], []
    for i in range(len(series) - seq_len):
        X.append(series[i : i + seq_len])
        y.append(series[i + seq_len])
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    # shape: (N, seq_len, 1)
    X = X[..., np.newaxis]
    return X, y


def train_val_test_split(X, y, train_ratio=0.7, val_ratio=0.15):
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
