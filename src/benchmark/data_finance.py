import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler


def download_ohlcv(symbol: str, start: str = "2018-01-01", end: str | None = None) -> pd.DataFrame:
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data for symbol: {symbol}")

    # yfinance may return MultiIndex columns like ('Close', 'BTC-USD')
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
    df.columns = [str(c).lower() for c in df.columns]
    return df


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["ret_1"] = x["close"].pct_change(1)
    x["ret_5"] = x["close"].pct_change(5)
    x["ma_5"] = x["close"].rolling(5).mean()
    x["ma_20"] = x["close"].rolling(20).mean()
    x["vol_20"] = x["ret_1"].rolling(20).std()

    # RSI(14)
    delta = x["close"].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    rs = roll_up / (roll_down + 1e-8)
    x["rsi_14"] = 100 - (100 / (1 + rs))

    x["target_ret_1"] = x["close"].pct_change(1).shift(-1)
    x = x.dropna().copy()
    return x


def make_sequences(df: pd.DataFrame, feature_cols: list[str], target_col: str, seq_len: int = 30):
    values = df[feature_cols].values.astype(np.float32)
    target = df[target_col].values.astype(np.float32)

    X, y = [], []
    for i in range(len(df) - seq_len):
        X.append(values[i : i + seq_len])
        y.append(target[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def split_scale_sequences(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
):
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    n_feat = X.shape[-1]
    scaler = StandardScaler()

    X_train_2d = X_train.reshape(-1, n_feat)
    X_val_2d = X_val.reshape(-1, n_feat)
    X_test_2d = X_test.reshape(-1, n_feat)

    X_train_scaled = scaler.fit_transform(X_train_2d).reshape(X_train.shape)
    X_val_scaled = scaler.transform(X_val_2d).reshape(X_val.shape)
    X_test_scaled = scaler.transform(X_test_2d).reshape(X_test.shape)

    return (X_train_scaled, y_train), (X_val_scaled, y_val), (X_test_scaled, y_test)
