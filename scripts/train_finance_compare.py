import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from benchmark.backtest import directional_accuracy, merge_metrics_row, simple_long_short_backtest
from benchmark.data_finance import add_basic_features, download_ohlcv, make_sequences, split_scale_sequences
from benchmark.models_finance import build_finance_models


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device):
    model.eval()
    mse_sum, mae_sum, n = 0.0, 0.0, 0
    preds, trues = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            p = model(xb)
            mse_sum += torch.sum((p - yb) ** 2).item()
            mae_sum += torch.sum(torch.abs(p - yb)).item()
            n += yb.numel()
            preds.append(p.cpu().numpy())
            trues.append(yb.cpu().numpy())

    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    return mse_sum / n, mae_sum / n, preds, trues


def train_one(name, model, train_loader, val_loader, test_loader, device, epochs=30, lr=1e-3):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    tr_losses, va_losses = [], []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        run, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            p = model(xb)
            loss = loss_fn(p, yb)
            loss.backward()
            opt.step()
            run += loss.item() * yb.shape[0]
            n += yb.shape[0]

        tr_mse = run / n
        va_mse, _, _, _ = evaluate(model, val_loader, device)
        tr_losses.append(tr_mse)
        va_losses.append(va_mse)

        if ep == 1 or ep % max(1, epochs // 10) == 0:
            print(f"[{name}] {ep:03d}/{epochs} train_mse={tr_mse:.6f} val_mse={va_mse:.6f}")

    sec = time.perf_counter() - t0
    te_mse, te_mae, preds, trues = evaluate(model, test_loader, device)
    return {
        "name": name,
        "train_losses": tr_losses,
        "val_losses": va_losses,
        "test_mse": te_mse,
        "test_mae": te_mae,
        "preds": preds,
        "trues": trues,
        "train_seconds": sec,
    }


def train_lightgbm(X_train, y_train, X_val, y_val, X_test, y_test, seed=42):
    n_feat = X_train.shape[1] * X_train.shape[2]
    Xtr = X_train.reshape(len(X_train), n_feat)
    Xva = X_val.reshape(len(X_val), n_feat)
    Xte = X_test.reshape(len(X_test), n_feat)

    t0 = time.perf_counter()
    model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="regression",
        random_state=seed,
    )
    model.fit(Xtr, y_train)
    sec = time.perf_counter() - t0

    pred_val = model.predict(Xva)
    pred_test = model.predict(Xte)

    val_mse = mean_squared_error(y_val, pred_val)
    test_mse = mean_squared_error(y_test, pred_test)
    test_mae = mean_absolute_error(y_test, pred_test)

    return {
        "name": "LightGBM",
        "train_losses": [float("nan")],
        "val_losses": [float(val_mse)],
        "test_mse": float(test_mse),
        "test_mae": float(test_mae),
        "preds": pred_test,
        "trues": y_test,
        "train_seconds": sec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", type=str, default="BTC-USD")
    ap.add_argument("--start", type=str, default="2018-01-01")
    ap.add_argument("--seq-len", type=int, default=30)
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="outputs_finance")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    raw = download_ohlcv(args.symbol, start=args.start)
    feat_df = add_basic_features(raw)

    feature_cols = ["open", "high", "low", "close", "volume", "ret_1", "ret_5", "ma_5", "ma_20", "vol_20", "rsi_14"]
    target_col = "target_ret_1"

    X, y = make_sequences(feat_df, feature_cols, target_col, seq_len=args.seq_len)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_scale_sequences(X, y)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
    test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    models = build_finance_models(
        input_size=X.shape[-1],
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )

    results = []
    rows = []
    history_rows = []
    for name, model in models.items():
        print(f"\n=== {name} ===")
        r = train_one(name, model, train_loader, val_loader, test_loader, device, epochs=args.epochs, lr=args.lr)
        results.append(r)

        dir_acc = directional_accuracy(r["trues"], r["preds"])
        bt, _ = simple_long_short_backtest(r["trues"], r["preds"], fee_bps=5.0)

        row = merge_metrics_row(
            {
                "symbol": args.symbol,
                "model": name,
                "test_mse": r["test_mse"],
                "test_mae": r["test_mae"],
                "train_seconds": r["train_seconds"],
            },
            bt,
            dir_acc,
        )
        rows.append(row)

        for ep, (tr, va) in enumerate(zip(r["train_losses"], r["val_losses"]), start=1):
            history_rows.append(
                {
                    "symbol": args.symbol,
                    "model": name,
                    "epoch": ep,
                    "train_mse": tr,
                    "val_mse": va,
                }
            )

    print("\n=== LightGBM ===")
    r = train_lightgbm(X_train, y_train, X_val, y_val, X_test, y_test, seed=args.seed)
    results.append(r)
    dir_acc = directional_accuracy(r["trues"], r["preds"])
    bt, _ = simple_long_short_backtest(r["trues"], r["preds"], fee_bps=5.0)
    rows.append(
        merge_metrics_row(
            {
                "symbol": args.symbol,
                "model": "LightGBM",
                "test_mse": r["test_mse"],
                "test_mae": r["test_mae"],
                "train_seconds": r["train_seconds"],
            },
            bt,
            dir_acc,
        )
    )

    os.makedirs(args.out_dir, exist_ok=True)
    metrics = pd.DataFrame(rows).sort_values("test_mse")
    csv_path = os.path.join(args.out_dir, f"{args.symbol}_metrics.csv")
    metrics.to_csv(csv_path, index=False)

    history_df = pd.DataFrame(history_rows)
    history_path = os.path.join(args.out_dir, f"{args.symbol}_history.csv")
    history_df.to_csv(history_path, index=False)

    print("\n=== Metrics ===")
    print(metrics.to_string(index=False))
    print(f"Saved: {csv_path}")
    print(f"Saved: {history_path}")

    print(f"Saved metrics in: {args.out_dir}")
    print("Tip: run 'python plot_korean_dashboard.py' to generate easy Korean dashboards.")


if __name__ == "__main__":
    main()
