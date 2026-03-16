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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from benchmark.data import SequenceDataset, generate_series, make_windows, train_val_test_split
from benchmark.models import build_models


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device):
    model.eval()
    mse_loss = nn.MSELoss(reduction="sum")
    mae_loss = nn.L1Loss(reduction="sum")

    total_mse, total_mae, total_n = 0.0, 0.0, 0
    preds, trues = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)

            total_mse += mse_loss(pred, yb).item()
            total_mae += mae_loss(pred, yb).item()
            total_n += yb.numel()

            preds.append(pred.cpu().numpy())
            trues.append(yb.cpu().numpy())

    mse = total_mse / total_n
    mae = total_mae / total_n
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    return mse, mae, preds, trues


def train_one_model(name, model, train_loader, val_loader, test_loader, device, epochs=40, lr=1e-3):
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses, val_losses = [], []

    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

            batch = yb.shape[0]
            running += loss.item() * batch
            n += batch

        train_loss = running / n
        val_mse, _, _, _ = evaluate(model, val_loader, device)
        train_losses.append(train_loss)
        val_losses.append(val_mse)

        if epoch % max(1, epochs // 10) == 0 or epoch == 1:
            print(f"[{name}] epoch {epoch:03d}/{epochs}  train_mse={train_loss:.6f}  val_mse={val_mse:.6f}")

    elapsed = time.perf_counter() - start
    test_mse, test_mae, preds, trues = evaluate(model, test_loader, device)

    return {
        "name": name,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "test_mse": test_mse,
        "test_mae": test_mae,
        "train_seconds": elapsed,
        "preds": preds,
        "trues": trues,
    }


def save_plots(results, out_dir):
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    # Loss curves
    plt.figure(figsize=(10, 6))
    for r in results:
        plt.plot(r["val_losses"], label=f"{r['name']} val")
    plt.title("Validation MSE by Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_curves.png"), dpi=140)
    plt.close()

    # Prediction comparison (first 250 points)
    plt.figure(figsize=(11, 6))
    true_vals = results[0]["trues"][:250]
    plt.plot(true_vals, label="True", linewidth=2)
    for r in results:
        plt.plot(r["preds"][:250], label=r["name"], alpha=0.85)
    plt.title("Test Prediction Comparison (first 250 points)")
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "prediction_compare.png"), dpi=140)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="RNN-family benchmark on synthetic time series")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-points", type=int, default=4000)
    parser.add_argument("--seq-len", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-dir", type=str, default="outputs")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data pipeline
    series = generate_series(n_points=args.n_points, seed=args.seed)
    X, y = make_windows(series, seq_len=args.seq_len)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = train_val_test_split(X, y)

    train_ds = SequenceDataset(X_train, y_train)
    val_ds = SequenceDataset(X_val, y_val)
    test_ds = SequenceDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    models = build_models(
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )

    all_results = []
    for name, model in models.items():
        print(f"\n=== Training {name} ===")
        res = train_one_model(
            name=name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
        )
        all_results.append(res)

    # Metrics table
    rows = []
    for r in all_results:
        rows.append(
            {
                "model": r["name"],
                "test_mse": r["test_mse"],
                "test_mae": r["test_mae"],
                "train_seconds": r["train_seconds"],
            }
        )

    df = pd.DataFrame(rows).sort_values("test_mse")
    os.makedirs(args.out_dir, exist_ok=True)
    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    df.to_csv(metrics_path, index=False)

    print("\n=== Benchmark Results (sorted by test_mse) ===")
    print(df.to_string(index=False))
    print(f"\nSaved metrics -> {metrics_path}")

    save_plots(all_results, args.out_dir)
    print(f"Saved plots -> {args.out_dir}\\loss_curves.png, {args.out_dir}\\prediction_compare.png")


if __name__ == "__main__":
    main()
