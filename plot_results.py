import os
import pandas as pd
import matplotlib.pyplot as plt


def main():
    out_dir = "outputs"
    metrics_path = os.path.join(out_dir, "metrics.csv")

    if not os.path.exists(metrics_path):
        print(f"Not found: {metrics_path}")
        print("Run train_compare.py first.")
        return

    df = pd.read_csv(metrics_path).sort_values("test_mse")
    print(df)

    plt.figure(figsize=(8, 5))
    plt.bar(df["model"], df["test_mse"])
    plt.title("Model Test MSE")
    plt.ylabel("MSE")
    plt.tight_layout()
    save_path = os.path.join(out_dir, "metrics_bar.png")
    plt.savefig(save_path, dpi=140)
    plt.close()

    print(f"Saved -> {save_path}")


if __name__ == "__main__":
    main()
