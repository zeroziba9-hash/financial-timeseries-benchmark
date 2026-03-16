import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

MODEL_COLORS = {
    "LSTM": "#1f77b4",
    "GRU": "#2ca02c",
    "BiLSTM": "#ff7f0e",
    "TransformerEnc": "#d62728",
    "TCN": "#9467bd",
    "LightGBM": "#8c564b",
}

ASSET_NAMES = {
    "005930.KS": "삼성전자",
    "000660.KS": "SK하이닉스",
    "035420.KS": "NAVER",
    "035720.KQ": "카카오",
    "051910.KS": "LG화학",
    "207940.KS": "삼성바이오로직스",
    "AAPL": "애플",
    "BTC-USD": "비트코인",
}


def set_korean_font():
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False


def _color_for(model: str):
    return MODEL_COLORS.get(model, "#7f7f7f")


def _asset_label(symbol: str) -> str:
    name = ASSET_NAMES.get(symbol, symbol)
    return f"{name} ({symbol})"


def plot_symbol_dashboard(csv_path: str, out_dir: str):
    df = pd.read_csv(csv_path).copy()
    symbol = str(df["symbol"].iloc[0])
    asset = _asset_label(symbol)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"모델 비교 대시보드\n대상 자산: {asset}", fontsize=16, fontweight="bold")

    # 1) 오차(MSE)
    ax = axes[0, 0]
    d = df.sort_values("test_mse", ascending=True)
    ax.bar(d["model"], d["test_mse"], color=[_color_for(m) for m in d["model"]])
    ax.set_title("예측 오차(MSE) 비교")
    ax.set_xlabel("모델")
    ax.set_ylabel("MSE (낮을수록 좋음)")
    ax.tick_params(axis="x", rotation=20)

    # 2) 방향 정확도
    ax = axes[0, 1]
    d = df.sort_values("directional_acc", ascending=False)
    ax.bar(d["model"], d["directional_acc"], color=[_color_for(m) for m in d["model"]])
    ax.set_title("방향성 정확도 비교")
    ax.set_xlabel("모델")
    ax.set_ylabel("정확도 (높을수록 좋음)")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20)

    # 3) 단순 전략 총수익률
    ax = axes[1, 0]
    d = df.sort_values("bt_total_return", ascending=False)
    ax.bar(d["model"], d["bt_total_return"], color=[_color_for(m) for m in d["model"]])
    ax.set_title("단순 전략 총수익률")
    ax.set_xlabel("모델")
    ax.set_ylabel("총수익률")
    ax.axhline(0, color="black", linewidth=1)
    ax.tick_params(axis="x", rotation=20)

    # 4) 최대낙폭
    ax = axes[1, 1]
    d = df.sort_values("bt_max_drawdown", ascending=False)
    ax.bar(d["model"], d["bt_max_drawdown"], color=[_color_for(m) for m in d["model"]])
    ax.set_title("최대낙폭(손실폭) 비교")
    ax.set_xlabel("모델")
    ax.set_ylabel("최대낙폭 (0에 가까울수록 좋음)")
    ax.axhline(0, color="black", linewidth=1)
    ax.tick_params(axis="x", rotation=20)

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = os.path.join(out_dir, f"{symbol}_korean_dashboard.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_symbol_learning_curves(history_csv: str, out_dir: str):
    hist = pd.read_csv(history_csv)
    symbol = str(hist["symbol"].iloc[0])
    asset = _asset_label(symbol)
    models = list(hist["model"].drop_duplicates())

    cols = 3
    rows = (len(models) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.8 * rows), squeeze=False)
    fig.suptitle(f"모델별 학습 곡선\n대상 자산: {asset}", fontsize=16, fontweight="bold")

    for i, m in enumerate(models):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        d = hist[hist["model"] == m].sort_values("epoch")
        color = _color_for(m)
        ax.plot(d["epoch"], d["train_mse"], label="훈련 손실", color=color, linewidth=2)
        ax.plot(d["epoch"], d["val_mse"], label="검증 손실", color=color, linestyle="--", linewidth=2)
        ax.set_title(m)  # 모델명은 영어 유지
        ax.set_xlabel("에폭")
        ax.set_ylabel("손실(MSE)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    # 남는 축 숨김
    total = rows * cols
    for j in range(len(models), total):
        r, c = divmod(j, cols)
        axes[r][c].axis("off")

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    out_path = os.path.join(out_dir, f"{symbol}_learning_curves_ko.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_overall_leaderboard(csv_paths: list[str], out_dir: str):
    all_df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)

    g = (
        all_df.groupby("model", as_index=False)
        .agg(
            평균_MSE=("test_mse", "mean"),
            평균_방향정확도=("directional_acc", "mean"),
            평균_총수익률=("bt_total_return", "mean"),
        )
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("전체 종목 기준 모델 리더보드", fontsize=16, fontweight="bold")

    a = g.sort_values("평균_MSE", ascending=True)
    axes[0].bar(a["model"], a["평균_MSE"], color=[_color_for(m) for m in a["model"]])
    axes[0].set_title("평균 MSE")
    axes[0].set_xlabel("모델")
    axes[0].set_ylabel("낮을수록 좋음")
    axes[0].tick_params(axis="x", rotation=20)

    b = g.sort_values("평균_방향정확도", ascending=False)
    axes[1].bar(b["model"], b["평균_방향정확도"], color=[_color_for(m) for m in b["model"]])
    axes[1].set_title("평균 방향정확도")
    axes[1].set_xlabel("모델")
    axes[1].set_ylabel("높을수록 좋음")
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis="x", rotation=20)

    c = g.sort_values("평균_총수익률", ascending=False)
    axes[2].bar(c["model"], c["평균_총수익률"], color=[_color_for(m) for m in c["model"]])
    axes[2].set_title("평균 총수익률")
    axes[2].set_xlabel("모델")
    axes[2].set_ylabel("높을수록 좋음")
    axes[2].axhline(0, color="black", linewidth=1)
    axes[2].tick_params(axis="x", rotation=20)

    plt.tight_layout(rect=(0, 0, 1, 0.92))
    out_path = os.path.join(out_dir, "overall_korean_leaderboard.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    set_korean_font()
    out_dir = "outputs_finance"
    os.makedirs(out_dir, exist_ok=True)

    metric_csvs = sorted(glob.glob(os.path.join(out_dir, "*_metrics.csv")))
    if not metric_csvs:
        print("metrics csv가 없습니다. train_finance_compare.py를 먼저 실행하세요.")
        return

    for p in metric_csvs:
        plot_symbol_dashboard(p, out_dir)

    history_csvs = sorted(glob.glob(os.path.join(out_dir, "*_history.csv")))
    for h in history_csvs:
        plot_symbol_learning_curves(h, out_dir)

    if len(metric_csvs) >= 2:
        plot_overall_leaderboard(metric_csvs, out_dir)


if __name__ == "__main__":
    main()
