import glob
import os

import matplotlib.pyplot as plt
import pandas as pd


def set_korean_font():
    # Windows 기본 한글 폰트
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False


def plot_symbol_dashboard(csv_path: str, out_dir: str):
    df = pd.read_csv(csv_path).copy()
    symbol = str(df["symbol"].iloc[0])

    # 보기 쉽게 정렬
    df_mse = df.sort_values("test_mse", ascending=True)
    df_dir = df.sort_values("directional_acc", ascending=False)
    df_ret = df.sort_values("bt_total_return", ascending=False)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"{symbol} 모델 비교 대시보드", fontsize=16, fontweight="bold")

    # 1) 오차(MSE)
    ax = axes[0, 0]
    ax.bar(df_mse["model"], df_mse["test_mse"])
    ax.set_title("예측 오차(MSE) 비교")
    ax.set_xlabel("모델")
    ax.set_ylabel("MSE (낮을수록 좋음)")
    ax.tick_params(axis="x", rotation=20)

    # 2) 방향 정확도
    ax = axes[0, 1]
    ax.bar(df_dir["model"], df_dir["directional_acc"])
    ax.set_title("방향성 정확도 비교")
    ax.set_xlabel("모델")
    ax.set_ylabel("정확도 (높을수록 좋음)")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20)

    # 3) 단순 전략 누적수익(요약)
    ax = axes[1, 0]
    ax.bar(df_ret["model"], df_ret["bt_total_return"])
    ax.set_title("단순 전략 총수익률")
    ax.set_xlabel("모델")
    ax.set_ylabel("총수익률")
    ax.axhline(0, color="black", linewidth=1)
    ax.tick_params(axis="x", rotation=20)

    # 4) 최대낙폭
    ax = axes[1, 1]
    dfd = df.sort_values("bt_max_drawdown", ascending=False)
    ax.bar(dfd["model"], dfd["bt_max_drawdown"])
    ax.set_title("최대낙폭(손실폭) 비교")
    ax.set_xlabel("모델")
    ax.set_ylabel("최대낙폭 (0에 가까울수록 좋음)")
    ax.axhline(0, color="black", linewidth=1)
    ax.tick_params(axis="x", rotation=20)

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{symbol}_korean_dashboard.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_overall_leaderboard(csv_paths: list[str], out_dir: str):
    all_df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)

    # 모델별 평균 성능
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
    axes[0].bar(a["model"], a["평균_MSE"])
    axes[0].set_title("평균 MSE")
    axes[0].set_xlabel("모델")
    axes[0].set_ylabel("낮을수록 좋음")
    axes[0].tick_params(axis="x", rotation=20)

    b = g.sort_values("평균_방향정확도", ascending=False)
    axes[1].bar(b["model"], b["평균_방향정확도"])
    axes[1].set_title("평균 방향정확도")
    axes[1].set_xlabel("모델")
    axes[1].set_ylabel("높을수록 좋음")
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis="x", rotation=20)

    c = g.sort_values("평균_총수익률", ascending=False)
    axes[2].bar(c["model"], c["평균_총수익률"])
    axes[2].set_title("평균 총수익률")
    axes[2].set_xlabel("모델")
    axes[2].set_ylabel("높을수록 좋음")
    axes[2].axhline(0, color="black", linewidth=1)
    axes[2].tick_params(axis="x", rotation=20)

    plt.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "overall_korean_leaderboard.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    set_korean_font()
    out_dir = "outputs_finance"
    csv_paths = sorted(glob.glob(os.path.join(out_dir, "*_metrics.csv")))

    if not csv_paths:
        print("metrics csv가 없습니다. train_finance_compare.py를 먼저 실행하세요.")
        return

    for p in csv_paths:
        plot_symbol_dashboard(p, out_dir)

    if len(csv_paths) >= 2:
        plot_overall_leaderboard(csv_paths, out_dir)


if __name__ == "__main__":
    main()
