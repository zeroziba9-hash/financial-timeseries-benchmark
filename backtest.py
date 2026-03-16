import numpy as np
import pandas as pd


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return (np.sign(y_true) == np.sign(y_pred)).mean()


def simple_long_short_backtest(y_true: np.ndarray, y_pred: np.ndarray, fee_bps: float = 5.0):
    """
    y_true: next-period return
    y_pred: predicted next-period return
    strategy: if pred > 0 => long, else short
    fee applied when position changes.
    """
    pos = np.where(y_pred > 0, 1.0, -1.0)
    gross = pos * y_true

    # turnover cost
    turn = np.abs(np.diff(pos, prepend=pos[0])) / 2.0  # 1 when flip, 0 when same
    fee = (fee_bps / 10000.0) * turn

    net = gross - fee
    equity = np.cumprod(1.0 + net)

    out = {
        "mean_return": float(np.mean(net)),
        "std_return": float(np.std(net) + 1e-12),
        "sharpe_daily": float(np.mean(net) / (np.std(net) + 1e-12) * np.sqrt(252)),
        "total_return": float(equity[-1] - 1.0),
        "max_drawdown": float(_max_drawdown(equity)),
    }
    return out, equity


def _max_drawdown(equity_curve: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity_curve)
    dd = (equity_curve / peak) - 1.0
    return dd.min()


def merge_metrics_row(base_row: dict, bt: dict, dir_acc: float) -> dict:
    row = dict(base_row)
    row.update({
        "directional_acc": dir_acc,
        "bt_sharpe_daily": bt["sharpe_daily"],
        "bt_total_return": bt["total_return"],
        "bt_max_drawdown": bt["max_drawdown"],
    })
    return row
