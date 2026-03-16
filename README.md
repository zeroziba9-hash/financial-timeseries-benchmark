# RNN Family Benchmark (Vanilla RNN / LSTM / GRU / BiLSTM)

Quick benchmark project to compare sequence models on the **same synthetic time-series dataset**.

## Models
- Vanilla RNN
- LSTM
- GRU
- BiLSTM

## What it does
- Generates a noisy sine-wave dataset
- Builds sliding windows `(seq_len -> next value)`
- Trains each model under the same settings
- Reports:
  - Test MSE / MAE
  - Training time
- Saves:
  - `outputs/metrics.csv`
  - `outputs/loss_curves.png`
  - `outputs/prediction_compare.png`

## Setup
```bash
cd C:\Users\ASUS\.openclaw\workspace\ws-20260316-090300
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run benchmark
```bash
python train_compare.py --epochs 40 --batch-size 64 --hidden-size 64 --seq-len 40
```

## Optional: re-plot from saved CSV
```bash
python plot_results.py
```

---

## Finance benchmark (LSTM / GRU / BiLSTM / TransformerEnc / TCN)

### Run
```bash
python train_finance_compare.py --symbol BTC-USD --start 2018-01-01 --epochs 30 --seq-len 30
```

Try another asset:
```bash
python train_finance_compare.py --symbol AAPL --start 2018-01-01 --epochs 30 --seq-len 30
```

### Outputs
- `outputs_finance/<SYMBOL>_metrics.csv`
- `outputs_finance/<SYMBOL>_val_loss.png`
- `outputs_finance/<SYMBOL>_pred_compare.png`

### Metrics included
- Test MSE / MAE
- Directional accuracy
- Simple long/short backtest (with transaction fee)
  - Sharpe (daily annualized)
  - Total return
  - Max drawdown

## Notes
- If CUDA is available, training uses GPU automatically.
- For fair comparison, all models use the same train/val/test split and optimizer settings.
- This is a learning/research benchmark, not investment advice.
