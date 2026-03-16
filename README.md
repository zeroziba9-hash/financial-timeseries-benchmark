# 📈 Financial Time-Series Benchmark

주가/자산 시계열 예측 모델을 **동일 조건**에서 비교하는 실험용 벤치마크 프로젝트입니다.

---

## ✨ Project Goals

- 같은 데이터/분할/평가 기준으로 모델 공정 비교
- 예측 오차 + 방향성 + 단순 전략 성과를 함께 점검
- 결과를 한눈에 볼 수 있는 대시보드 산출

---

## 🧠 Models

- LSTM
- GRU
- BiLSTM
- TransformerEnc
- TCN
- LightGBM

---

## 🗂️ Project Structure

```text
ws-20260316-090300/
├─ src/
│  └─ benchmark/
│     ├─ data_finance.py
│     ├─ models_finance.py
│     ├─ backtest.py
│     └─ ...
├─ scripts/
│  ├─ train_finance_compare.py
│  ├─ plot_korean_dashboard.py
│  └─ train_compare.py
├─ examples/
│  └─ rnn_chainrule_example.py
├─ outputs_finance/
├─ requirements.txt
└─ README.md
```

---

## ⚙️ Setup

```bash
cd C:\Users\ASUS\.openclaw\workspace\ws-20260316-090300
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### 1) Train & compare on one symbol

```bash
python scripts\train_finance_compare.py --symbol 005930.KS --start 2018-01-01 --epochs 30 --seq-len 30
```

### 2) Generate dashboards

```bash
python scripts\plot_korean_dashboard.py
```

### 3) Run RNN chain-rule toy example

```bash
python examples\rnn_chainrule_example.py
```

---

## 📦 Outputs

`outputs_finance/` 에 생성되는 주요 파일:

- `*_metrics.csv` : 모델별 최종 성능 지표
- `*_history.csv` : epoch별 train/val 손실 기록
- `*_korean_dashboard.png` : 종목별 요약 대시보드
- `*_learning_curves_ko.png` : 모델별 학습 곡선
- `overall_korean_leaderboard.png` : 전체 종목 통합 리더보드

---

## 📏 Metrics

- `test_mse`, `test_mae` : 예측 오차 (lower is better)
- `directional_acc` : 상승/하락 방향 예측 정확도
- `bt_total_return` : 단순 롱/숏 전략 누적 수익률
- `bt_max_drawdown` : 최대 낙폭

---

## 🧪 Notes

- 본 프로젝트는 **연구/학습용 벤치마크**입니다.
- 투자 조언 목적이 아닙니다.
