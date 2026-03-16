# 📈 Financial Time-Series Benchmark

Benchmarking **LSTM, GRU, BiLSTM, TransformerEnc, TCN, LightGBM** for financial time-series forecasting.

Repository: https://github.com/zeroziba9-hash/financial-timeseries-benchmark.git

---

## 1) 프로젝트 개요

이 프로젝트는 주가/자산 시계열을 대상으로,
- 동일한 데이터 분할
- 동일한 입력 피처
- 동일한 평가 지표
로 여러 모델을 공정 비교하는 벤치마크입니다.

핵심 비교 관점:
- 예측 오차 (`test_mse`, `test_mae`)
- 방향성 정확도 (`directional_acc`)
- 단순 롱/숏 전략 성과 (`bt_total_return`, `bt_max_drawdown`)

---

## 2) 비교한 자산 (Assets)

### 한국 주식
- 005930.KS (삼성전자)
- 000660.KS (SK하이닉스)
- 035420.KS (NAVER)
- 035720.KQ (카카오)
- 051910.KS (LG화학)
- 207940.KS (삼성바이오로직스)

### 해외/기타
- AAPL (애플)
- BTC-USD (비트코인)

---

## 3) 현재 결과 요약 (test_mse 기준 Best 모델)

| 자산 | Best 모델 | test_mse | directional_acc | bt_total_return |
|---|---:|---:|---:|---:|
| 000660.KS | LightGBM | 0.001561 | 0.4203 | -0.8328 |
| 005930.KS | LightGBM | 0.000814 | 0.4305 | -0.6644 |
| 035420.KS | LSTM | 0.000830 | 0.5153 | 0.0709 |
| 035720.KQ | LightGBM | 0.001129 | 0.4898 | -0.0358 |
| 051910.KS | BiLSTM | 0.001199 | 0.4712 | -0.2597 |
| 207940.KS | LightGBM | 0.000529 | 0.4508 | -0.0817 |
| AAPL | TransformerEnc | 0.000516 | 0.4934 | -0.0850 |
| BTC-USD | LSTM | 0.000647 | 0.5079 | -0.3964 |

> 참고: 위 수치는 현재 저장된 `outputs_finance/*_metrics.csv` 기준입니다.

---

## 4) 작동 방식 (How it works)

1. **데이터 수집**
   - `yfinance`로 OHLCV 수집
2. **피처 생성**
   - 수익률(`ret_1`, `ret_5`), 이동평균(`ma_5`, `ma_20`), 변동성(`vol_20`), RSI 등
3. **시퀀스화**
   - `seq_len` 길이 입력 윈도우 → 다음 시점 수익률 예측
4. **학습/평가**
   - 딥러닝 5종 + LightGBM 학습
   - test MSE/MAE + 방향정확도 + 백테스트 지표 계산
5. **시각화**
   - 종목별 대시보드 그래프 + 통합 리더보드 생성

---

## 5) 주요 코드 (Key files)

### 학습/실행
- `scripts/train_finance_compare.py`
  - 모델 학습/평가 메인 엔트리
- `scripts/plot_korean_dashboard.py`
  - 종목별 대시보드 + 전체 리더보드 생성

### 핵심 로직
- `src/benchmark/data_finance.py`
  - 데이터 수집/피처 엔지니어링/시퀀스 생성
- `src/benchmark/models_finance.py`
  - LSTM, GRU, BiLSTM, TransformerEnc, TCN 정의
- `src/benchmark/backtest.py`
  - 방향정확도/단순 롱숏 백테스트 계산

### 예제
- `examples/rnn_chainrule_example.py`
  - RNN 체인룰 개념 확인용 미니 예제

---

## 6) 프로젝트 구조

```text
financial-timeseries-benchmark/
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

## 7) 설치 및 실행

### 설치
```bash
git clone https://github.com/zeroziba9-hash/financial-timeseries-benchmark.git
cd financial-timeseries-benchmark
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 단일 자산 벤치마크
```bash
python scripts\train_finance_compare.py --symbol 005930.KS --start 2018-01-01 --epochs 30 --seq-len 30
```

### 여러 자산 반복 실행 (PowerShell)
```powershell
$symbols = @('005930.KS','000660.KS','035420.KS','035720.KQ','051910.KS','207940.KS')
foreach ($s in $symbols) {
  python scripts\train_finance_compare.py --symbol $s --start 2018-01-01 --epochs 10 --seq-len 30
}
```

### 그래프 생성
```bash
python scripts\plot_korean_dashboard.py
```

---

## 8) 산출물

`outputs_finance/`에 생성됩니다.

- `*_metrics.csv` : 모델별 최종 성능 지표
- `*_history.csv` : epoch별 손실 기록
- `*_korean_dashboard.png` : 종목별 성능 요약 그래프
- `*_learning_curves_ko.png` : 모델별 학습곡선
- `overall_korean_leaderboard.png` : 전체 종목 통합 비교

---

## 9) 주의사항

- 이 프로젝트는 연구/학습용 벤치마크입니다.
- 투자 조언이 아닙니다.
