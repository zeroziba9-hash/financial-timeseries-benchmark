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

## 5) 주요 모델 설명

- **LSTM**
  - 장기 의존성(먼 과거 정보) 반영에 강한 순환신경망.
  - 금융 시계열에서 기본 베이스라인으로 자주 사용됨.

- **GRU**
  - LSTM보다 구조가 단순해서 학습이 빠르고 가벼움.
  - 데이터가 많지 않을 때 안정적인 성능을 보이는 경우가 많음.

- **BiLSTM**
  - 양방향 시퀀스 인코딩으로 표현력이 높음.
  - 오프라인 백테스트에서는 강할 수 있지만, 실시간 적용 시 미래정보 누수 방지 설계가 중요함.

- **TransformerEnc**
  - Self-Attention 기반으로 시점 간 관계를 유연하게 학습.
  - 복잡한 패턴을 잡는 데 유리하지만, 계산량/튜닝 난이도가 상대적으로 높음.

- **TCN (Temporal Convolutional Network)**
  - Dilated Causal Convolution으로 긴 시퀀스를 효율적으로 처리.
  - 학습 안정성과 속도 측면에서 실용적인 대안 모델.

- **LightGBM**
  - 트리 기반 부스팅 모델로, 표형 피처(기술지표/수익률 등)에서 매우 강력한 베이스라인.
  - 금융 데이터에서는 딥러닝보다 더 좋은 성능을 내는 경우도 흔함.

---

## 6) 주요 코드 (Key files)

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

## 9) 결과 미리보기 (Charts)

### 전체 리더보드

![overall leaderboard](outputs_finance/overall_korean_leaderboard.png)

### 종목별 예시 대시보드 (삼성전자)

![005930 dashboard](outputs_finance/005930.KS_korean_dashboard.png)

### 종목별 예시 학습곡선 (삼성전자)

![005930 learning curves](outputs_finance/005930.KS_learning_curves_ko.png)

---

## 10) 주의사항

- 이 프로젝트는 연구/학습용 벤치마크입니다.
- 투자 조언이 아닙니다.
