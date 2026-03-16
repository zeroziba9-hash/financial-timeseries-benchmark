# 금융 시계열 모델 벤치마크 프로젝트

이 프로젝트는 **주가/자산 시계열 예측**을 위해 여러 모델을 같은 조건에서 비교하는 실험용 벤치마크입니다.

## 목표
- 동일 데이터/동일 분할에서 모델별 성능 비교
- 예측 오차 + 방향성 + 단순 전략 성과를 함께 확인
- 보기 쉬운 **한글 대시보드 그래프** 자동 생성

## 현재 비교 모델
- LSTM
- GRU
- BiLSTM
- TransformerEnc
- TCN
- LightGBM

---

## 폴더 구조
- `src/benchmark/` : 데이터 처리/모델/백테스트 로직
- `scripts/` : 학습/그래프 생성 실행 스크립트
- `examples/` : RNN 체인룰 학습용 예제
- `outputs_finance/` : 결과 CSV/그래프

---

## 설치
```bash
cd C:\Users\ASUS\.openclaw\workspace\ws-20260316-090300
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 실행
### 1) 단일 종목 학습/비교
```bash
python scripts\train_finance_compare.py --symbol 005930.KS --start 2018-01-01 --epochs 30 --seq-len 30
```

### 2) 한국어 대시보드 그래프 생성
```bash
python scripts\plot_korean_dashboard.py
```

### 3) RNN 기본 예제
```bash
python examples\rnn_chainrule_example.py
```

---

## 결과물
`outputs_finance/`에 아래 파일이 생성됩니다.

- `*_metrics.csv` : 모델별 성능 지표
- `*_history.csv` : 에폭별 train/val 손실
- `*_korean_dashboard.png` : 종목별 비교 대시보드
- `*_learning_curves_ko.png` : 모델별 학습곡선
- `overall_korean_leaderboard.png` : 전체 종목 통합 리더보드

---

## 주요 지표 설명
- `test_mse`, `test_mae` : 예측 오차 (낮을수록 좋음)
- `directional_acc` : 상승/하락 방향 예측 정확도
- `bt_total_return` : 단순 롱/숏 전략 누적수익
- `bt_max_drawdown` : 최대 낙폭

---

## 참고
- 그래프는 **모델명은 영어**, 나머지 라벨은 한글로 표시됩니다.
- 본 프로젝트는 **연구/학습용**이며 투자 조언이 아닙니다.
