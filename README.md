# RNN / Finance Benchmark Workspace

## 폴더 구조
- `src/benchmark/` : 모델/데이터/백테스트 로직
- `scripts/` : 학습/그래프 생성 실행 스크립트
- `examples/` : 학습용 예제 코드
- `outputs_finance/` : 결과 CSV/그래프

## Setup
```bash
cd C:\Users\ASUS\.openclaw\workspace\ws-20260316-090300
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 실행
### 1) 금융 벤치마크
```bash
python scripts\train_finance_compare.py --symbol 005930.KS --start 2018-01-01 --epochs 30 --seq-len 30
```

### 2) 한국어 대시보드 그래프 생성
```bash
python scripts\plot_korean_dashboard.py
```

### 3) 합성 시계열 벤치마크(연습용)
```bash
python scripts\train_compare.py --epochs 40 --batch-size 64 --hidden-size 64 --seq-len 40
```

### 4) 체인룰 RNN 예제
```bash
python examples\rnn_chainrule_example.py
```

## 금융 결과물
- `outputs_finance/<SYMBOL>_metrics.csv`
- `outputs_finance/<SYMBOL>_history.csv`
- `outputs_finance/<SYMBOL>_korean_dashboard.png`
- `outputs_finance/<SYMBOL>_learning_curves_ko.png`
- `outputs_finance/overall_korean_leaderboard.png`

## 참고
- 모델명은 영어, 그래프 라벨은 한글 중심으로 표시.
- 투자 조언 목적이 아닌 연구/학습용 벤치마크.
