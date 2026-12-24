# 실전 예측 기록

과거 시험이 아니라, 만든 때에 남긴 예측을 정답이 나온 뒤 채점하는 기록이다. 화면과 운영 예측에는 아무것도 쓰지 않는다.

| 파일 | 내용 |
|---|---|
| `forecasts.jsonl` | 예측. 덧붙이기만 한다. 줄마다 앞 줄의 해시(`prev_hash`)와 제 해시(`row_hash`)가 있어 지난 줄을 고치면 `verify`가 멈춘다 |
| `scores.jsonl` | 채점. 정답이 공개된 뒤에만 생긴다. 통계가 고쳐지면 지우지 않고 `revision`을 올려 새 줄을 덧붙인다 |
| `expected.json` | 과거 시험에서 나온 오차. 실전 오차가 이보다 1.5배 넘게 나쁘면(채점 8건 이상) `DEGRADED` 경고 |
| `status.csv` | 품목·예측 대상·모델별 요약 |

## 실행

```
python scripts/research/r3/live.py snapshot --data-dir data --new <최근 축산 일별 폴더>
python scripts/research/r3/live.py score    --data-dir data --new <최근 축산 일별 폴더>
python scripts/research/r3/live.py status
python scripts/research/r3/live.py verify
```

같은 자료로 두 번 돌려도 새 줄이 생기지 않는다(`forecast_id`가 기준일·품목·대상·모델로 정해진다).

## 역할

| 역할 | 모델 | 뜻 |
|---|---|---|
| champion | `oper` | 지금 운영 모델(월중 갱신 포함) |
| challenger | `mtd`, `mix50` | 과거 시험을 통과한 후보 |
| shadow | `blend`, `ridge_heads` | 지켜보는 후보 |
| baseline | `last` | 오늘 가격 그대로 |

## 예약 실행은 등록하지 않았다

외부 스케줄 등록과 운영 배포는 승인 범위라 하지 않았다. 지금은 사람이 위 명령을 돌려야 줄이 늘어난다. 승인하면 아래처럼 GitHub Actions에 넣을 수 있다(예시일 뿐, 저장소에 넣지 않았다).

```yaml
# .github/workflows/r3-live.yml (예시)
on:
  schedule: [{cron: "23 23 * * *"}]   # 매일 08:23 KST
jobs:
  live:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install -e ".[compare]"
      - run: farmprice refresh            # 키는 저장소 Secrets에서만 읽는다
      - run: python scripts/research/r3/live.py snapshot --data-dir data
      - run: python scripts/research/r3/live.py score --data-dir data
      - run: python scripts/research/r3/live.py verify
      # 바뀐 jsonl만 커밋
```

주의: 축산 일별 자료는 축평원 하루 요청 한도를 공개 화면 자동 갱신과 나눠 쓴다. 예약을 넣기 전에 한도를 확인한다.
