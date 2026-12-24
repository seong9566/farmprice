# 4차 실전 예측 기록

화면과 운영에는 아무것도 쓰지 않는다. 예약 실행은 등록하지 않았다.

```
python scripts/research/r4/live4.py build    --data-dir data --out out --fm-python <Chronos-2가 있는 파이썬>
python scripts/research/r4/live4.py snapshot --data-dir data --out out
python scripts/research/r4/live4.py score    --data-dir data
python scripts/research/r4/live4.py status
python scripts/research/r4/live4.py verify
```

| 파일 | 뜻 |
|---|---|
| `forecasts.jsonl` | 예측. 덧붙이기만 하고 고치지 않는다 |
| `scores.jsonl` | 채점(2·3차 기록 포함). 첫 정답이 나오면 생긴다. 정답이 고쳐지면 `revision`을 올려 새 줄로 적는다 |
| `head.json` | 줄 수와 마지막 해시. 끝줄이 지워졌는지 본다 |
| `expected.json` | 품목마다 기록돼야 하는 대상. 빠지면 경고한다 |
| `status.csv`, `warnings.txt` | 누적 성능과 경고 |
| `schedule.example.yml` | 예약 실행 예시. 승인을 받은 뒤 `.github/workflows/`로 옮긴다 |

- 3차 기록([round3/live](../../round3/live/))은 읽기만 한다.
- 채점은 정답 공개일이 지나고 목표 기간의 자료가 다 들어온 예측만 한다.
- `champion`은 운영, `baseline`은 현재 가격, `challenger`는 4차 후보, `shadow`는 돼지 방향이다. 역할 이름이 통과를 뜻하지는 않는다.
