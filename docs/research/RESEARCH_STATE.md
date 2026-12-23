# 연구 상태

마지막 갱신: 2026-12-23, 1회차 묶음(R1~R3) 끝. 다음 사람은 이 문서부터 읽는다. 지침은 [RESEARCH_MISSION.md](../../RESEARCH_MISSION.md).

**2차 연구가 이어지고 있다. 새 작업은 [round2/RESEARCH_STATE.md](round2/RESEARCH_STATE.md)에서 시작한다.** 아래는 1차 기록이라 그대로 둔다.

| 항목 | 내용 |
|---|---|
| 현재 단계 | P0(1~8) 끝. P1은 11(품종 분리)과 9(반입량)가 남음 |
| 기준 모델 | `src/farmprice/model/` 커밋 bf85700. 성능은 [03](03_BASELINE_REPRODUCTION.md) |
| 최고 성능 모델 | 기준 모델과 같음(가격 후보 92개 모두 탈락) |
| 채택을 정하는 기준 | [03](03_BASELINE_REPRODUCTION.md)의 B, 유출을 고친 값. 판정 코드는 `scripts/research/common.py`의 `judge` |
| 실험 기록 | [experiments.jsonl](experiments.jsonl) 120개(가격 92, 범위 28). 마지막 회차 R3 |

## 문서

| 문서 | 내용(지침의 번호) |
|---|---|
| [EXPERIMENT_PLAN_R1.md](EXPERIMENT_PLAN_R1.md) | 채점 전에 정한 가설과 기준 |
| [01](01_CURRENT_SYSTEM_ANALYSIS.md) | 시스템 분석, 지침과 다른 곳 |
| [02](02_DATA_QUALITY_AUDIT.md) | 데이터 품질, 유출 검사, 새 자료(08 포함) |
| [03](03_BASELINE_REPRODUCTION.md) | 기준 재현, 백테스트 방법, 전체 지표(04 포함) |
| [05](05_ERROR_ANALYSIS.md) | 오차 분석, 실패 사례(06 포함) |
| [09](09_MODEL_EXPERIMENTS.md) | 파생변수, 모델, 잔차, 범위, 확률 실험과 선택(07, 10, 11 포함) |
| [12](12_FINAL_EVALUATION.md) | 평가와 다음 순서(13 포함) |
| [ledger/published_forecasts.csv](ledger/published_forecasts.csv) | 공개했던 예측 이력. 과거 시험과 섞지 않는다 |

## 되풀이하지 말 것

- R1~R3에서 떨어진 후보([09](09_MODEL_EXPERIMENTS.md))와 앞선 시험([method-comparison.md](../method-comparison.md), [error-reduction.md](../error-reduction.md), [pork-data-plan.md](../pork-data-plan.md)).
- 양파 봄 생산량 자료 찾기: 완벽히 알아도 4~6월 예측이 나아지지 않는다.
- 2022~2026년 점수를 보고 후보를 다시 고르기.

## 다음에 할 일

1. 새 달 가격이 나올 때마다 `ledger.py`를 다시 돌려 공개 예측을 채점한다. 2026년 12월 가격은 1월 초에 나온다.
2. 정산정보가 모이면 반입량 시험(계획을 먼저 적고 시작).
3. 산지 관측소 기온으로 사과 냉해 다시 보기.
4. 배 저장분 자료 찾기.

## 해결되지 않은 문제

- 발표 당시 생산 통계가 없다. `published_at`, `revised_at`을 채울 수 없다.
- 사과의 12월 갱신 예외는 채택 기준에 한 해 모자란다. 2027년 이력으로 다시 정한다([03](03_BASELINE_REPRODUCTION.md)의 C).
- 지침의 테스트 가운데 수집 중복, 수집 실패 복구, 단위, 품종은 기존 테스트에 있고 유출, 구간 분리, 잔차 학습, 범위 순서는 `tests/test_research.py`에 있다.
  수집 원본에 `collected_at`을 남기는 일은 하지 않았다.

## 사용자 결정이 필요한 것

- 지금은 없다. 한우 도매가 범위는 2026-12-23 "넓혀서 공개하기"로 정해 운영 코드에 넣었다([09](09_MODEL_EXPERIMENTS.md)의 예측 범위).

## 다시 돌리기

자료는 `/mnt/project-files/data`에 있다. 네트워크 폴더라 느리므로 `raw`, `factors`, `events`를 로컬로 복사한 뒤 돌린다.
한우·돼지는 `pip install -e ".[compare]"`가 필요하다. 클라우드에서는 conda-forge의 CPU pytorch를 쓰고 `HF_HUB_DISABLE_XET=1`을 준다.

```bash
D=data; O=data/processed/research
python scripts/research/crops.py --data-dir $D --out $O          # R1 농산물, 약 1분
python scripts/research/livestock.py --data-dir $D --out $O      # R1 한우·돼지, 약 1분
python scripts/research/fetch_ppi.py --out $D/raw/ppi            # 자료가 있으면 건너뜀
python scripts/research/fetch_gsod.py --out $D/raw/gsod
python scripts/research/round2.py --data-dir $D --out $O
python scripts/research/round3.py --data-dir $D --out $O
python scripts/research/leak_check.py --data-dir $D --out $O     # 약 1분
python scripts/research/evaluate.py --out $O
python scripts/research/ledger.py --out docs/research/ledger
```

결과 csv: `/mnt/project-files/data/processed/research-r1/`
