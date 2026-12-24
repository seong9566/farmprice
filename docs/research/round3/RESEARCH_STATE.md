# 3차 연구 상태

마지막 갱신: 2026-12-24. 이어서 할 때 이 문서부터 읽는다. 지시문은 프로젝트 스레드 "시세 예측 3차 연구하기"의 첫 메시지(FARMPRICE R3)이고, 계획과 기준은 [RESEARCH_PLAN_R3.md](RESEARCH_PLAN_R3.md)다. 1·2차 기록(docs/research/, round2/)은 고치지 않았다.

| 항목 | 내용 |
|---|---|
| 단계 | 계획에 적은 가설 묶음 15개를 모두 채점하고 기록함. 축산 일별의 빠진 기간이 오면 축산 단기만 다시 채점 |
| 운영 모델 | 바꾸지 않음(`src/`, `web/` 변경 0). 운영 반영은 승인 범위 |
| 지금 가장 나은 방법 | 연말 고정 예측과 석 달 넘는 예측은 운영 그대로. 이번 달 평균은 `mtd`(이번 달 누적 평균), 양파 다음 달과 깐마늘 두 달 뒤는 `mix50`(운영과 일별 모델의 반반)이 과거 시험과 2013~2016년에서 운영보다 나음 |
| 실험 기록 | [experiments_r3.jsonl](experiments_r3.jsonl) 971줄. 요약은 [EXPERIMENT_REGISTRY.md](EXPERIMENT_REGISTRY.md), 숫자는 [MODEL_EVALUATION.md](MODEL_EVALUATION.md) |
| 실전 기록 | [live/](live/) 68건, 채점 0건. [LIVE_FORECAST_STATUS.md](LIVE_FORECAST_STATUS.md) |
| 테스트 | `pytest` 211개 통과(pandas 3.0.6, 3.1.2). 3차 것은 `tests/test_research_r3.py` 30개 |
| 통합 보고서와 묶음 | 프로젝트 파일 `reports/r3-comprehensive/` (FARMPRICE_R3_COMPREHENSIVE_REPORT.md, FARMPRICE_R3_REPORT_BUNDLE.zip) |

## 끝난 것

- 검증 결함 수정과 기준 재현: [BASELINE_CORRECTIONS.md](BASELINE_CORRECTIONS.md)
- 기간 정의(`periods.py`), 월중 갱신을 넣은 운영 값 재구성(`operational.py`), 판정 규칙(`judge3.py`), 실험 기록(`registry.py`)
- 가설 묶음: R3-DIR, R3-NOW, R3-MIX, R3-LS, R3-PI, R3-POOL, R3-ONION, R3-FROST, R3-REGIME, R3-CUT, R3-STOCK, R3-BUY, R3-NEW-1, R3-NEW-2
- 실전 예측 기록과 채점 틀(`live.py`), 거래자료 입력 틀과 합성 예시([business/](business/))

## 결과 한 줄씩

| 묶음 | 결과 |
|---|---|
| R3-DIR | 돼지 고확신 방향 92.9%는 계절 규칙 92.8%와 같다. 고확신 구간에서 계절 규칙보다 더 아는 것은 양파, 통마늘, 깐마늘, 배 |
| R3-NOW | 이번 달 평균: 양파 4.46→2.37, 깐마늘 0.88→0.46, 배 7.03→1.98%. 2013~2016년에도 확인. 사과는 표본 부족으로 보류 |
| R3-MIX | 양파 다음 달 10.48→8.61%(확인), 깐마늘 다음 달 2.72→2.33%(통과, 오늘 가격 2.36과 비슷), 깐마늘 두 달 뒤 5.21→4.43%(확인). 배와 석 달 뒤는 탈락 |
| R3-LS | 돼지는 탈락(30일 뒤 5.65 대 운영 5.13). 한우는 30일·다음 달에서 나아 보이나 한 해뿐이라 보류 |
| R3-PI | 변동성 보정 등각 범위가 양파 다섯 기간에서 통과. ±10% 넘게 움직인 때는 80% 범위가 11~22%만 맞음 |
| R3-POOL, R3-ONION | 모두 탈락. 양파 12월 초 예측은 3~4월 오차가 29.7%로 가장 큼 |
| R3-FROST | 냉해 지수와 단수의 상관 −0.87은 재현(2020·2023년을 빼도 −0.72). 가격 보정은 탈락 |
| R3-REGIME | 상태별 릿지 16곳 모두 탈락 |
| R3-CUT | 공적분이 서는 목심(소비자), 앞다리에서 오차수정 모형이 SHADOW. 삼겹살은 전제를 못 채워 탈락 |
| R3-BUY | 예측의 가치가 인정된 곳은 양파의 식자재 유통과 저장고 도매상, "둘이 같을 때만" 전략뿐. 예측에 잡음 5%를 넣으면 사라짐 |
| R3-NEW | 셋 평균은 반반 결합과 같음(SHADOW). 돼지 결합은 탈락 |
| R3-STOCK | 가을 출하 속도와 봄 가격은 5해에서 상관 −0.09. 보류 |

## 보류(자료나 표본 부족)

| 것 | 기다리는 것 | 오면 할 일 |
|---|---|---|
| 한우 단기(30일, 30일 평균, 다음 달) | 한우 일별 2023~2025 (2026-12-29 무렵) | `livestock_r3.py` 다시, `record_r3.py` |
| 돼지 단기 재확인 | 돼지 일별 2019-07~2025-01 (2027-01-02 무렵) | 같음 |
| 사과 이번 달·다음 달 | 조사일이 늘어 표본 200건을 넘을 때 | `monthly_mix.py` 다시 |
| 깐마늘 석 달 뒤 | 독립 구간이 15개를 넘을 때 | 같음 |
| 실전 채점 | 2027-01-03 뒤 | `live.py score`, `status` |

## 사람이 정할 것

1. `mtd`(이번 달 평균)와 `mix50`(양파 다음 달, 깐마늘 두 달 뒤)을 운영에 넣을지. 3차는 PRODUCTION_READY를 주지 않았다. 실전 채점이 쌓인 뒤가 안전하다.
2. 실전 기록의 예약 실행을 등록할지([live/README.md](live/README.md)에 예시).
3. 다봄 부위별 가격을 서비스에 쓰려면 사전 승낙이 필요하다.

## 다음 가설

- 양파 3~4월: 조생종 재배면적과 제주·남부 2~3월 기온으로 햇양파 출하 시점을 어림(자료: 농업관측 3월호, 농업기상). 1차의 "봄 생산량 자료" 시험과 겹치지 않게 출하 시점만 다룬다.
- 범위: 급등락 때 포함률이 낮다. 움직임이 클 확률을 따로 예측해 폭을 넓히는 방식.
- 돼지: 일별 빠진 기간이 온 뒤 `oper_ridge`를 30일 평균에서 다시(지금은 독립 구간 19개).
- 저장량: 공개 원자료가 없다. 농협·저장업체 표본을 얻을 수 있는지가 먼저다.

## 실행

```
export PYTHONPATH=src OMP_NUM_THREADS=1
python scripts/research/r3/<스크립트>.py --data-dir data ...     # 순서는 묶음의 reproduction/README.md
python scripts/research/r3/record_r3.py --data-dir data          # 실험 기록
python scripts/research/r3/bundle_r3.py --results data/processed/research-r3 --out <폴더>   # 평가 문서, 그림, ZIP
pytest -q
```

LightGBM을 여러 프로세스로 돌릴 때 `OMP_NUM_THREADS=1`을 주지 않으면 매우 느리다. 결과 csv는 프로젝트 파일 `data/processed/research-r3/`에 있다.

## 한계와 필요한 바깥 정보

- 2022~2026년은 1·2차에서도 쓴 기간이다. 3차의 "확인"은 2013~2016년까지 본 것이지만 그 기간도 2차에서 한 번 썼다. 진짜 독립 확인은 실전 기록뿐이다.
- 양파 다음 달 반반 결합은 다중 비교 보정(Holm) 뒤에는 유의하지 않다.
- 축산 단기는 확인 기간이 짧다. 구매 모의실험은 가상 사업자다. 저장량 원자료가 없다.
- 필요한 것: 실제 사업자의 구매 기록, 저장업체 재고 표본, 다봄 자료의 이용 승낙.
