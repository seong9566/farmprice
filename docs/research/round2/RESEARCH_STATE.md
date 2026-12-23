# 2차 연구 상태

마지막 갱신: 2026-12-23. 이어서 할 때 이 문서부터 읽는다. 지침은 [RESEARCH_MISSION_R2.md](../../../RESEARCH_MISSION_R2.md), 계획과 기준은 [00](00_RESEARCH_PLAN.md).

| 항목 | 내용 |
|---|---|
| 단계 | 1회차(묶음 A~F), 2회차(안 쓴 기간, 섞기, 창고 30일), 3회차(경락가) 끝. 자료를 기다리는 시험이 남음 |
| 최고 성능 모델 | 운영 그대로. 예외: 깐마늘 다음 달은 "오늘 가격"이 나아 2026-12-23 승인을 받고 적용했다(`forecast.NEAR`) |
| 실험 기록 | [experiments.jsonl](experiments.jsonl) 1,069줄. 새 시험 전에 `record.tried()`로 같은 조건을 찾는다 |
| Shadow | [shadow/forecasts.jsonl](shadow/forecasts.jsonl) 100개, 기준일 2026-12-22 |

## 끝난 것

02 기간별 정확도, 05 경락가 선행(정식)·거래량(탐색), 06 월보 재고·출하, 10 방향 확률, 11 급등락, 12 구매 비용, 14 유출·과적합 검사.

## 보류(자료 부족)

돼지·한우 일별, 양파·마늘 거래량, 배 120일 넘는 예측, 배 월보 90일·다음 달, 사과 180일, 산지 냉해, 등급별 물량.

## 자료

| 자료 | 마지막 날 | 상태 |
|---|---|---|
| aT 일별 도매가(raw/region_price) | 2026-12-22 | 있음 |
| 가락시장 경매 결과(raw/seoul_auction) | 2026-11-30 | 있음. 다음 달 초에 한 파일씩 늘어남 |
| 농업관측센터 월보(krei_reports.csv) | 2026-12 | 있음. PDF 원본은 다시 받을 수 있어 보관하지 않음 |
| 정산정보 양파·마늘 | 2022-12-31, 2026년 일부 | Mac이 받는 중(드라이브) |
| 정산정보 사과·배 | 없음 | 12/28부터 |
| 축산 일별 경락가 | 돼지 2019-06, 한우 2022-12, 거세 한우 2026년 | 12/24부터 받는 중 |

자료와 결과 csv는 `/mnt/project-files/data`의 `raw/`와 `processed/research-r2/`에 있다.

## 돌리기

네트워크 폴더가 느리므로 `raw`와 1차 결과를 로컬로 복사한 뒤 돌린다. 전체 약 5분.

```bash
D=data; R1=$D/processed/research-r1; O=$D/processed/research-r2
python scripts/research/r2/run_all.py --data-dir $D --r1 $R1 --out $O                        # 전체
python scripts/research/r2/run_all.py --data-dir $D --r1 $R1 --out $O --only livestock_daily record
python scripts/research/r2/run_all.py --data-dir $D --r1 $R1 --out $O --shadow               # 채점하고 새 예측 남기기
python -m pytest tests/test_research_r2.py
```

월보는 `fetch_krei.py`로 받고 `krei_reports.py`로 뽑는다(문자 인식에 시간이 걸려 전체 실행에는 넣지 않았다).

## 남은 제약

- 이 환경에서 공공데이터포털(apis.data.go.kr) 접속이 끊긴다. 기상청·농진청·KAMIS는 접속이 막혀 있다.
- 2024년 9월부터 가락시장 파일에 품종 이름이 없고 줄 수가 줄었다.
- 자료가 고쳐진 날짜를 알 수 없어 "당시 값"을 완전히 되살리지 못한다.

## 사용자가 정할 것

- 없음. 깐마늘 다음 달 예측은 2026-12-23 승인을 받고 바꿨다([적용 기록](../../algorithm-design.md)).
- Shadow의 정기 실행 등록(지금은 손으로 돌린다).
