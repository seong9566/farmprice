# 2차 연구 상태

마지막 갱신: 2026-12-30. 이어서 할 때 이 문서부터 읽는다. 지침은 [RESEARCH_MISSION_R2.md](../../../RESEARCH_MISSION_R2.md), 계획과 기준은 [00](00_RESEARCH_PLAN.md).

| 항목 | 내용 |
|---|---|
| 단계 | 1회차(묶음 A~F), 2회차(안 쓴 기간, 섞기, 창고 30일), 3회차(경락가), 4회차(지침에서 빠졌던 것: 냉해, 수입 원가, 부위별 시차, 사과 등급, 상대 급등락), 5회차(정산정보 거래량·등급·크기, 256개 모두 탈락), 6회차(한우 일별 정식 채점, 네 기간 통과), 7회차(돼지 일별 정식 채점, 14일 뒤와 앞 30일 평균만 통과) 끝. 자료를 기다리는 정식 시험은 없고 실전 채점만 남음. 지침과의 대조는 [17](17_MISSION_CHECK.md) |
| 최고 성능 모델 | 운영 그대로. 예외: 깐마늘 다음 달은 "오늘 가격"이 나아 2026-12-23 승인을 받고 적용했다(`forecast.NEAR`) |
| 실험 기록 | [experiments.jsonl](experiments.jsonl) 1,486줄. 새 시험 전에 `record.tried()`로 같은 조건을 찾는다 |
| Shadow | [shadow/forecasts.jsonl](shadow/forecasts.jsonl) 기준일 2026-12-22, 12-29. 첫 채점 28개는 [shadow/scores.jsonl](shadow/scores.jsonl)(기준일 하루뿐이라 판단하지 않음). 돼지 부위별은 [shadow/pork_cuts.jsonl](shadow/pork_cuts.jsonl), 한우·돼지 일별은 [shadow/beef_daily.jsonl](shadow/beef_daily.jsonl), [shadow/pork_daily.jsonl](shadow/pork_daily.jsonl). 축산은 채점된 것이 아직 없음 |

## 끝난 것

02 기간별 정확도, 05 경락가·거래량 선행(정식), 07 사과·배 등급별·크기별 물량, 06 월보 재고·출하, 10 방향 확률, 08 산지 냉해, 11 급등락, 12 구매 비용, 14 유출·과적합 검사.

## 보류(자료 부족)

배 120일 넘는 예측, 배 월보 90일·다음 달, 사과 180일, 돼지 부위별 시차(삼겹살·목심·앞다리·갈비).

## 자료

| 자료 | 마지막 날 | 상태 |
|---|---|---|
| aT 일별 도매가(raw/region_price) | 2026-12-29 | 있음 |
| 가락시장 경매 결과(raw/seoul_auction) | 2026-11-30 | 있음. 다음 달 초에 한 파일씩 늘어남 |
| 농업관측센터 월보(krei_reports.csv) | 2026-12 | 있음. PDF 원본은 다시 받을 수 있어 보관하지 않음 |
| 정산정보 양파·마늘·사과·배(raw/mafra_settlement) | 2026-12-17 | 있음. 2020년부터 |
| 농업기상 사과·배 산지(raw/agri_weather_fruit) | 2026-05-31 | 있음. 2011년부터, 2~5월 하루 최저·평균 |
| 사과 만개일(raw/apple_growth) | 2026 | 있음. 2000년부터, 품종 이름 없음 |
| NOAA 시간별 기온(raw/isd), 원/유로(raw/fred) | 2025-04, 2026-11 | 있음 |
| 축산 일별 경락가 | 2026-12-29 | 한우 거세 2023년부터, 돼지 탕박 2019-07부터 있음(raw/ekape_auction_recent). 2015~2022년(돼지는 2019-06까지)은 "전체" 구분(raw/ekape_auction) |

자료와 결과 csv는 `/mnt/project-files/data`의 `raw/`와 `processed/research-r2/`에 있다.

## 돌리기

네트워크 폴더가 느리므로 `raw`와 1차 결과를 로컬로 복사한 뒤 돌린다. 전체 약 6분.

```bash
D=data; R1=$D/processed/research-r1; O=$D/processed/research-r2
python scripts/research/r2/run_all.py --data-dir $D --r1 $R1 --out $O                        # 전체
python scripts/research/r2/run_all.py --data-dir $D --r1 $R1 --out $O --only livestock_formal record
python scripts/research/r2/run_all.py --data-dir $D --r1 $R1 --out $O --shadow               # 채점하고 새 예측 남기기
# 한우·돼지 새 예측만: 결과 csv는 임시 폴더로 보내 굳힌 채점을 건드리지 않는다
python scripts/research/r2/livestock_formal.py --data-dir $D --monthly $D/processed/research-r3/livestock_monthly_predictions.csv --items beef pork --out /tmp/new --shadow docs/research/round2/shadow
python -m pytest tests/test_research_r2.py
```

월보는 `fetch_krei.py`로 받고 `krei_reports.py`로 뽑는다(문자 인식에 시간이 걸려 전체 실행에는 넣지 않았다).

## 남은 제약

- 이 환경에서 공공데이터포털(apis.data.go.kr) 접속이 끊긴다. 기상청·농진청·KAMIS는 접속이 막혀 있다.
- 2024년 9월부터 가락시장 파일에 품종 이름이 없고 줄 수가 줄었다.
- 정산정보에 새 해를 넣으면 튀는 값을 거르는 기준이 조금 바뀌어 2022년 탐색 점수가 0.02%p 안에서 달라진다. 기록은 처음 값을 둔다.
- 자료가 고쳐진 날짜를 알 수 없어 "당시 값"을 완전히 되살리지 못한다.

## 사용자가 정할 것

- Shadow의 정기 실행 등록(지금은 손으로 돌린다).
