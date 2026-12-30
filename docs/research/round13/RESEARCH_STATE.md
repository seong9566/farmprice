# 13차 연구 상태

과거 시장을 날짜순으로 다시 겪으며 예측, 채점, 학습하는 AI를 시험한 연구입니다. 기준과 가설은 [RESEARCH_PLAN_R13.md](RESEARCH_PLAN_R13.md), 결과는 [종합 보고서](FARMPRICE_R13_COMPREHENSIVE_REPORT.md)에 있습니다.

## 지금 상태

- 새로 도달한 가격 목표는 없습니다. 배 다음 달만 8.61 → 7.08%로 줄었지만 두 달에 몰려 있고 보정 p 0.334라 확정하지 않습니다. 나머지는 12차를 그대로 씁니다. 연간과 한우 3·6개월은 13차 결합이 더 나쁩니다.
- 계속 배우기의 효과는 다음 달 2~3%(목표 10%)입니다. 실패 원인 되먹임, 상태별 전문가 고르기, 수급 먼저 예측하기, 가상 시장은 가격 오차를 줄이지 못했습니다.
- 30일 급락 경보는 계절보다 사건을 많이 잡지만(71 대 50%) 울린 날의 절반만 맞습니다.
- 실전 채점 오류는 `live13.py`에서 고쳤고, 날마다의 채점은 12차 스레드의 예약 작업이 돌립니다([DAILY_LIVE](../round12/DAILY_LIVE.md)). 13차 예측 132건은 한 번 기록했습니다.
- 서비스 배포, 예약 등록, 운영 코드 변경은 하지 않았습니다.
- 비공개 결과와 실전 원장은 프로젝트 파일 `data/processed/research-r13/`, 다시보기 화면과 묶음 ZIP은 `reports/r13-comprehensive/`에 있습니다.

## 이어서 할 때

1. 2027-02-04 뒤 1월 평균 예측이 처음 채점됩니다. [실전 검증](FARMPRICE_R13_LIVE_VALIDATION.md)에 미리 적은 기준으로 2027년 1~3월을 판정합니다.
2. 매월 23일에 13차 예측을 기록하려면 `record13.py --issued <시각>`을 돌립니다. 예약은 승인이 필요합니다.
3. 새 자료(과채류 산지 2~4주 출하 예정)가 없으면 같은 가격 자료로 모델만 바꾸는 시험은 되풀이하지 않습니다.

## 되풀이하지 않을 것

[14차 제안](FARMPRICE_R13_NEXT_RESEARCH.md)의 목록을 따릅니다. 경보를 평가할 때는 이어진 경보를 묶은 정밀도를 쓰지 않습니다. 날마다 울려도 69%가 나옵니다.

## 코드(scripts/research/r13)와 실행 순서

| 순서 | 파일 | 하는 일 |
|---|---|---|
| 1 | targets13, truth13, live13 | 목표 기간의 뜻, 정답, 2~13차 원장의 통합 채점 |
| 2 | common13, base13 | 63개 가격과 특징, 공통 평가 |
| 3 | learn13, memory13, regime13, learnscore13 | 배우는 방식, 시장 기억, 시장 상태, 채점 |
| 4 | experts13, final13 (`dev, freeze, head, report`) | 전문가 고르기, 최종 결합(frozen13.json) |
| 5 | spike13 (`fit, score, bench`), risk13 | 급변 경보, 공급 위험과 경보의 값 |
| 6 | failure13 (`label, risk, feedback`) | 실패 원인, 큰 오차 위험, 되먹임 |
| 7 | state13, extra13, market13, agents13, purchase13 | 수급 예측, 연간·부위·통마늘·새 자료, 가상 시장, 구매 |
| 8 | record13, audit13 | 실전 기록, 유출 검사 |
| 9 | ladder13, charts13, replay13, write13, bundle13 | 비교표, 그림, 다시보기 화면, 보고서, 묶음 ZIP |

- 환경 변수 `FARMPRICE_W`와 `FARMPRICE_RAW`로 자료 위치를 바꿉니다. 1~12차의 중간 결과가 있어야 합니다. `OMP_NUM_THREADS=1`로 돌립니다.
- 시험: `pytest tests/test_research_r13.py`(numba가 없으면 가상 시장 시험은 건너뜀).
