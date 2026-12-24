# 5차 연구 상태

마지막 갱신 2026-12-24. 지시문은 현성이 스레드 "시세 예측 5차 연구하기"에 준 FARMPRICE R5(31개 절)다. 처음에는 11절에서 끊겨 왔고 최종 채점 뒤에 전문이 왔다. 그 사정과 뒤에 더한 일은 계획서의 덧붙임 2에 있다.

## 지금 상태

- 계획과 기준: [RESEARCH_PLAN_R5.md](RESEARCH_PLAN_R5.md) (채점 전에 커밋 21428b3, 덧붙임 둘).
- 결과 보고: [FARMPRICE_R5_COMPREHENSIVE_REPORT.md](FARMPRICE_R5_COMPREHENSIVE_REPORT.md). 감사: [INDEPENDENT_AUDIT.md](INDEPENDENT_AUDIT.md).
- 코드 `scripts/research/r5/`, 시험 `tests/test_research_r5.py`(11개 통과).
- 운영 코드, 공개 화면, 예약 실행은 바꾸지 않았다.

## 결과 한 줄씩

- 통과(BACKTEST_PASSED, 실전 기록 시작): 한우·돼지 다음 달 당월 보정(계수 0.5). 돼지 9.35에서 8.64, 한우 3.55에서 3.24. 최근 구간에서 약하고 20일 이후에만 뚜렷하다. Holm 뒤 유의하지 않다.
- 규칙상 통과지만 권하지 않음: 한우 30일 릿지(7일 평균과 같음).
- 탈락: 농산물 당월 보정, 재출발(배는 운영만 이김), 배운 계수·칼만, 시장 상태 섞기, 수급 구조식과 변형, 사육·수입 단가, 통마늘 따라가기, 품종 전환 달 보정.
- 연간 고정 예측은 일곱 품목 모두 그대로. 다음 달 목표도 모두 미달.

## 다음에 할 일

1. 2027-01-03 뒤 `python scripts/research/r5/live5.py score --data-dir data` (3·4차 기록 채점도 같은 날).
2. 달마다 22일 무렵 `live5.py snapshot`으로 기록을 잇는다. 예약 실행은 현성 승인 뒤에만 등록한다.
3. 축평원 일별(한우 2023~2025, 돼지 2022-08~2025-01)이 오면 `dl/`에 두고 같은 순서로 다시 채점한다. 그때 견줄 것을 미리 적는다: 주 후보 `mtd_05`, 보조 `S_last`(마지막 가격으로 보정), 기준일은 20일 이후와 그 앞을 나눠서.
4. 30일 후보를 다시 볼 때는 7일 평균과 30일 평균을 반드시 이겨야 할 기준에 넣는다.

## 다시 돌리는 순서

작업 폴더에 `data/`(프로젝트 자료), `dl/`(축평원 최근 일별), 협회 일별(`fetch_kmta_daily.py`로 받은 jsonl), 4차 결과 폴더가 있어야 한다.

```
python scripts/research/r5/fix4.py ...            # 4차 지적 재현
python scripts/research/r5/dyn_ls.py inputs ...   # 그다음 Chronos-2 환경에서 ai, 다시 build
python scripts/research/r5/crops5.py ...
python scripts/research/r5/daily_ls.py ...
python scripts/research/r5/regime5.py ...
python scripts/research/r5/supply5.py ...
python scripts/research/r5/score5.py ...          # judge.csv 등
python scripts/research/r5/defects5.py ...
python scripts/research/r5/extra5.py ...          # 덧붙임 2의 탐색 계산
python scripts/research/r5/charts5.py --out <결과> --to docs/research/round5/charts
python scripts/research/r5/bundle5.py --out <결과> --to <묶음 폴더>
```

각 파일 머리말에 인자가 있다. 전체는 4코어에서 5분쯤 걸린다.

## 주의

- 협회 일별 원값은 이용 조건을 확인하지 못해 저장소와 묶음에 넣지 않는다. 다봄은 자동 수집 금지다.
- 한우 일별은 구간마다 정의가 다르다(협회 화면 전체, 축평원 전체, 축평원 거세). 지난달 공식값과의 비율로 수준을 맞춘다.
- 2013~2026년은 여러 차수에서 거듭 쓴 구간이다. 새 결과를 "독립 검증"이라고 쓰지 않는다.
- 되풀이하지 말 것은 종합 보고서 맨 끝 15번 답에 있다.
