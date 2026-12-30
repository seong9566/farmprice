# 7차 연구 상태 (2026-12-28)

지침은 7차 지시문(스레드 "시세 예측 7차 연구하기"). 계획과 기준은 [RESEARCH_PLAN_R7.md](RESEARCH_PLAN_R7.md)(채점 전 커밋, 덧붙임 2는 채점 뒤 바꾼 것). 결과는 [FARMPRICE_R7_COMPREHENSIVE_REPORT.md](FARMPRICE_R7_COMPREHENSIVE_REPORT.md), 감사는 [INDEPENDENT_AUDIT.md](INDEPENDENT_AUDIT.md).

## 한 일

1. 1~6차 최고 후보를 같은 표본·같은 정의로 다시 채점했다(기록과 0.1%p 안에서 일치).
2. 품목 × 대상마다 하나의 걷는 창 결합 `r7_stack`을 만들었다. 전문가는 현재 가격, 7일 평균, 계절, 릿지, 나무 모델, 시계열 기반 모델 세 종(Chronos-2, TimesFM 2.5, Toto 2.0).
3. 대표 기간(정답 2022-01~2026-11, 한우 2023-04~)에서 한 번 채점했다.
4. 범위·방향·급등락 확률, 구매 모의, 한계 진단, 누수 점검, 독립 감사, 실전 기록 40건.

## 결과 요약

- 목표 MAPE는 전체 기준일로는 한 칸도 닿지 못했다. 23일·말일 보기에서 다섯 칸이 목표 안이다(깐마늘·양파·배 다음 달 말일, 한우 다음 달 23일·말일). 한우는 2차 릿지의 점수다.
- 새로 확인된 것: 돼지 7일 뒤 3.57→3.21, 30일 뒤 8.22→6.08, 6개월 뒤 6.72→6.06(모두 Holm 뒤에도 유의). 한우 7일 뒤 2.57→2.29는 규칙상 통과이나 보정 뒤 유의하지 않다.
- 농산물은 4차 결합과 같거나 조금 나쁘다. 시계열 기반 모델은 결합에 기여가 없다. 낮춘 점 예측(H3)은 탈락, 범위(H4)는 33칸 가운데 17칸만 포함률 통과, 구매 절감은 확인되지 않았다.
- 운영 코드는 바꾸지 않았다.

## 다시 돌리는 법

작업 폴더에 `data/`(프로젝트 자료)와 `out/r7/`을 두고:

```
python scripts/research/r7/frame7.py --data-dir data --out out/r7
python scripts/research/r7/fm7.py inputs --data-dir data --out out/r7
(별도 환경, HF_HUB_DISABLE_XET=1) python scripts/research/r7/fm7.py run --out out/r7      # CPU 4개에서 약 2시간
OMP_NUM_THREADS=1 python scripts/research/r7/model7.py --out out/r7
python scripts/research/r7/score7.py --out out/r7 --data-dir data
python scripts/research/r7/unc7.py --out out/r7
python scripts/research/r7/buy7.py --data-dir data --out out/r7
python scripts/research/r7/limit7.py --out out/r7 --data-dir data
python scripts/research/r7/final7.py --out out/r7 --data-dir data
python scripts/research/r7/leak7.py frame --data-dir data --out out/r7
python scripts/research/r7/leak7.py model --out out/r7 --work out/leak
python scripts/research/r7/live7.py card --out out/r7
python scripts/research/r7/charts7.py --out out/r7 --to docs/research/round7/charts
python scripts/research/r7/bundle7.py --out out/r7 --data-dir data --to <폴더>
```

## 다음에 할 일

- 실전 기록 채점: 7일 뒤 예측은 2027-01-02 뒤, 30일 뒤는 2027-01-25 뒤, 다음 달은 2027-02-03 뒤에 `live7.py score --data-dir data`. 예약 실행은 등록하지 않았다(현성 승인 필요).
- 현성이 정할 것: 돼지·한우 단기(7일·30일) 예측을 화면에 넣을지, 한우 다음 달을 2차 릿지로 바꿀지. 권고는 실전 기록을 석 달 본 뒤 결정.
- 되풀이하지 말 것: 일별 가격을 준 시계열 기반 모델을 결합에 넣기(기여 없음), MAPE에 맞춰 낮춘 점 예측, 한우·돼지 다음 달에 운영 오차 릿지·나무 결합(6차 Stacking·2차 릿지와 같거나 나쁨), 농산물 7일·30일에 4차 결합 위에 덧결합.
- 해 볼 만한 것: 한우 다음 달에 2차 릿지를 전문가로 넣은 결합(이번에는 넣지 않았다. 넣는다면 새 계획으로), 돼지 30일 나무 모델 단독(결합보다 0.2%p 나음, 구간이 0을 넘음).
