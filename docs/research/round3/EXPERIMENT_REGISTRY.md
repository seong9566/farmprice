# 실험 목록 (3차)

기록 파일 [experiments_r3.jsonl](experiments_r3.jsonl) 971줄. 한 줄이 품목 × 대상 × 방법 × 기준 한 조합이고, 칸은 지침 23절의 27개다. 이 문서는 `bundle_r3.py`가 만든다.

줄 수와 가설 수는 다르다. 독립된 가설 묶음은 15개다. 주 후보가 아닌 방법은 통과 조건을 채워도 EXPERIMENTAL로만 적는다(여러 개 중 좋은 것을 고르는 일을 막기 위해).

## 묶음별 판정

| 묶음 | BACKTEST_PASSED | BASELINE | EXPERIMENTAL | INCONCLUSIVE | INDEPENDENTLY_CONFIRMED | REJECTED | SHADOW | 합계 |
|---|---|---|---|---|---|---|---|---|
| R3-BASE | 0 | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| R3-BUY | 0 | 0 | 2 | 0 | 0 | 34 | 0 | 36 |
| R3-CUT | 0 | 0 | 22 | 0 | 0 | 38 | 4 | 64 |
| R3-DIR | 0 | 0 | 4 | 0 | 0 | 9 | 0 | 13 |
| R3-FROST | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| R3-LS | 0 | 0 | 32 | 6 | 0 | 362 | 0 | 400 |
| R3-MIX | 1 | 0 | 23 | 3 | 3 | 66 | 0 | 96 |
| R3-NEW1 | 0 | 0 | 2 | 0 | 0 | 8 | 2 | 12 |
| R3-NEW2 | 0 | 0 | 0 | 0 | 0 | 12 | 0 | 12 |
| R3-NOW | 0 | 0 | 3 | 1 | 3 | 5 | 0 | 12 |
| R3-ONION | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 2 |
| R3-PI | 5 | 32 | 3 | 0 | 0 | 184 | 0 | 224 |
| R3-POOL | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 10 |
| R3-REGIME | 0 | 0 | 1 | 0 | 0 | 79 | 0 | 80 |
| R3-STOCK | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| 합계 | 6 | 40 | 92 | 11 | 6 | 810 | 6 | 971 |

## 묶음별 가설

| 묶음 | 가설(첫 줄) |
|---|---|
| R3-BASE | 운영 모델의 연말 고정 예측을 운영 코드로 다시 만든다(한우·돼지는 12월 목표 포함) |
| R3-BUY | 예측을 보고 사면 재고 기준 전략과 가격만 보는 전략을 모두 1% 이상 이긴다(가상 사업자) |
| R3-CUT | 돼지 경락가의 변화가 시차를 두고 부위별 가격에 닿는 것을 쓰면 비율 방식보다 낫다 |
| R3-DIR | 1차의 월별 방향 확률이 같은 예측의 계절 규칙보다 더 안다 |
| R3-FROST | 냉해 지수가 그때까지의 상위 1/3을 넘은 해에만 생산을 줄여 잡으면 4·5월에 본 햇사과 예측이 나아진다 |
| R3-LS | 일별 경락가 변화율과 경매 마릿수로 배운 릿지가 현재 가격과 운영 월 예측을 모두 이긴다 |
| R3-MIX | 운영 값(월중 갱신 포함)과 일별 모델을 반씩 섞으면 운영 단독보다 낫다 |
| R3-NEW1 | 운영, 일별 모델, 일별 Chronos-2의 평균 |
| R3-NEW2 | 돼지 운영 월 예측과 일별 릿지의 평균이 둘 다보다 낫다 |
| R3-NOW | 지나간 날의 가격 합과 남은 날의 추정으로 이번 달 평균을 어림하면 최근 7일 방식보다 낫다 |
| R3-ONION | 11월 가격이 평년과 문턱 이상 다를 때만 1~6월 예측을 평년 쪽으로 되돌린다 |
| R3-PI | 정답이 나온 지난 오차로 만든 80% 범위가 실제로 77~83%를 담고 폭이 더 좁다 |
| R3-POOL | 묶음 안 품목의 탄력성을 경험적 베이즈로 나눠 쓴다 |
| R3-REGIME | 가격 상태(부족·보통·과잉)마다 따로 배운 릿지가 현재 가격과 하나짜리 릿지를 모두 이긴다 |
| R3-STOCK | 가을 가락시장 거래량이 앞선 해보다 많으면 이듬해 1~3월 가격이 덜 오른다(탐색) |

## 탈락이 아닌 주 후보

| experiment_id | 품목 | 대상 | 방법 | 기준 | 건수 | 독립 구간 | 개선(%p) | 상대 개선 | 판정 |
|---|---|---|---|---|---|---|---|---|---|
| R3-MIX-ONION-current_month-mix50 | onion | current_month | mix50 | oper | 234.000 | 56.000 | 0.770 | 0.172 | INDEPENDENTLY_CONFIRMED |
| R3-MIX-APPLE-current_month-mix50 | apple | current_month | mix50 | oper | 174.000 | 44.000 | 0.351 | 0.126 | INCONCLUSIVE |
| R3-MIX-ONION-next_calendar_month-mix50 | onion | next_calendar_month | mix50 | oper | 230.000 | 55.000 | 1.863 | 0.178 | INDEPENDENTLY_CONFIRMED |
| R3-MIX-GARLIC-next_calendar_month-mix50 | garlic | next_calendar_month | mix50 | oper | 230.000 | 55.000 | 0.388 | 0.143 | BACKTEST_PASSED |
| R3-MIX-APPLE-next_calendar_month-mix50 | apple | next_calendar_month | mix50 | oper | 166.000 | 41.000 | 1.258 | 0.151 | INCONCLUSIVE |
| R3-MIX-GARLIC-month_2-mix50 | garlic | month_2 | mix50 | oper | 210.000 | 28.000 | 0.789 | 0.151 | INDEPENDENTLY_CONFIRMED |
| R3-MIX-GARLIC-month_3-mix50 | garlic | month_3 | mix50 | oper | 190.000 | 18.000 | 0.725 | 0.114 | INCONCLUSIVE |
| R3-NOW-ONION-current_month-mtd | onion | current_month | mtd | oper | 234.000 | 56.000 | 2.090 | 0.468 | INDEPENDENTLY_CONFIRMED |
| R3-NOW-GARLIC-current_month-mtd | garlic | current_month | mtd | oper | 234.000 | 56.000 | 0.411 | 0.469 | INDEPENDENTLY_CONFIRMED |
| R3-NOW-APPLE-current_month-mtd | apple | current_month | mtd | oper | 174.000 | 44.000 | 1.144 | 0.411 | INCONCLUSIVE |
| R3-NOW-PEAR-current_month-mtd | pear | current_month | mtd | oper | 213.000 | 51.000 | 5.055 | 0.719 | INDEPENDENTLY_CONFIRMED |
| R3-NEW1-ONION-next_calendar_month-tri_mix | onion | next_calendar_month | tri_mix | oper | 230.000 | 55.000 | 1.960 | 0.187 | SHADOW |
| R3-NEW1-GARLIC-next_calendar_month-tri_mix | garlic | next_calendar_month | tri_mix | oper | 230.000 | 55.000 | 0.395 | 0.145 | SHADOW |
| R3-LS-BEEF-d30-ridge_heads-vs-B0_last | beef | d30 | ridge_heads | B0_last | 115.000 | 7.000 | 1.202 | 0.318 | INCONCLUSIVE |
| R3-LS-BEEF-d30-ridge_heads-vs-B5_oper | beef | d30 | ridge_heads | B5_oper | 115.000 | 7.000 | 1.074 | 0.294 | INCONCLUSIVE |
| R3-LS-BEEF-avg30-ridge_heads-vs-B0_last | beef | avg30 | ridge_heads | B0_last | 120.000 | 8.000 | 0.546 | 0.220 | INCONCLUSIVE |
| R3-LS-BEEF-avg30-ridge_heads-vs-B5_oper | beef | avg30 | ridge_heads | B5_oper | 120.000 | 8.000 | 1.049 | 0.351 | INCONCLUSIVE |
| R3-LS-BEEF-next_month-ridge_heads-vs-B0_last | beef | next_month | ridge_heads | B0_last | 120.000 | 7.000 | 1.600 | 0.462 | INCONCLUSIVE |
| R3-LS-BEEF-next_month-ridge_heads-vs-B5_oper | beef | next_month | ridge_heads | B5_oper | 120.000 | 7.000 | 1.504 | 0.447 | INCONCLUSIVE |
| R3-PI-ONION-d1-conformal_vol | onion | d1 | conformal_vol | resid_all | 1,203.000 |  |  | 0.062 | BACKTEST_PASSED |
| R3-PI-ONION-d3-conformal_vol | onion | d3 | conformal_vol | resid_all | 1,193.000 |  |  | 0.076 | BACKTEST_PASSED |
| R3-PI-ONION-d7-conformal_vol | onion | d7 | conformal_vol | resid_all | 1,202.000 |  |  | 0.067 | BACKTEST_PASSED |
| R3-PI-ONION-d14-conformal_vol | onion | d14 | conformal_vol | resid_all | 1,197.000 |  |  | 0.050 | BACKTEST_PASSED |
| R3-PI-ONION-avg7-conformal_vol | onion | avg7 | conformal_vol | resid_all | 1,190.000 |  |  | 0.070 | BACKTEST_PASSED |
| R3-CUT-consumer-목심-h2-4(화면)-ecm | pork | 목심 h2-4(화면) | ecm | by_part | 213.000 |  | 1.284 | 0.203 | SHADOW |
| R3-CUT-consumer-목심-h1-ecm | pork | 목심 h1 | ecm | by_part | 71.000 |  | 1.116 | 0.301 | SHADOW |
| R3-CUT-consumer-앞다리-h1-ecm | pork | 앞다리 h1 | ecm | by_part | 71.000 |  | 0.474 | 0.160 | SHADOW |
| R3-CUT-pack-앞다리-h1-ecm | pork | 앞다리 h1 | ecm | by_part | 67.000 |  | 0.839 | 0.227 | SHADOW |
| R3-STOCK-ONION-ship_pace | onion |  | ship_pace |  | 5.000 |  |  |  | INCONCLUSIVE |

## 탈락 까닭(여러 까닭이 한 줄에 함께 있을 수 있음)

| 탈락 까닭 | 건수 |
|---|---|
| 90% 구간이 0을 넘음 | 398 |
| 0.3%p 미만 | 329 |
| 상대 개선 5% 미만 | 304 |
| 나아진 해가 모자람 | 300 |
| 포함률 77~83%, 해마다 70~90%, WIS 2% 개선 가운데 채우지 못한 것이 있음 | 184 |
| 큰 오차가 5% 넘게 나빠짐 | 132 |
| 고르는 기간에 기준보다 나쁨 | 90 |
| 표본이나 독립 구간이 모자람 | 61 |
| (적지 않음) | 44 |
| 두 기준 전략을 모두 1% 이상, 5년 중 4년 이기지 못함 | 34 |
| 0.3%p·해의 4/5·현재 가격보다 나음 가운데 채우지 못한 것이 있음 | 21 |
| 더 단순한 방법이 나음 | 12 |

## 새 시험을 하기 전에

`registry.tried(품목, 대상, 방법)`이 1·2·3차 기록에서 같은 조건을 찾아 준다. 같은 조건의 탈락 시험은 되풀이하지 않는다.

