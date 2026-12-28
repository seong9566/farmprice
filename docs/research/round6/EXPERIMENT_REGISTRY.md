# 실험 목록

전체 줄은 묶음의 `data/experiments_r6.csv`와 `.jsonl`에 있다. **비교 3,472줄은 방법 106가지를 품목, 거리, 표본별로 센 것이고 독립 실험의 수가 아니다.** 미리 정한 주 후보는 43줄이다.

| 묶음 | 비교 줄 | 주 후보 | 감사 뒤 판정 |
|---|---:|---|---|
| ADAPT 날짜별 적응 | 2,547 | `adapt_smooth`, `fixed_share` | 배 `adapt_smooth`만 BACKTEST_PASSED(단서). 양파·깐마늘·돼지 EXPERIMENTAL, 사과·한우 REJECTED. `fixed_share`는 깐마늘·사과·배 EXPERIMENTAL, 나머지 REJECTED |
| SHOCK 충격 분해 | 270 | `shock2` | 돼지, 한우 REJECTED |
| REV 수정 이력 | 196 | `rev_corr` | 일곱 품목 REJECTED |
| LONG 장기 구조 | 224 | `level_shape` | 일곱 품목 REJECTED |
| ONION | 51 | `onion_conflict` | 12월, 1~3월 모두 REJECTED(켜지지 않음) |
| WX 기상 | 120 | `wx_adj` | 다섯 품목 REJECTED |
| KREI 월보 사건 | 48 | `krei_event` | 네 품목 REJECTED |
| FX 환율·국제 | 16 | `fx_adj` | 돼지, 한우 REJECTED |
| UNC 범위(따로 셈) | - | `aci_scaled` 한우 80% | REJECTED(포함률 74.7%, 구간 점수도 짐) |
| BUY 구매(따로 셈) | - | 적응형 예측을 쓴 구매 | 절감 확인 안 됨 |
| 새 구간 | 304 | 돼지 `adapt_smooth`, `fixed_share`, `shock2`, `S_last` | 넷 모두 "방향만 맞음" |
| 한우 재확인(거세, 36달) | - | `mtd_05`, `adapt_smooth` | 둘 다 확인됨(4.05에서 3.19, 3.25). 적응의 추가 이득 없음 |

감사 전 표에서는 BACKTEST_PASSED가 3줄이었다(돼지 `adapt_smooth`, `shock2`, 배 `adapt_smooth`). 감사 뒤 배 하나만 남았다. 전체 판정은 REJECTED 2,726, EXPERIMENTAL 743, BACKTEST_PASSED 3(감사 전 표 기준)이다. 두 표의 칸은 `decision`(감사 전)과 `final_after_audit`(감사 뒤)다.

`SHADOW_VALIDATED`, `INDEPENDENT_VERIFIED`는 하나도 없다. 실제 정답을 넣은 계산은 `ORACLE_DIAGNOSTIC`으로만 적었고 채택 대상이 아니다.
