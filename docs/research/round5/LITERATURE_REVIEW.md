# 5차 문헌 조사

2026-12-24. 검색으로 제목과 출처를 확인한 것만 적었다. 본문을 직접 읽지 못한 것은 "본문 미확인"으로 적었고, 성능 수치는 확인하지 못해 비워 두었다. 1~4차 문헌 목록은 각 차수 문서에 있다.

| 제목 | 저자·연도 | 출처 | 본문 확인 | 내용(아는 범위) | FARMPRICE 적용 | 구현과 결과 |
|---|---|---|---|---|---|---|
| Intercept Corrections and Structural Change | Clements, Hendry (1996), Journal of Applied Econometrics 11(5) 475-494 | https://econpapers.repec.org/RePEc:jae:japmet:v:11:y:1996:i:5:p:475-94 | 초록 수준 | 최근 예측 오차를 다음 예측에 더하는 보정이 구조 변화 뒤의 치우침을 줄인다 | 당월 보정의 이론 근거 | 구현. 돼지 9.35에서 8.64, 한우 3.55에서 3.24 |
| Composite and Outlook Forecast Accuracy | Colino, Irwin, Garcia, Etienne (Journal of Agricultural and Resource Economics, 37권) | https://ageconsearch.umn.edu/record/134270 | 본문 미확인 | 돼지 가격 전망을 선물, 시계열, 전문가 전망과 섞어 정확도를 견줌 | 한국에는 돼지 선물이 없어 선물 부분은 쓸 수 없음. 운영과 일별 신호를 섞는 방향은 같음 | 섞기(mix4)를 보조로 시험. 돼지 7.56에서 6.67(EXPERIMENTAL, 표본이 다름) |
| Competitive Storage and Commodity Price Dynamics | Deaton, Laroque (1996), Journal of Political Economy | https://www.princeton.edu/~deaton/downloads/Competitive_Storage_and_Commodity_Price_Dynamics.pdf | 본문 미확인 | 저장 가능한 상품의 가격은 재고가 바닥날 때 급등하고, 저장이 가격의 이어짐을 만든다 | 양파·마늘 구조식의 근거. 달마다 재고 자료가 없어 그대로 세우지 못함 | 문턱·비대칭 탄력성으로 흉내 냄. 탈락 |
| The empirical relevance of the competitive storage model | Cafiero, Bobenrieth, Bobenrieth, Wright | https://hal.archives-ouvertes.fr/hal-00631675 | 본문 미확인 | 저장 모형이 실제 가격의 이어짐을 설명하는지 다시 추정 | 위와 같음 | 구현하지 않음 |
| Democratising Agricultural Commodity Price Forecasting: The AGRICAF Approach | arXiv 2410.20363 | https://arxiv.org/abs/2410.20363 | 본문 미확인 | 공개 자료로 농산물 가격을 예측하는 틀 | 참고만 | 구현하지 않음 |

조사하지 못한 주제: 환율 전가, 돼지 주기 모형, 예측 조정(reconciliation), 혼합 주기 모형의 최근 연구. 4차에서 MIDAS는 이미 탈락했다.
