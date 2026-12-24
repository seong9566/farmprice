# 특징 목록 (4차)

원본은 [feature_registry.csv](feature_registry.csv)다. '아는 때'는 예측에 쓸 수 있게 되는 때다.

| 묶음 | 특징 | 뜻 | 자료 | 아는 때 | 쓴 후보 | 결과 |
|---|---|---|---|---|---|---|
| 당월 | seen·total | 이번 달 조사된 날 수와 가격의 합(품종별) | aT 일별 도매가 | 그날 저녁 | now_ridge·m_last·mtd7 | 이번 달 개선의 대부분 |
| 당월 | left·share_left | 남은 예상 조사일(평일에서 알려진 공휴일을 뺌) | 달력 | 늘 | now_ridge·m_last·mtd7 | 3160일 중 3068일 정확 |
| 당월 | ma3·ma7·ma14 | 최근 평균과 오늘 가격의 차이 | aT 일별 도매가 | 그날 저녁 | now_ridge | 7일 평균만 쓰면 최근 가격보다 나쁨 |
| 당월 | trend | 14일 기울기의 절반을 남은 날로 이은 값 | aT 일별 도매가 | 그날 저녁 | now_ridge·m_trend | 단독으로는 탈락 |
| 당월 | usual | 지난 5년 같은 때 남은 날의 움직임 | aT 일별 도매가 | 그 달이 끝난 뒤 | now_ridge·m_season | 단독으로는 탈락 |
| 당월 | dow | 요일별 움직임(지난 2년) | aT 일별 도매가 | 그날 저녁 | m_dow | 차이 없음 |
| 단기 | chg1~chg90 | 1·3·7·14·30·60·90일 변화 | aT 일별 도매가 | 그날 저녁 | ridge·lgbm·stack | 재료로 씀 |
| 단기 | vs_ma7·vs_ma30·vs_normal | 평균과 평년 대비 | aT 일별 도매가 | 그날 저녁 | ridge·lgbm·stack | 재료로 씀 |
| 단기 | grade_gap·seoul_gap·city_spread·vol30 | 상품과 중품 차이·서울 차이·도시 차이·변동성 | aT 일별 도매가 | 그날 저녁 | ridge·lgbm·stack | 재료로 씀 |
| 단기 | oper_gap | 운영 값과 오늘 가격의 차이 | 운영 모델 | 그날 화면에 있던 값 | stack·목표 변수 시험 | 재료로 씀 |
| 단기 | w0~w11·almon0~2 | 최근 12주의 주별 변화와 매끄러운 무게(MIDAS) | aT 일별 도매가 | 그날 저녁 | midas·umidas | 탈락 |
| 공간 | gap0~4·c7_0~4·c14_0~4 | 도시별 격차와 7·14일 변화 | aT 일별 도매가(도시) | 그날 저녁 | city_ridge | 탈락 |
| 월 | now_vs_normal·now_vs_oper·goal_normal_vs_oper | 현재 가격·운영·평년의 차이 | aT 월 도매가·축평원 경락가 | 다음 달 초 | resid_panel | 탈락 |
| 월 | supply_vs_oper | 생산 계산값과 운영의 차이 | KOSIS·농업관측 | 운영 코드의 발표 규칙 | resid_panel | 탈락 |
| 월 | chg1·chg3·chg12·normal_x_h·season | 월 움직임과 거리 | 월 가격 | 다음 달 초 | resid_panel·gate | 탈락 |
| 생산 | area_ha·yield_kg_10a·production_t | 월보의 재배면적과 예상 단수 | KREI 농업관측 월보 | 발표일 | rev_prod | 새로 뽑음. 탈락 |
| 생산 | revision·acceleration·persistence | 앞 월보 대비 수정률·가속·연속 | KREI 농업관측 월보 | 발표일 | rev_ridge | 새로 뽑음. 탈락 |
| 이탈 | slaughter_yoy·stock_yoy·imports_yoy | 도축·재고·수입의 전년 대비 | 축산물 유통 통계·관세청 | 한 달 늦게 | gate(돼지·한우) | 돼지 방향만 조금 |
| 이탈 | season_rate·season_size·last_break·vol12 | 계절 규칙이 틀린 빈도·크기·최근 이탈·변동성 | 월 가격 | 다음 달 초 | gate | 돼지 방향만 조금 |
| 저장 | storage_cost·rate·shrink | 창고비 7.5원/kg/월·연 4%·감모율 | storage_cost.csv·월보·가정 | 늘 | carry | 탈락 |
| 위험 | disagree·far | 모델 사이 불일치·평년에서 먼 정도 | 월 예측들 | 다음 달 초 | risk | AUC 0.47. 쓸모없음 |
