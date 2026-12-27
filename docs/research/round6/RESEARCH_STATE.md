# 6차 연구 상태

마지막 갱신 2026-12-28(KST). 지시문은 현성이 스레드 "시세 예측 6차 연구하기"에 준 FARMPRICE R6(20개 절)다.

## 지금 상태

- 계획과 기준: [RESEARCH_PLAN_R6.md](RESEARCH_PLAN_R6.md) (채점 전 커밋 eb31de3, 새 구간 규칙 7c9c15c, 덧붙임 2는 감사 뒤).
- 결과: [FARMPRICE_R6_COMPREHENSIVE_REPORT.md](FARMPRICE_R6_COMPREHENSIVE_REPORT.md). 감사: [INDEPENDENT_AUDIT.md](INDEPENDENT_AUDIT.md). 담당별 상세 기록은 `notes/`.
- 운영 코드, 공개 화면, 예약 실행은 바꾸지 않았다.

## 결과 한 줄씩

- 통과(BACKTEST_PASSED): 배 다음 달 `adapt_smooth` 하나(10.61에서 7.97, 8·9월 제외). 적응 덕인지는 불확실.
- 돼지 새 구간(2022-08~2025-01, 한 번 채점): 운영 4.91, 적응형 4.54, Fixed Share 4.15, 단순식 4.61. 모두 "방향만 맞음".
- 한우 거세 일별(2023~2025)로 재확인(덧붙임 3, `confirm6.py`): 운영 4.05, 5차 `mtd_05` 3.19, `adapt_smooth` 3.25. 둘 다 확인됨. 적응의 추가 이득 없음. 2차 단기 릿지는 같은 날 2.76(탐색).
- 탈락: 충격 분해, 수정 이력, 기상, 월보 사건, 환율·국제, 장기 구조, 양파 어긋남 규칙, 한우 80% 범위 주 후보.
- 목표 오차에 닿은 품목 없음. 구매 절감 확인 안 됨.

## 다음에 할 일

1. 2027-02-03 뒤 `live6.py score`. 5차 기록은 `live5.py score`를 쓰지 말고 `live6.py`의 `evaluate`로 따로 채점한다.
2. 달마다 23일, 28일쯤 `live6.py snapshot`. 예약 실행은 현성 승인 뒤에만.
3. 한우 당월 보정(또는 단기 릿지)을 운영에 넣을지는 현성이 정한다. 한우·돼지 새 구간은 이제 모두 본 구간이니 다시 고르는 데 쓰지 않는다.
4. 앞으로 올 달로만 볼 가설: 돼지 Fixed Share·stacking, 한우 범위 CQR·rolling24, 양파 4월 `transition`, 사과 여름 강수.
5. 배·사과 8~10월 품종 전환기를 표본에 넣는 일.

## 다시 돌리는 순서

작업 폴더에 `data/`(프로젝트 자료), `dl/`(축평원 최근 일별), `data/raw/kmta_daily`(협회 일별), `data/processed/research-r4`, `new6/kmta_week`(협회 주간)가 있어야 한다. `A="--data-dir data --new dl --kmta data/raw/kmta_daily --r4 data/processed/research-r4 --out out/r6"`.

```
python scripts/research/r6/fetch_kmta_week.py get 2022-07-01 2026-01-31 --out new6/kmta_week   # 15분
python scripts/research/r6/frame6.py ...       # inputs, Chronos-2 환경에서 ai, build
python scripts/research/r6/{adapt6,shock6,rev6}.py $A
python scripts/research/r6/score6.py $A --tag main
python scripts/research/r6/holdout6.py $A --week new6/kmta_week/daily.csv
python scripts/research/r6/confirm6.py --out out/r6b --before out/r6   # 거세 일별을 --new에 넣고, --week는 돼지 줄만 남긴 파일로 frame6~score6을 다시 만든 뒤
python scripts/research/r6/{unc6,buy6,extra6}.py $A
python scripts/research/r6/{weather6,crops_data6,intl6,livestock6,long6,onion6}.py ...
python scripts/research/r6/charts6.py --out out/r6 --to docs/research/round6/charts
python scripts/research/r6/bundle6.py --out out/r6 --to <묶음 폴더>
```

각 파일 머리말에 정확한 인자가 있다. `OMP_NUM_THREADS=1`로 돌린다.

## 되풀이하지 말 것

시장 상태나 충격을 나눠 섞기, 수정 이력으로 예측값 고치기, 고정 달력 기상으로 가격 고치기, 월보 사건 보정, 환율·국제 가격 보정, 연간의 새 구조(직접·되풀이·유사 연도·주성분), 양파 "어긋나면 가격을 믿기", 두 달 앞부터 Fixed Share.

## 주의

- 협회 일별 원값, 다봄 값, 월보 원문은 저장소와 묶음에 넣지 않는다. 다봄은 자동 수집 금지다.
- 2010~2026년 월 가격은 거듭 본 구간이다. "독립 검증"이라고 쓰지 않는다.
- 배·사과는 품종 전환 달이 표본에서 빠져 있다.
