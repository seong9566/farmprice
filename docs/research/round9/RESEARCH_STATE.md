# 9차 연구 상태

2026-12-28. 이어서 할 때 여기서 시작합니다. 계획과 바꾼 것은 [RESEARCH_PLAN_R9.md](RESEARCH_PLAN_R9.md), 결과는 [FARMPRICE_R9_COMPREHENSIVE_REPORT.md](FARMPRICE_R9_COMPREHENSIVE_REPORT.md), 방법·자료는 [FARMPRICE_R9_SUPPORT_DOCS.md](FARMPRICE_R9_SUPPORT_DOCS.md), 감사는 [FARMPRICE_R9_INDEPENDENT_AUDIT.md](FARMPRICE_R9_INDEPENDENT_AUDIT.md).

## 끝난 것

- 새 자료 수집(농업관측 월보 2010~2026, 가락 반입 물량 2018~2026, 마늘 산지공판장, KOSIS 면적·생산량·사육 마릿수), 공급 예측, 가격 모델 13개 기간, 급등락, 품종 전환, 부위별, 환율, 경제 모의, 독립 감사와 결함 수정 뒤 전체 재학습, 실전 기록.
- 운영 코드, 화면, 예약 실행은 바꾸지 않았습니다.

## 결과 한 줄씩

- 9차 결합 `r9`는 8차 전역 모델과 품목별 릿지보다 고르게 낫지만, 정답을 본 뒤 고른 1~8차 최고와는 비슷하거나 집니다. 기존 품목의 새 목표 달성은 사실상 없습니다(한우 23일 기준 다음 달은 기존 모델도 이미 달성).
- 돼지 부위별 도매가 `avg9`: 말일 2.59 → 2.20%(경계선), 23일 3.30 → 3.00%.
- 공급 예측은 최근 값·작년 값보다 낫지만 가격 오차를 평균적으로 줄이지 못했습니다. 실제 물량을 넣으면 과채류에서 크게 줄어듭니다.
- 탈락: `r9s`(급등락 확률로 점 예측 옮기기), 연간 결합, 배추·무의 전환 처리.

## 다음에 할 일

1. 실전 채점: `live9.py score`. 1·3일 뒤는 2026년 말, 7일 뒤는 2027-01 초, 30일 뒤 1월 하순, 다음 달 2월 초.
2. aT 출하예측(15141815)이 품목마다 같은 값인 까닭을 aT에 묻기. 고쳐지면 날마다 저장(예약 승인 필요).
3. 가락 밖 다섯 도매시장 물량(2018~2024-02)을 회사 Mac에서 받아 전국 반입 만들기(약 이틀, 하루 호출 한도 있음).
4. 과채류 산지의 2~4주 출하 예정을 구할 수 있는지 알아보기(협의 필요).
5. 석 달 실전 뒤 한우, 돼지 부위, 쌀, 배를 화면에 넣을지 현성이 정함.

## 되풀이하지 않을 것

- 급등락 확률이 높을 때 점 예측을 옮기기(8차의 늘 섞기도 탈락).
- 가락 한 곳의 물량·정산가, 월보 전망, Chronos-2를 전역 나무 모델에 특징으로 더하기만 하는 것. 평균 기여 0.
- 무게를 배우는 결합(`r9w`), 연간 결합 후보.
- 배추·무·대파의 월보 출하 전망을 가락 반입의 신호로 쓰기(방향이 거꾸로).
- 양파·마늘 수입량을 월별로 예측하기.
- 출하예측 15141815의 과거 값 찾기(조회되지 않음).

## 다시 돌리는 순서

`<w>`는 작업 폴더, `<k>`는 8차 작업 폴더(`series8.parquet`, `pred8.parquet` 등이 있어야 함), `<d>`는 `data`. 원자료는 프로젝트 파일 `data/raw/{garak_volume,kosis_r9,krei_outlook,kamis_wholesale_all}`에 있습니다. 각 파일의 머리말에 자세한 사용법이 있습니다.

```
cd scripts/research/r9
python auction9.py --garak … --series <k>/series8.parquet --out <w>/auction9.parquet
python krei9.py …; python supply9.py …; python arrive9.py …; python fm9.py …      # 월보, 물량, 반입 예측, 시계열 AI
python frame9.py …                                          # 특징 표
python model9.py --work <w> --targets d7 d30 m1 m3 m0 m6 d1 d3 d14 a7 a30 m2 m12   # CPU 4개에서 약 30분, 다른 일과 함께 돌리지 않는다
python score9.py --work <w> --r8 <k> --period dev           # choice9.csv는 계획 11절의 것으로 고정. 다시 고르지 않는다
python score9.py --work <w> --r8 <k> --period head
python range9.py / trans9.py / spike9.py                    # dev 다음 head
python cuts9.py …; python fx9.py …; python national9.py …; python definition9.py …
python value9.py --work <w>; python econ9.py …; python drivers9.py --work <w>; python extra9.py --work <w> --r8 <k>
python live9.py record …; python live9.py score …
python report9.py …; python write9.py --work <w> --r8 <k>   # 본문은 report_template.md, support_template.md를 고친다
python bundle9.py --work <w> --r8 <k> --to <묶음 폴더>
```
