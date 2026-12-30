# 8차 연구 상태

2026-12-28. 이어서 할 때 여기서 시작합니다. 계획과 바꾼 것은 [RESEARCH_PLAN_R8.md](RESEARCH_PLAN_R8.md), 결과는 [FARMPRICE_R8_COMPREHENSIVE_REPORT.md](FARMPRICE_R8_COMPREHENSIVE_REPORT.md), 방법·자료는 [FARMPRICE_R8_SUPPORT_DOCS.md](FARMPRICE_R8_SUPPORT_DOCS.md), 감사는 [INDEPENDENT_AUDIT.md](INDEPENDENT_AUDIT.md).

## 끝난 것

- aT 일별 도매가 전 품목 수집(2010~2026, 228만 행), 63개 줄, 전역 모델, 기존 품목·신규 품목·품종 채점, 전환·연간·급등락·한계 공식·부위별·경제 모의, 독립 감사, 실전 기록 507건.
- 운영 코드, 화면, 예약 실행은 바꾸지 않았습니다.

## 결과 한 줄씩

- 기존 품목의 새 목표 달성 0칸. 1~7차 최고를 넘은 것은 돼지 30일(6.08 → 5.41, Holm p=0.08) 하나.
- 신규 24개 품목 시험. 실전 검증 대기: 토마토, 오이. 가지는 자료 부족.
- 탈락: 전환 모델 t8(배 8월만 예외), 연간 되돌림 a8, 급등락 반영 가격 g8s, 기상·등급 특징 묶음.

## 다음에 할 일

1. 실전 채점: 새 자료로 `series8.py`, `frame8.py`를 다시 만든 뒤 `live8.py score`. 7일 뒤는 2027-01 초, 30일 뒤 1월 하순, 다음 달 2월 초.
2. 석 달 실전 기록 뒤 토마토·오이·돼지 30일을 화면에 넣을지 현성이 정함.
3. aT 전자송품장 출하 예측(15141815), 정산정보(15141809)를 날마다 저장(예약 실행 승인 필요).
4. 사과 가을: "새 품종이 거래되면 그 품종 줄, 그 전에는 운영 값"을 2027년 8~10월에 실전 확인.

## 되풀이하지 않을 것

- 변동이 작은 품목(깐마늘, 통마늘, 쌀)을 변동 큰 품목과 묶어 배우기. 크기를 맞춰도(g8n) 현재 가격보다 낫지 않음.
- 전년 대비 수준으로 새 품종 가격을 이어 붙이기, 평년 되돌림 연간 예측, 급등락 확률을 점 예측에 섞기.
- 최근 14·30일 기상 편차, 등급 차이, 도시 흩어짐을 특징으로 넣기.
- 환율 → 수입 소매가(57개 달로는 추정 불가. 2030년쯤 다시).

## 다시 돌리는 순서

`<w>`는 작업 폴더, `<k>`는 `r8_raw/kamis_wholesale`(프로젝트 파일 `data/raw/kamis_wholesale_all`), `<d>`는 `data`.

```
cd scripts/research/r8
python series8.py --kamis <k> --data-dir <d> --out <w>      # 이하 --out <w> 는 모두 같음
python frame8.py --out <w> --data-dir <d>
python model8.py --out <w>                                  # CPU 4개에서 약 14분
python score8.py --out <w>
python trans8.py --out <w>; python ann8.py --out <w> --data-dir <d>
python old8.py --out <w> --data-dir <d>
python norm8.py --out <w>; python normscore8.py --out <w>   # 덧붙임
python limit8.py --out <w> --kamis <k>; python econ8.py --out <w>; python spikelife8.py --out <w>
python cuts8.py …; python garak8.py …                       # 머리말의 사용법
python live8.py record --out <w> --to ../../../docs/research/round8/live
python live8.py blend --out <w> --to ../../../docs/research/round8/live; python live8.py card --out <w>   # blend 는 돼지 30일의 채택 후보(7차 기록이 먼저 있어야 함)
python report8.py --out <w> --data-dir <d> --to ../../../docs/research/round8
python write8.py --out <w> --data-dir <d>                   # 본문은 report_template.md 를 고친다
python bundle8.py --out <w> --kamis <k> --to <묶음 폴더>
```
