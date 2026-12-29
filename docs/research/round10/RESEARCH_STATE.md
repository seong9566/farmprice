# 10차 연구 상태

2026-12-29. 이어서 할 때 여기서 시작합니다. 계획과 바꾼 것은 [RESEARCH_PLAN_R10.md](RESEARCH_PLAN_R10.md), 결과는 [통합 보고서](FARMPRICE_R10_COMPREHENSIVE_REPORT.md), 방법·자료는 [보조 문서](FARMPRICE_R10_SUPPORT_DOCS.md), [감사](FARMPRICE_R10_INDEPENDENT_AUDIT.md), [서비스 준비](FARMPRICE_R10_PRODUCTION_READINESS.md).

## 끝난 것

- 실전에서 날마다 다시 만들 수 있는 모델(c10, g10, p10, last, o10, 부위 c10), 운영 엔진(`engine10.py`, `daily.sh`), 통합 시험, 회사 Mac의 실제 API 수집 1회, 감사 A·B와 재감사 C, 첫 실전 기록.
- 운영 화면, 배포, 예약은 바꾸지 않았습니다.

## 결과 한 줄씩

- 기존 여섯 품목 30칸 가운데 29칸에서 지금 운영보다 낮음(Holm 통과 4칸). 1~9차 최고(사후)는 넘지 못함. 목표 달성 0칸.
- 돼지 다섯 부위 다음 달: 말일 3.04 → 2.38%(확인), 23일 3.11 → 2.78%(구간만). 9차의 2.20%는 공개 전 값을 안다는 조건이라 실전에서 못 냄.
- 80% 범위가 75~85%인 칸 36% → 80%.
- 수요 8종, 여섯 도매시장 물량은 가격 오차를 줄이지 못함. 물량 변화는 같은 주에 가격에 다 반영됨.
- 급등락 구간 오차는 줄지 않음.

## 다음에 할 일

1. 승인되면 `daily.sh`를 날마다 돌리기(예시 `live/`). 첫 실행은 실제 API로 끝까지.
2. 실전 채점: 1일 뒤는 2027-01 초, 7일 1월 초순, 30일 1월 하순, 다음 달 2월 초.
3. 축산물품질평가원에 부분육 이용 허락·API, 쇠고기 판매 화면이 돼지 값과 같은 문제 문의.
4. 과채류 산지 한 곳과 2~4주 출하 예정을 시험으로 받아 보기.
5. 석 달 실전 뒤 화면에 넣을지 현성이 정함.

## 되풀이하지 않을 것

- 1~9차의 목록에 더해: 도시 엇갈림·해마다의 편차 특징, 최근 자료에 무게 주기, Huber, ExtraTrees, 석 달마다 재학습.
- 소비자심리·소매·외식·대형마트 지수, 육류 판매량·패널을 가격 모델에 더하기(42칸 가운데 도움 0).
- 여섯 시장 정산 물량(12일 지연)을 가격 모델에 더하기.
- 다봄 자동 수집(방화벽이 막음. 돌아가지 않는다).
- 말일에 당월 평균을 안다고 두고 부위 정확도를 재기.
- 품종 전환기(포도, 가을무, 감귤)의 30일 이상은 9차 전환 규칙이 c10보다 나으므로, 다시 할 때는 그 규칙을 날마다 만들 수 있게 옮기는 것부터.

## 다시 돌리는 순서

`<w>`는 작업 폴더로 `r7`, `r8`, `r9`(각 차수 결과)와 `r10`이 들어 있어야 합니다. 시작 자료와 결과는 프로젝트 파일 `data/processed/research-r10/`에 있습니다(비공개). 각 파일 머리말에 자세한 사용법이 있습니다.

```
cd scripts/research/r10
python frame10.py …; python model10.py walk …            # 특징, 과거 시험(CPU 4개에서 약 30분)
python score10.py --w <w> --period dev                    # choice10.csv. 고정했으므로 다시 고르지 않는다
python score10.py --w <w> --period head
python risk10.py prob|score|band …; python direction10.py …; python stale10.py …
python cut10.py …; python cutcmp10.py …; python demand10.py …; python market10.py …; python supply10.py --w <w>
python serve10.py --w <w>; python econ10.py …; python vsops10.py --w <w>; python hypo10.py --w <w>
python setup10.py --w <w> --to <시작 자료>; python tracks10.py …; python parity10.py …
FARMPRICE_HOME=<h> FARMPRICE_START=<시작 자료> ./daily.sh --offline
python report10.py --w <w> --to docs/research/round10; python write10.py --w <w> --home <h>   # 본문은 *_template.md를 고친다
python bundle10.py --w <w> --home <h> --to <묶음 폴더>
```
