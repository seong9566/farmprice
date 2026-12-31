# 재현하는 법

코드는 `scripts/research/r15/`, 시험은 `tests/test_research_r15.py`에 있습니다. 파이썬 3.12에서 앞 차수의 결과 폴더(`FARMPRICE_W`)와 원자료 폴더(`FARMPRICE_RAW`)가 필요합니다. 원자료는 구글 드라이브 `팜프라이스 수집 데이터`에 있습니다.

| 순서 | 명령 | 나오는 것 |
|---|---|---|
| 1 | `beef15.py`, `herd15.py` | 한우·돼지 도축 1~12개월 |
| 2 | `crop15.py` | 가락 반입 31개 품목 |
| 3 | `price15.py`, `value15.py` | 가격 식, 물량의 값 |
| 4 | `twin15.py paths / back / shock / scen` | 디지털 트윈 |
| 5 | `season15.py`, `anchor15.py` | 부족·과잉 감지, 양파 연 평균 |
| 6 | `fx15.py`, `turn15.py` | 환율·수입, 명절·회복·전환점 |
| 7 | `alarm15.py fit / score / merge`, `alarmcheck15.py` | 경보와 되짚기 |
| 8 | `transfer15.py drop / seeds / cold / score` | 해외 전이(네 코어로 약 1시간) |
| 9 | `final15.py`, `purchase15.py`, `purchase15.py today` | 최종 조합, 목표, 구매 |
| 10 | `live15.py inspect / record / score / fresh / verify` | 실전 기록과 채점 |
| 11 | `charts15.py`, `write15.py`, `bundle15.py` | 그림, 보고서, 묶음 |

- 설정은 `frozen15.json`에 있고 평가 기간을 채점하기 전에 커밋했습니다(물량, 가격 식, 트윈). 양파 생산량 닻, 전환점, 경보 되짚기는 그 뒤에 만든 것입니다.
- 묶음 ZIP 안의 `reproduction/recompute.py`는 원자료 없이 예측 파일만으로 주요 오차를 다시 계산해 표와 맞춥니다.
- 수식은 `FARMPRICE_R15_17B_TECHNICAL_NOTES.md`에 있습니다.
