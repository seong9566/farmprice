# 11차 연구 상태

행동과 가상 시장으로 농축산물 가격을 예측할 수 있는지 본 연구입니다. 기준과 가설은 [RESEARCH_PLAN_R11.md](RESEARCH_PLAN_R11.md), 결과는 [종합 보고서](FARMPRICE_R11_COMPREHENSIVE_REPORT.md)에 있습니다.

## 지금 상태

- 가설 H1~H4는 탈락했고, H5(면적)도 탈락했습니다(2022~2025년 네 해: 마늘 14.7% 개선이지만 네 해 중 두 해만 이김, 양파는 두 배 나빠짐). **공식 가격 예측은 10차 그대로**입니다. 가상 시장은 조건을 바꿔 보는 도구로만 남깁니다.
- 서비스 배포, 예약 등록, 운영 코드 변경은 하지 않았습니다.
- 결과 파일은 프로젝트 파일 `data/processed/research-r11/`에 있습니다. 협회와 다봄 원값이 든 것은 저장소에 넣지 않습니다.

## 이어서 할 때

1. 2027-01-03 뒤 `live11.py score`로 10차 기록을, 2027-02-05 뒤 `live11.py score11`로 11차 기록(다음 달)을 채점합니다. 2026-12-29 기록은 감사 전(36건)과 감사 뒤(36건)가 함께 있으니 model_version으로 나눠 봅니다.
2. 10차 엔진의 학습 규칙을 `parity11.ready`로 바꾸는 일은 운영 변경이라 사용자의 승인이 필요합니다.
3. 새 자료가 없으면 같은 가격 자료로 모델이나 에이전트 수만 바꾸는 시험은 되풀이하지 않습니다.

## 코드(scripts/research/r11)

| 파일 | 하는 일 |
|---|---|
| data11 | 자료 읽기(알려진 날 기준) |
| onion11, onionfc11 | 양파 가상 시장, 그날 상태 만들기 |
| pork11 | 돼지 가상 시장 |
| resid11, others11, choice11.csv | 모델 A~F, 다른 품목, 개발 기간에 고른 것 |
| cut11 | 돼지 부위별 |
| behav11, area11, hypo11 | 행동 예측, 면적 결정, 행동경제 가설 |
| head11, targets11 | 대표 기간 채점, 목표표 |
| ann11, spike11, ablate11 | 연간, 급등락, 하나씩 빼 보기 |
| agents11 | 에이전트 방식 비교와 로컬 LLM |
| match11, link11 | 가상-실제 일치도, 대체와 환율 |
| scenario11, econ11 | 시나리오, 경제적 가치 |
| parity11, live11 | 시험·실전 일치, 실전 채점과 기록 |
| viz11, viz/ | 연구용 화면 |
| write11, reports/, bundle11 | 보고서 틀에 표를 채움, 묶음 ZIP |

화면: `python scripts/research/r11/viz11.py --out 화면.html`. 시험: `pytest tests/test_research_r11.py`.
