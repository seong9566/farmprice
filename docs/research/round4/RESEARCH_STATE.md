# 4차 연구 상태

마지막 갱신: 2026-12-24. 이어서 할 때 이 문서부터 읽는다. 계획과 기준은 [RESEARCH_PLAN_R4.md](RESEARCH_PLAN_R4.md), 전체 결과는 [통합 보고서](FARMPRICE_R4_COMPREHENSIVE_REPORT.md)에 있다.

## 결론

- 12월 초 고정 예측은 일곱 품목 모두 그대로다. 목표에 닿지 못했다.
- 이번 달 평균: 양파 4.53 → 1.78%(강함), 배 7.39 → 1.64%(중간). 대부분은 본 날을 공식 방식으로 더하고 남은 날을 최근 가격으로 채운 덕분이다.
- 30일 안쪽: 배 30일 뒤(강함), 배 30일 평균(중간). 양파 다음 달, 양파·사과 30일 뒤, 사과 30일 평균은 약함.
- 실전 채점은 0건이다. 운영 코드는 바꾸지 않았다.

## 현성이 정할 것

1. 이번 달 평균 계산(`m_last`)을 운영에 넣을지.
2. 깐마늘 다음 달 값의 결함([BASELINE_AUDIT.md](BASELINE_AUDIT.md) 3절)을 고칠지.
3. 실전 기록의 예약 실행([live/schedule.example.yml](live/schedule.example.yml))을 등록할지.

## 다음에 할 일

- 2027-01-03 뒤 `live4.py score`로 첫 채점. 새 기준일의 `snapshot`도 함께.
- 한우 2023~2025, 돼지 2019-07~2025-01 일별 자료가 오면 3차의 `livestock_r3.py`로 채점. 한우 30일 뒤 릿지가 첫 후보다.
- 통마늘에 월보 생산 전망을 넣은 결과(3/5년)는 2027년 7월 월보가 나온 뒤 한 해를 더 보고 판단한다.

## 되풀이하지 않을 것

도시 사이 전이, 일곱 가격을 함께 배우는 월 모델, 월 가격만 준 Chronos-2·TimesFM·Toto, 저장 비용식, MIDAS, 미래 수입·도축을 넣은 축산 월 모델, 계절 이탈로 가격 고치기, 모델 불일치로 위험 경고, 큰 오차에 무게를 준 손실함수, 실제 생산량으로 바꾼 양파 공식.

## 다시 돌리는 법

```
R=scripts/research/r4
python $R/oper4.py …  → now.py → short.py → base_monthly.py → fm.py(별도 환경) → monthly4.py → revision.py → uncertainty.py → storage_sim.py
python $R/collect4.py --out out/r4
python $R/bundle4.py docs --results out/r4
python $R/report4.py --results out/r4
python $R/bundle4.py pack --results out/r4 --out <폴더> --tests "…"
```

각 파일 맨 위에 명령과 걸리는 시간이 있다. 결과 csv와 parquet은 프로젝트 공유 폴더 `data/processed/research-r4/`에 있다. 다시 만드는 표(MODEL_EVALUATION, EXPERIMENT_REGISTRY, FEATURE_REGISTRY, 통합 보고서)는 손으로 고치지 않는다. 보고서의 글은 `report4_text.md`에 있다.
