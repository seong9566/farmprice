# FARMPRICE 11차 문헌 조사: 시장 참가자 행동, 행위자 모의실험, 세계 모델

조사일은 2026-12-29다. 물음은 하나다. 저장업체, 농가, 수입업체, 소매, 소비자의 행동을 본뜬 모형이나 행위자 모의실험, 세계 모델이 강한 기계학습 결합보다 양파와 돼지 가격을 더 잘 맞힐 수 있는가.

## 읽는 법

모두 87편이다. 원문 확인 45편, 초록·검색 결과만 확인 35편, 이전 차수 확인 7편이다.

- **원문 확인**: 논문이나 보고서 본문을 웹 도구로 열어 내용을 뽑았다. 작업 환경에서는 논문 사이트로 직접 내려받기가 막혀 있어, 원본 PDF의 표를 눈으로 대조하지 못했다. 긴 문서는 앞 10만 자까지만 읽혔고 그런 항목에는 따로 적었다. 학술지판 대신 작업논문이나 발표판을 읽은 경우도 적었다.
- **초록·검색 결과만 확인**: 초록, 서지 화면, 저장소의 소개 글만 보았다.
- **이전 차수 확인**: 4차 문헌 조사에서 확인한 내용을 옮겼다. 이번에 새로 검증하지 않았다.
- 수치는 도구가 뽑아 준 화면에서 본 것만 적었다. 채택 근거로 인용하려면 원본 표와 한 번 더 맞춘다.
- "FARMPRICE 적용"은 논문의 주장이 아니라 이 문서의 판단이다.
- 다른 나라, 다른 기간, 다른 거리의 오차이므로 우리 숫자와 바로 견주지 않는다.

## 1. 언어 모델 행위자와 세계 모델

### 1. Generative Agents: Interactive Simulacra of Human Behavior

- 저자·연도·출처: Park, O'Brien, Cai, Morris, Liang, Bernstein, 2023, arXiv 2304.03442. [링크](https://arxiv.org/abs/2304.03442)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 언어 모델에 기억, 되돌아보기, 계획을 붙여 사람처럼 행동하는 행위자를 만든다.
- 자료: 행위자 25명이 사는 가상 마을이다. 실제 시장 자료는 없다.
- 확인한 결과: 정량적 예측 결과는 없다. 관찰·계획·되돌아보기가 각각 그럴듯함에 기여했다고 보고한다.
- 한계: 평가 기준이 '그럴듯함'이지 실제 수치의 적중이 아니다.
- FARMPRICE 적용: 가격 예측 근거로 쓰지 않는다. 저장업체가 어떤 이유로 출하를 미루는지 가설 목록을 만드는 데에만 참고한다.

### 2. Generative Agent Simulations of 1,000 People

- 저자·연도·출처: Park, Zou, Kamphorst 외 (Bernstein까지 11명), 2024, arXiv 2411.10109. [링크](https://arxiv.org/abs/2411.10109)
- 확인 수준: **초록·검색 결과만 확인**(2026년 11월 개정판(v4)의 초록 기준)
- 방법: 실제 사람을 두 시간 면담한 기록으로 개인별 행위자를 만들고, 본인의 응답과 견준다.
- 자료: 미국 성인 1,052명의 면담, 설문, 행동 실험이다.
- 확인한 결과: 일반사회조사 응답 적중은 인구 정보만 60.4%, 면담 69.4%, 면담과 설문을 함께 쓰면 72.8%다. 본인이 2주 뒤 같은 답을 한 비율은 79.5%다. 널리 인용되는 85%는 초판에서 본인 일치도로 나눈 값이다(Anthis 외 논문의 인용으로 확인).
- 한계: 성격은 더 잘 맞혔지만 돈이 걸린 경제적 선택은 나아지지 않았고, 지나치게 합리적으로 행동하는 왜곡이 남았다.
- FARMPRICE 적용: 저장업체나 농가를 면담한 자료가 없으므로 그대로 옮길 수 없다. 돈이 걸린 선택에서 개선이 없다는 결과는 가격 예측에 불리한 증거다.

### 3. Large Language Models as Simulated Economic Agents: What Can We Learn from Homo Silicus?

- 저자·연도·출처: Horton, Filippas, Manning, 2023, NBER w31122, arXiv 2301.07543(2026년 개정판). [링크](https://arxiv.org/html/2301.07543v2)
- 확인 수준: **원문 확인**(앞 10만 자까지)
- 방법: 고전 행동경제 실험을 언어 모델에 다시 시킨다.
- 자료: 가격 인상 공정성, 독재자 게임, 현상 유지 편향, 최저임금 채용 등 다섯 실험이다.
- 확인한 결과: 성향을 섞어 맞춘 행위자의 오차(MSE)는 0.094로, 성향이 없는 행위자의 0.182보다 작았다.
- 한계: 모델이 원래 논문을 외웠을 수 있고 지시문에 따라 결과가 바뀐다. 저자도 사람 자료로 확인해야 한다고 적었다.
- FARMPRICE 적용: 가설을 빨리 훑는 용도이며, 예측 변수로 넣지 않는다.

### 4. EconAgent: Large Language Model-Empowered Agents for Simulating Macroeconomic Activities

- 저자·연도·출처: Li, Gao, Li, Li, Liao, 2024, ACL 2024. [링크](https://arxiv.org/html/2310.10436v4)
- 확인 수준: **원문 확인**(앞 10만 자까지)
- 방법: 언어 모델 가구가 달마다 노동과 소비를 정하는 거시 모형이다.
- 자료: 행위자 100명이고, 임금과 나이는 2018년 미국 분포에 맞췄다.
- 확인한 결과: 모의 자료에서 필립스 곡선 상관 -0.619, 오쿤 법칙 상관 -0.918을 재현했다.
- 한계: 저자가 정형화된 사실의 재현에 그친다고 적었다. 실제 자료에 대한 표본 밖 예측은 없고 앞으로의 과제로 남겼다.
- FARMPRICE 적용: '법칙의 부호가 맞다'는 것과 '예측이 맞다'는 것은 다르다. 우리 채택 기준에는 해당하는 증거가 없다.

### 5. Magentic Marketplace: An Open-Source Environment for Studying Agentic Markets

- 저자·연도·출처: Bansal, Hua, Huang, Fourney 외 (Microsoft Research), 2025, arXiv 2510.25779. [링크](https://arxiv.org/abs/2510.25779v1)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 소비자를 대신하는 행위자와 가게를 대신하는 행위자가 거래하는 양면 시장을 만든다.
- 자료: 합성 시장이다.
- 확인한 결과: 모든 모델이 첫 제안을 고르는 편향을 보였고, 응답 속도가 품질보다 10~30배 유리했다. 시장이 커지면 성능이 크게 떨어졌다.
- 한계: 실제 시장 가격을 맞히는 연구가 아니다.
- FARMPRICE 적용: 언어 모델 행위자의 편향이 시장 결과를 만들 수 있다는 경고다. 도매시장 경매를 언어 모델로 흉내 내지 않는 근거로 쓴다.

### 6. This human study did not involve human subjects: Validating LLM simulations as behavioral evidence

- 저자·연도·출처: Hullman, Broska, Sun, Shaw, 2026, arXiv 2602.15785. [링크](https://arxiv.org/html/2602.15785v1)
- 확인 수준: **원문 확인**(앞 10만 자까지)
- 방법: 언어 모델 모의 참가자를 검증하는 방법을 비판적으로 정리한다.
- 자료: 기존 비교 연구들의 검토다.
- 확인한 결과: 인용된 연구에서 언어 모델은 주효과의 81%까지 방향과 유의성을 재현했지만, 사람에게서 유의하지 않던 효과의 83%까지도 유의하다고 냈다. 정확도 90%인 언어 모델 표지를 회귀에 그냥 넣으면 편향이 약 30%였다.
- 한계: 논문 자체가 새 실험은 아니다.
- FARMPRICE 적용: 언어 모델이 만든 '참가자 심리 점수'를 쓰려면 실제 응답과의 차이를 고치는 표본이 있어야 한다. 우리에게는 없다.

### 7. Position: LLM Social Simulations Are a Promising Research Method

- 저자·연도·출처: Anthis, Liu, Richardson, Kozlowski, Koch, Brynjolfsson, Evans, Bernstein, 2025, arXiv 2504.02234. [링크](https://arxiv.org/html/2504.02234v2)
- 확인 수준: **원문 확인**(앞 10만 자까지)
- 방법: 언어 모델 사회 모의실험을 옹호하면서 다섯 과제(다양성, 편향, 비위 맞추기, 이질성, 일반화)를 든다.
- 자료: 기존 연구 검토다.
- 확인한 결과: 인용된 연구에서 70개 실험의 평균 효과 변동 가운데 91%를 GPT-4가 맞혔다. 반면 11~20 금액 요구 게임에서 모델은 거의 늘 19나 20을, 사람은 중앙값 17을 골랐다.
- 한계: 찬성하는 쪽도 지금은 예비·탐색 연구에 쓰라고 권한다.
- FARMPRICE 적용: 찬반 양쪽 모두 확정적 근거로는 권하지 않는다는 점을 확인했다.

### 8. LLM Trading: Analysis of LLM Agent Behavior in Experimental Asset Markets

- 저자·연도·출처: Henning, Ojha, Spoon, Han, Camerer, 2025, arXiv 2502.15800. [링크](https://arxiv.org/html/2502.15800v1)
- 확인 수준: **원문 확인**
- 방법: 사람이 하던 자산 시장 실험을 언어 모델 행위자에게 시킨다.
- 자료: 여섯 모델, 모델마다 시장 3개, 30기간, 사람 시장 19개다.
- 확인한 결과: 기본 가치와의 오차(MSE)는 모델별 0.54~26.4인데 사람 시장은 평균 429.8이다. 모델은 거품을 거의 만들지 않았다.
- 한계: 시장 수가 적고 지시문이 하나다.
- FARMPRICE 적용: 사람 시장의 쏠림과 급등을 언어 모델이 재현하지 못했다. 우리가 가장 어려워하는 급등락 구간에 특히 맞지 않는다.

### 9. Fake Date Tests: Can We Trust In-sample Accuracy of LLMs in Macroeconomic Forecasting?

- 저자·연도·출처: Eliseev, Seleznev, 2026, arXiv 2601.07992. [링크](https://arxiv.org/html/2601.07992v1)
- 확인 수준: **원문 확인**(앞 10만 자까지. 부록 표는 못 읽음)
- 방법: 지시문에 가짜 날짜를 넣어 언어 모델이 미래를 이미 아는지 검사한다.
- 자료: Kimi-K2, Qwen3, DeepSeek-V3.1의 미국 거시 지표 예측이다.
- 확인한 결과: 시험한 모델이 하나도 첫 검사를 통과하지 못했다.
- 한계: 저자가 예비 결과라고 적었다.
- FARMPRICE 적용: 언어 모델 행위자를 2017~2026년 가격으로 백테스트하면 답을 외운 점수일 수 있다. 쓰려면 모델 공개 뒤의 실전 기간만 채점해야 한다.

### 10. World Models

- 저자·연도·출처: Ha, Schmidhuber, 2018, arXiv 1803.10122. [링크](https://arxiv.org/abs/1803.10122)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 환경을 압축해 흉내 내는 생성 신경망을 배우고, 그 안에서 정책을 훈련한다.
- 자료: 강화학습 게임 환경이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 환경에서 표본을 거의 무한히 얻을 수 있다는 전제가 있다.
- FARMPRICE 적용: 월별 자료 180개쯤으로는 배울 수 없다. '상태, 전이, 관측'으로 나누는 틀만 작은 상태공간 모형으로 옮길 수 있다.

### 11. Mastering Diverse Domains through World Models (DreamerV3)

- 저자·연도·출처: Hafner, Pasukonis, Ba, Lillicrap, 2023, arXiv 2301.04104, Nature 640(2025). [링크](https://arxiv.org/abs/2301.04104)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 배운 환경 모형 안에서 미래를 상상하며 행동을 고친다.
- 자료: 150개가 넘는 과제다.
- 확인한 결과: 한 가지 설정으로 150개가 넘는 과제에서 전용 방법보다 나았다고 초록에 적혀 있다.
- 한계: 목표가 예측 정확도가 아니라 보상이고, 상호작용 자료가 많이 필요하다.
- FARMPRICE 적용: 우리는 가격에 영향을 주는 행동을 하지 않으므로 이득이 나올 통로가 없다. 시험하지 않는다.

### 12. Genie: Generative Interactive Environments

- 저자·연도·출처: Bruce, Dennis, Edwards, Parker-Holder 외, 2024, ICML 2024, arXiv 2402.15391. [링크](https://arxiv.org/abs/2402.15391v1)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 행동 표지가 없는 인터넷 영상에서 조작할 수 있는 가상 환경을 만든다.
- 자료: 인터넷 영상이며 모델 크기는 110억 매개변수다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 영상용이며 우리 장비로 돌릴 수 없다.
- FARMPRICE 적용: 적용할 곳이 없다. '세계 모델'이라는 이름이 같을 뿐 가격 예측의 근거가 아니다.


## 2. 행위자 기반 모의실험 도구

### 13. Mesa 3: Agent-based modeling with Python in 2025

- 저자·연도·출처: ter Hoeven, Kwakkel, Hess, Pike, Wang, Rht, Kazil, 2025, Journal of Open Source Software. [링크](https://joss.theoj.org/papers/10.21105/joss.07668)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 파이썬 행위자 모형 틀이다.
- 자료: 소프트웨어 논문이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 예측 성능에 관한 주장은 없다.
- FARMPRICE 적용: CPU로 돌릴 수 있다. 다만 행위자 유형이 다섯 개뿐이면 넘파이 배열로 직접 쓰는 편이 수천 번 되풀이하는 보정에 유리하다(이 문서의 판단).

### 14. AgentPy: A package for agent-based modeling in Python

- 저자·연도·출처: Foramitti, 2021, Journal of Open Source Software 6(62). [링크](https://joss.theoj.org/papers/10.21105/joss.03065)
- 확인 수준: **초록·검색 결과만 확인**(서지 화면만)
- 방법: 파이썬 행위자 모형과 실험 관리 도구다.
- 자료: 소프트웨어 논문이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 서지 화면만 보아 기능을 자세히 확인하지 못했다.
- FARMPRICE 적용: Mesa와 쓰임이 겹친다. 둘 다 필수는 아니다.

### 15. NetLogo: A Simple Environment for Modeling Complexity

- 저자·연도·출처: Tisue, Wilensky, 2004, International Conference on Complex Systems. [링크](https://ccl.northwestern.edu/papers/netlogo-iccs2004.pdf)
- 확인 수준: **원문 확인**
- 방법: 교육과 연구를 위한 행위자 모형 언어와 화면이다.
- 자료: 도구 소개다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 자바 기반의 별도 환경이라 파이썬 백테스트에 붙이기 번거롭다(이 문서의 판단).
- FARMPRICE 적용: 설명용 그림에는 좋지만 굴리는 표본 밖 시험에는 쓰지 않는다.

### 16. Building, composing and experimenting complex spatial models with the GAMA platform

- 저자·연도·출처: Taillandier, Gaudou, Grignard, Huynh, Marilleau, Caillou, Philippon, Drogoul, 2018, DOI 10.1007/s10707-018-00339-6 (Springer). [링크](https://dspace.mit.edu/handle/1721.1/131874)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 공간 자료에 강한 행위자 모형 플랫폼이다.
- 자료: 도구 소개다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 공간 구조가 중요하지 않으면 장점이 없다.
- FARMPRICE 적용: 우리 목표 가격은 전국 또는 한 시장의 값이라 쓰지 않는다.

### 17. ABIDES: Towards High-Fidelity Market Simulation for AI Research

- 저자·연도·출처: Byrd, Hybinette, Balch, 2019, arXiv 1904.12066. [링크](https://arxiv.org/abs/1904.12066v1)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 나스닥 통신 규약을 본뜬 이산 사건 시장 모의실험이다.
- 자료: 행위자 수만 명을 지원한다고 한다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 초 단위 주문장을 대상으로 한다.
- FARMPRICE 적용: 농산물 경매에는 연속 주문장이 없고 우리에게 주문 자료도 없다. 쓰지 않는다.

### 18. ABIDES-Gym: Gym Environments for Multi-Agent Discrete Event Simulation and Application to Financial Markets

- 저자·연도·출처: Amrouni, Moulin, Vann, Vyetrenko, Balch, Veloso, 2021, arXiv 2110.14771. [링크](https://ideas.repec.org/p/arx/papers/2110.14771.html)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: ABIDES를 강화학습 환경으로 감싼다.
- 자료: 일간 투자와 주문 집행 과제 두 개다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 행동을 배우는 연구이지 가격을 예측하는 연구가 아니다.
- FARMPRICE 적용: 쓰지 않는다.

### 19. JAX-LOB: A GPU-Accelerated limit order book simulator

- 저자·연도·출처: Frey, Li, Nagy, Sapora, Lu, Zohren, Foerster, Calinescu, 2023, arXiv 2308.13289. [링크](https://ar5iv.labs.arxiv.org/html/2308.13289)
- 확인 수준: **원문 확인**(앞 10만 자까지)
- 방법: 주문장 수천 개를 GPU에서 함께 돌린다.
- 자료: 합성 주문이며 장비는 GPU 한 장이다.
- 확인한 결과: 강화학습 훈련이 적어도 7배 빨라졌다(초당 550단계 대 74단계).
- 한계: 주문장 하나만 돌리면 오히려 느리다.
- FARMPRICE 적용: GPU가 없고 주문 자료도 없어 쓰지 않는다. 여러 모의실험을 배열로 한꺼번에 계산하는 요령만 참고한다.


## 3. 강화학습 경제와 행동에서 선호 되짚기

### 20. The AI Economist: Taxation policy design via two-level deep multiagent reinforcement learning

- 저자·연도·출처: Zheng, Trott, Srinivasa, Parkes, Socher, 2022, Science Advances 8(18). [링크](https://pmc.ncbi.nlm.nih.gov/articles/PMC9067926)
- 확인 수준: **원문 확인**(앞 10만 자까지)
- 방법: 행위자와 정책 결정자가 함께 배우는 두 층 강화학습이다.
- 자료: 가상 경제이고 행위자는 4명 또는 10명이다.
- 확인한 결과: 평등과 생산성을 곱한 지표가 기존 세금식보다 행위자 4명에서 12% 넘게, 10명에서 8.6% 높았다.
- 한계: 실제 자료에 묶이지 않았고 훈련이 불안정하며, 한 번에 표본 약 10억 개가 든다.
- FARMPRICE 적용: 정책 설계용이다. 강화학습 농가·저장업체는 우리 장비와 자료로 하지 않는다.

### 21. Dynamic Discrete Choice and Inverse Reinforcement Learning: Inferring Preferences and Beliefs From Human Behavior

- 저자·연도·출처: Rawat, Rust, 2026, arXiv 2608.24362. [링크](https://ideas.repec.org/p/arx/papers/2608.24362.html)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 경제학의 동태 이산 선택과 기계학습의 역강화학습을 함께 정리한다.
- 자료: 검토 논문이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 같은 행동을 설명하는 보상 함수가 여럿이라는 식별 문제가 두 분야에 모두 있다.
- FARMPRICE 적용: 저장업체마다의 입고·출고 기록이 있어야 한다. 우리에게는 총량조차 연 1회쯤이라 할 수 없다.

### 22. An Empirical Risk Minimization Approach for Offline Inverse RL and Dynamic Discrete Choice Model

- 저자·연도·출처: Kang, Yoganarasimhan, Jain, 2025, arXiv 2502.14131. [링크](https://arxiv.org/pdf/2502.14131v5)
- 확인 수준: **원문 확인**(앞 10만 자까지)
- 방법: 상태 전이를 따로 추정하지 않고 보상을 되짚는다.
- 자료: 버스 엔진 교체 문제의 합성 자료와 게임 환경이다.
- 확인한 결과: 변수가 적을 때 경로 2,500개에서 오차 0.13%, 잡음 변수가 100개면 11.35%였다.
- 한계: 실제 자료 시험이 없다.
- FARMPRICE 적용: 필요한 개인별 경로가 우리에게 하나도 없다. 하지 않는다.


## 4. 행위자 모형의 표본 밖 예측과 검증

### 23. Economic forecasting with an agent-based model

- 저자·연도·출처: Poledna, Miess, Hommes, Rabitsch, 2023, European Economic Review 151, 104306. [링크](https://dare.uva.nl/id/1f799e58-e821-4db5-99b1-199771059634)
- 확인 수준: **초록·검색 결과만 확인**(논문 본문은 접근이 막혔다. 수치는 [WIFO에 올라온 발표 슬라이드](https://www.wifo.ac.at/wp-content/uploads/upload-3765/abm_slides.pdf)에서 옮겼고 논문 표와 대조하지 못했다)
- 방법: 국민계정, 산업연관표, 기업 자료로 채운 1:1 규모의 소규모 개방경제 모형이다.
- 자료: 오스트리아 분기 자료다. 기준 분기 39개에서 12분기 앞까지 낸다.
- 확인한 결과: 초록은 VAR·DSGE와 겨룰 수 있는 첫 행위자 모형이라고 한다. 슬라이드의 오스트리아 GDP 오차는 VAR(1)보다 1분기 13% 나쁘고, 4분기 25.6%, 12분기 49.2% 좋다. 그러나 p값이 0.36~0.82라 유의하지 않다.
- 한계: 모형 하나에 여러 해의 공식 회계 자료가 든다. 물가의 이득은 1년 넘으면 사라진다.
- FARMPRICE 적용: 우리 품목에는 이런 회계 자료가 없다. 얻을 교훈은 '바로 앞이 아니라 먼 기간에서 구조가 도움이 될 수 있다'는 것과 '크게 좋아 보여도 유의하지 않을 수 있다'는 것이다.

### 24. Forecasting Macroeconomic Dynamics using a Calibrated Data-Driven Agent-based Model

- 저자·연도·출처: Wiese, Kaszowska-Mojsa, Dyer, Moran, Pangallo, Lafond, Muellbauer, Calinescu, Farmer, 2024, arXiv 2409.18760, INET Oxford WP 2024-06. [링크](https://arxiv.org/pdf/2409.18760)
- 확인 수준: **원문 확인**(일부를 두 번 나누어 읽음. 원문 표의 행 이름이 깨져 있어 재확인 필요)
- 방법: 앞 논문의 모형에 주택과 신용을 더하고 신경망으로 사후분포를 구해 보정한다.
- 자료: OECD 38개국이고, 2013~2017년의 20개 시점에서 3년 앞까지 예측한다.
- 확인한 결과: AR(1)보다 GDP 오차가 38~63% 작았다고 한다. **같은 표에서 앞 논문의 모형(IIASA)은 AR(1)보다 GDP가 3~12%, 가계소비가 12~22% 나빴다.**
- 한계: 상대가 단순한 AR(1)이고 시험 기간이 짧고 조용하다. 자료 수정(발표 당시 값)을 어떻게 다뤘는지는 확인하지 못했다.
- FARMPRICE 적용: 같은 행위자 모형도 보정에 따라 단순 기준에 지거나 이긴다. 우리 비교 상대는 AR(1)이 아니라 강한 결합 예측이므로 이 이득을 기대하면 안 된다.

### 25. Rising to the Challenge: Bayesian Estimation and Forecasting Techniques for Macroeconomic Agent-Based Models

- 저자·연도·출처: Delli Gatti, Grazzini, 2020, Journal of Economic Behavior & Organization 178 (CESifo WP 7894, 2019). [링크](https://www.ifo.de/DocDL/cesifo1_wp7894_0.pdf)
- 확인 수준: **원문 확인**(작업논문판, 앞 10만 자까지)
- 방법: 중간 크기 행위자 모형을 베이즈로 추정하고 예측한다.
- 자료: 미국 분기 1948~2018년이다.
- 확인한 결과: 한 분기 앞 예측에서 **VAR(1)이 더 정확했다.** 같은 정확도 가설은 통계량 -4.18(생산)과 -4.28(투자)로 기각됐다. 이 비교는 표본 안이다.
- 한계: 매개변수 28개 가운데 17개를 고정했다. 표본 밖은 다섯 분기뿐이고 생산을 계속 낮게 예측했다.
- FARMPRICE 적용: 행위자 모형을 정직하게 추정하면 단순 시계열에 질 수 있다는 직접 증거다. 우리 시험에도 VAR·릿지 비교를 반드시 넣는다.

### 26. The impact of social influence in Australian real-estate: market forecasting with a spatial agent-based model

- 저자·연도·출처: Evans, Glavatskiy, Harré, Prokopenko, 2020, arXiv 2009.06914. [링크](https://arxiv.org/pdf/2009.06914)
- 확인 수준: **원문 확인**(앞 10만 자까지. 연도는 arXiv 번호에서 추정)
- 방법: 지역 38곳의 주택 구매자를 모의하고 베이즈 최적화로 세 매개변수를 맞춘다.
- 자료: 시드니 2006~2019년 월별이며, 뒤 12달씩 세 번 시험한다.
- 확인한 결과: 실제 가격이 ±1 표준편차 범위에 든 비율이 세 기간에 78%, 27%, 86%였다.
- 한계: ARIMA나 지난 값 그대로와 견주지 않았다. 한 기간에는 정점이 생기도록 사후 제약을 걸었다.
- FARMPRICE 적용: 행위자 모형 연구가 단순 기준을 빼는 전형적인 예다. 우리는 기준 없는 결과를 채택 근거로 삼지 않는다.

### 27. A Comparison of Economic Agent-Based Model Calibration Methods

- 저자·연도·출처: Platt, 2020, Journal of Economic Dynamics and Control 113 (arXiv 1902.05938). [링크](https://ar5iv.labs.arxiv.org/html/1902.05938)
- 확인 수준: **원문 확인**(앞 10만 자까지. 큰 모형 결과 표는 못 읽음)
- 방법: 모의 적률법, 정보 기준, 베이즈 추정을 같은 조건에서 견준다.
- 자료: AR(1), 구조 변화 임의보행, 브록-홈즈 모형, 영국 주택 모형의 합성 자료다.
- 확인한 결과: 초록은 베이즈 추정이 목적함수 방식보다 일관되게 나았고, 큰 모형을 믿고 보정하기에는 기법이 더 필요하다고 한다.
- 한계: 참 매개변수를 아는 합성 자료에서의 비교다.
- FARMPRICE 적용: 보정하기 전에 합성 자료로 '참값을 되찾는지'를 먼저 확인한다. 자유 매개변수는 다섯 개 이하로 묶는다.

### 28. Validation of Agent-Based Models in Economics and Finance

- 저자·연도·출처: Fagiolo, Guerini, Lamperti, Moneta, Roventini, 2017, LEM Working Paper 2017/23. [링크](https://www.lem.sssup.it/WPLem/files/2017-23.pdf)
- 확인 수준: **원문 확인**
- 방법: 행위자 모형의 검증 방법을 자료 비교, 보정, 매개변수 탐색의 세 갈래로 정리한다.
- 자료: 검토 논문이다.
- 확인한 결과: 정형화된 사실의 질적 재현이 출판의 표준이라고 적었다.
- 한계: 예측력을 다루지 않는다. 검증은 모형이 나쁘다는 것만 말해 줄 뿐 옳다는 것은 말해 주지 못한다고 한다.
- FARMPRICE 적용: 정형화된 사실(계절 폭, 자기상관, 급등의 비대칭)은 1차 거름망으로만 쓰고, 채택은 표본 밖 오차로 정한다.

### 29. Agent-Based Modeling in Economics and Finance: Past, Present, and Future

- 저자·연도·출처: Axtell, Farmer, 2025, Journal of Economic Literature 63(1). [링크](https://ideas.repec.org/a/aea/jeclit/v63y2025i1p197-287.html)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 경제·금융의 행위자 모형을 폭넓게 정리한다.
- 자료: 검토 논문이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 지지하는 쪽이 쓴 글이다. 예측 성능에 관한 내용은 본문을 읽지 못해 확인하지 못했다.
- FARMPRICE 적용: 배경으로만 인용한다.

### 30. Back-testing the agent-based model AMIRIS for the Austrian day-ahead electricity market

- 저자·연도·출처: Nitsch, Schimeczek, Wehrle, 2021, 작업논문(Zenodo 5726738). [링크](https://zenodo.org/records/5726738/files/Nitsch2021BacktestingAMIRIS.pdf)
- 확인 수준: **원문 확인**
- 방법: 발전소의 한계비용으로 입찰하는 행위자가 시간마다 시장을 청산한다.
- 자료: 오스트리아 2019년 시간별 자료다.
- 확인한 결과: 평균 절대 오차 8.06, 제곱근 오차 12.06유로/MWh, 상관 0.64다. 모의 평균 40.20과 실제 평균 40.06은 거의 같다.
- 한계: 부하와 재생에너지에 실제 값을 넣은 재현으로 보이며(논문이 명시하지는 않음) 단순 기준과의 비교가 없다. 낮은 값은 높게, 높은 값은 낮게 나온다.
- FARMPRICE 적용: 비용 구조를 다 아는 전력에서도 급등을 놓쳤다. 평균이 맞는 것은 예측력의 증거가 아니다. 재고와 비용을 모르는 양파에는 더 불리하다.


## 5. 농식품 행위자 모형과 공급망

### 31. Demand Shocks and Supply Chain Resilience: An Agent-Based Modeling Approach and Application to the Potato Supply Chain

- 저자·연도·출처: Lu, Nguyen, Rahman, Winfree, 2023, NBER/University of Chicago Press 단행본 장. [링크](https://www.nber.org/system/files/chapters/c14614/c14614.pdf)
- 확인 수준: **원문 확인**
- 방법: 농가, 출하업체, 가공업체, 소매, 물류의 다섯 유형을 AnyLogic으로 모의한다. 가격은 수요와 공급의 비율로 한 주 늦게 움직인다.
- 자료: 미국 아이다호 감자이며 이해관계자 면담과 가정값을 쓴다.
- 확인한 결과: 한 달 수요를 5배로 늘리면 수확 직후에는 연평균 신선 가격이 약 139%, 저장 끝에는 약 56% 올랐다.
- 한계: **실제 가격 이력과 견준 검증이 없고** 매개변수 다수가 가정이다.
- FARMPRICE 적용: 저장 채소라 구조가 양파와 가장 가깝다. 유형 구성과 가격 갱신식을 본뜰 수 있지만 예측 근거는 주지 않는다.

### 32. Understanding agricultural market dynamics in times of crisis: The dynamic agent-based network model Agrimate

- 저자·연도·출처: Kuhla, Kubiczek, Otto, 2025, Ecological Economics 231, 108546. [링크](https://publications.pik-potsdam.de/pubman/item/item_31922_1/component/file_31923/1-s2.0-S0921800925000291-main.pdf)
- 확인 수준: **원문 확인**(앞 10만 자까지)
- 방법: 지역 28곳의 저장 공급자, 전략 비축 구매자, 소비자가 두 주 단위로 움직인다.
- 자료: 밀이며 FAOSTAT와 USDA 자료를 쓴다.
- 확인한 결과: 2007/08년과 2010/11년의 세계 가격 급등을 재현했다. 2007년은 흉작, 2010~11년은 수출 제한이 주된 원인이라고 한다.
- 한계: 사후 재현이며 사전 예측이 아니다. 2008년과 2011년의 세계 공급 편차는 부호가 틀렸다.
- FARMPRICE 적용: 급등의 원인을 나누어 설명하는 데 쓰는 방식이다. 양파의 비축 방출·긴급 수입을 '만약' 계산으로 설명할 때 참고한다.

### 33. An Agent-Based Information Management Approach to Smoothen the Pork Cycle in China

- 저자·연도·출처: Osinga, Kramer, Hofstede, Beulens, 2011, Lecture Notes in Economics and Mathematical Systems, 27-38. [링크](https://ideas.repec.org/h/spr/lnechp/978-3-642-21108-9_3.html)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 농가가 늦은 가격 기대로 앞날의 공급을 정하는 중국 돼지 모형이다.
- 자료: 모의 자료로 보인다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 경제 전체의 수요·공급 함수를 농가 한 곳의 결정으로 옮기기가 간단하지 않다고 저자가 적었다.
- FARMPRICE 적용: 돼지 주기의 행위자 모형이 이미 있지만 예측 성적은 확인되지 않았다.

### 34. Modeling the Pork Price Cycle in China Based on the Age Structure of Hogs

- 저자·연도·출처: Peng, 2023, IOS Press, FAIA 230912. [링크](https://ebooks.iospress.nl/pdf/doi/10.3233/FAIA230912)
- 확인 수준: **원문 확인**
- 방법: 암퇘지 다섯 나이층의 마릿수를 농가의 이윤 최대화로 갱신한다.
- 자료: 중국 2006~2022년 가격과 마릿수다.
- 확인한 결과: 모의 가격과 실제 가격의 상관은 전체 0.58인데 2008~2013년에는 **-0.24**였다.
- 한계: 다른 방법과 견주지 않았고 표본 밖 오차가 없다.
- FARMPRICE 적용: 나이 구조만으로 가격 시점을 맞히기 어렵다는 증거다. 우리 시험에서는 마릿수 예측이 먼저 나아지는지를 관문으로 둔다.

### 35. Information Distortion in a Supply Chain: The Bullwhip Effect

- 저자·연도·출처: Lee, Padmanabhan, Whang, 1997, Management Science 43(4). [링크](https://econpapers.repec.org/RePEc:inm:ormnsc:v:43:y:1997:i:4:p:546-558)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 주문의 변동이 상류로 갈수록 커지는 까닭을 이론으로 보인다.
- 자료: 이론 논문이다.
- 확인한 결과: 원인으로 수요 신호 처리, 물량 배급 게임, 묶음 주문, 가격 변동의 네 가지를 든다.
- 한계: 주문과 재고가 이어진 공산품 공급망을 전제로 한다.
- FARMPRICE 적용: 도매 반입량이 소매 수요보다 크게 흔들리는지 분산비로 재 볼 수 있다. 다만 우리 물량 변수는 10차에서 가격 예측을 돕지 못했다.

### 36. Analyzing the Implementation of Digital Twins in the Agri-Food Supply Chain

- 저자·연도·출처: Melesse, Franciosi, Di Pasquale, Riemma, 2023, Logistics 7(2), 33. [링크](https://ideas.repec.org/a/gam/jlogis/v7y2023i2p33-d1168879.html)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 디지털 트윈 논문 50편을 체계적으로 검토한다.
- 자료: 논문 50편이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 실제 도입이 초기 단계라고 적었다.
- FARMPRICE 적용: 실시간 재고·물류 자료가 전제다. 우리는 그 자료가 없으므로 이름만 붙인 트윈을 만들지 않는다.

### 37. Implementation of digital twins in the food supply chain: a review and conceptual framework

- 저자·연도·출처: Huang, Ghadge, Yates, 2024, International Journal of Production Research. [링크](https://dspace.lib.cranfield.ac.uk/handle/1826/20739)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 식품 공급망 디지털 트윈 논문을 검토하고 도입 단계를 제안한다.
- 자료: 2012~2023년 논문 81편이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 개념 틀이며 가격 예측 성적이 없다.
- FARMPRICE 적용: 앞의 것과 같다. 감시와 '만약' 계산이 주된 쓰임이다.


## 6. 기대 형성, 거미집, 돼지 주기

### 38. A Rational Route to Randomness

- 저자·연도·출처: Brock, Hommes, 1997, Econometrica 65(5), 1059-1096. [링크](https://econpapers.repec.org/RePEc:ecm:emetrp:v:65:y:1997:i:5:p:1059-1096)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 생산자가 지난 이윤을 보고 예측 규칙을 바꾸는 거미집 모형이다.
- 자료: 이론 논문이다.
- 확인한 결과: 합리적 예측에 비용이 들고 규칙을 빨리 바꾸면 혼돈이 생길 수 있음을 보였다.
- 한계: 모형이 혼돈이면 구조가 맞아도 먼 예측은 어렵다.
- FARMPRICE 적용: '최근에 잘 맞은 규칙으로 옮겨 간다'는 생각은 예측 결합의 비중 규칙으로 바로 시험할 수 있다.

### 39. The heterogeneous expectations hypothesis: Some evidence from the lab

- 저자·연도·출처: Hommes, 2011, Journal of Economic Dynamics and Control 35, 1-24. [링크](https://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/HeterogeneousExpectationsHypothesisLabEvidence.CHommes2011.pdf)
- 확인 수준: **원문 확인**
- 방법: 가격 예측 실험을 모아 네 규칙(적응, 약한 추세, 강한 추세, 기준점 조정)의 전환 모형을 맞춘다.
- 자료: 거미집, 자산 시장, 거시 실험의 참가자 자료다.
- 확인한 결과: 생산자 시장처럼 되먹임이 음이면 값이 기준으로 돌아오고, 자산 시장처럼 양이면 추세를 좇아 오래 벗어난다.
- 한계: 실험실 자료이며 매개변수 전이가 확인되지 않았다.
- FARMPRICE 적용: 양파는 저장기에 양의 되먹임(더 오를 것 같아 붙잡음), 다음 작기에 음의 되먹임(면적 증가)이 함께 있다고 볼 수 있다. 이는 이 문서의 해석이며 기간별로 다른 규칙을 쓸 까닭이 된다.

### 40. Learning to Learn: A Case for the Heterogeneous Expectations Hypothesis in Industrialized Markets

- 저자·연도·출처: Ng, Chen, 2016, International Journal of Food System Dynamics 7(3), 196-212. [링크](https://ageconsearch.umn.edu/record/244545/files/02-Desmond%20W.%20Ng_%20Liming%20Chen%20-586-2004-1-PB.pdf)
- 확인 수준: **원문 확인**
- 방법: 양돈업자를 단순·학습·합리의 세 무리로 나눈 거미집 모형이다.
- 자료: 실제 자료가 없는 이론 논문이다.
- 확인한 결과: 무리 구성 지수가 0.5 이상이면 값이 수렴한다는 이론 결과를 낸다.
- 한계: 문턱값은 추정이 아니라 가정에서 나온다.
- FARMPRICE 적용: 무리 비율을 우리 자료로 식별할 수 없으므로 방향만 참고한다.

### 41. Cobweb Theory, Market Stability, and Price Expectations

- 저자·연도·출처: Poitras, 2023, Journal of the History of Economic Thought 45(1), 137-161. [링크](https://www.cambridge.org/core/product/EF014F2F0378CB5CE259E12E5CDD5C2D/core-reader)
- 확인 수준: **원문 확인**(앞 10만 자까지. Ezekiel(1938)의 원문은 읽지 않았고 이 논문의 서술로만 확인했다)
- 방법: 거미집 이론이 단순 기대에서 적응 기대, 합리적 기대로 바뀐 역사를 다룬다.
- 자료: 학설사다.
- 확인한 결과: 1935년 영국 돼지 시장 연구(Coase와 Fowler)는 양돈업자가 수익성에 시차 없이 반응했다고 보아 단순 거미집을 반박했다.
- 한계: 정량 예측은 없다.
- FARMPRICE 적용: '작년 가격이 높았으니 올해 늘어난다'는 규칙은 백 년 가까이 반박이 있던 가설이다. 전제로 두지 말고 면적 자료로 먼저 확인한다.

### 42. On Nonlinear Dynamics: The Case of the Pork Cycle

- 저자·연도·출처: Chavas, Holt, 1991, American Journal of Agricultural Economics 73(3), 819-828. [링크](https://agris.fao.org/search/en/records/65df26d463b8185d9cab1d75)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 돼지·옥수수 가격비에 비선형 동학 검정을 한다.
- 자료: 미국 가격비 자료다. 기간은 확인하지 못했다.
- 확인한 결과: 주기가 비선형이며 혼돈의 증거가 일부 있고, 소수의 상태 변수로 충분히 설명되지 않는다고 결론지었다.
- 한계: 예측 시험이 초록에 없다.
- FARMPRICE 적용: 변수 서너 개짜리 돼지 행위자 모형이 충분하지 않을 것이라는 반대 증거다.

### 43. Nonlinear Dynamics and Structural Change in the U.S. Hog-Corn Cycle: A Time-Varying STAR Approach

- 저자·연도·출처: Holt, Craig, 2006, American Journal of Agricultural Economics 88(1), 215-233. [링크](https://agris.fao.org/search/en/records/65df57240f3e94b9e5d792fb)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 시간에 따라 바뀌는 평활 전이 자기회귀를 맞춘다.
- 자료: 미국 월별 1910~2004년이다.
- 확인한 결과: 비선형, 국면에 따른 움직임, 매개변수 변화의 증거를 찾았다.
- 한계: 95년 자료로 얻은 결과이고 표본 밖 성적은 확인하지 못했다.
- FARMPRICE 적용: 우리는 15년쯤이라 같은 복잡도를 감당할 수 없다. 국면별 모델이 이미 탈락한 것과 맞는다.

### 44. Economic Dynamics of the German Hog-Price Cycle

- 저자·연도·출처: Berg, Huffaker, 2015, International Journal of Food System Dynamics 6(2), 64-80. [링크](https://ageconsearch.umn.edu/record/208872/files/1-Berg-485-1626-1-PB.pdf)
- 확인 수준: **원문 확인**
- 방법: 특이 스펙트럼 분석으로 주기를 뽑고 5차 비선형 모형으로 흉내 낸다.
- 자료: 독일 노르트라인베스트팔렌 주별 1990~2011년, 1,144개다.
- 확인한 결과: 약 5년과 1년의 주기가 뚜렷했다.
- 한계: 저자는 이 동학 때문에 몇 주를 넘는 가격 예측이 어렵다고 주장한다. 예측 시험은 직접 하지 않았고 모형 매개변수는 추정값이 아니다.
- FARMPRICE 적용: 5년 주기는 우리 자료에 세 번쯤만 들어 있다. 주기 항을 넣으면 과적합하기 쉽다.

### 45. On information and market dynamics: The case of the U.S. beef market

- 저자·연도·출처: Chavas, 2000, Journal of Economic Dynamics and Control 24(5-7), 833-853. [링크](https://ideas.repec.org/a/eee/dyncon/v24y2000i5-7p833-853.html)
- 확인 수준: **초록·검색 결과만 확인**(서지만 확인했다. 초록이 제공되지 않았다)
- 방법: 확인하지 못했다.
- 자료: 미국 소고기 시장이라는 것만 제목으로 확인했다.
- 확인한 결과: 확인하지 못했다.
- 한계: 내용을 읽지 못했으므로 근거로 쓰지 않는다.
- FARMPRICE 적용: 나중에 원문을 구하면 한우의 기대 형성 비율을 볼 후보다.


## 7. 경쟁적 저장 이론과 한국 저장 채소

### 46. Competitive Storage and Commodity Price Dynamics

- 저자·연도·출처: Deaton, Laroque, 1996, Journal of Political Economy 104(5). [링크](https://www.princeton.edu/~deaton/downloads/Competitive_Storage_and_Commodity_Price_Dynamics.pdf)
- 확인 수준: **원문 확인**(5차에서 본문 미확인이던 것을 이번에 읽음)
- 방법: 경쟁적 저장 모형을 가격만으로 추정한다.
- 자료: 12개 상품의 연 가격 1900~1987년이다.
- 확인한 결과: 실제 1차 자기상관은 0.62~0.90인데 저장만으로는 0.19~0.42쯤만 나온다. 이어짐의 대부분은 수요나 공급 자체에서 온다고 결론지었다.
- 한계: 연 자료이며, 재고가 바닥난 높은 가격에서 단순 AR(1)이 더 맞는 부분이 있었다.
- FARMPRICE 적용: 저장 이론만 넣어도 '최근 가격이 이어진다'는 정보를 넘기 어렵다. 우리 기준은 이미 그 정보를 쓴다.

### 47. The empirical relevance of the competitive storage model

- 저자·연도·출처: Cafiero, Bobenrieth, Bobenrieth, Wright, 2011, Journal of Econometrics 162(1), 44-54. [링크](https://econpapers.repec.org/RePEc:eee:econom:v:162:y:2011:i:1:p:44-54)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 앞 논문을 더 촘촘한 격자로 다시 푼다.
- 자료: 커피, 구리, 황마, 옥수수, 팜유, 설탕, 주석의 일곱 상품이다.
- 확인한 결과: 계산을 정밀하게 하면 저장 모형이 높은 자기상관을 낼 수 있고, 재고 고갈은 설탕 말고는 드물다고 한다.
- 한계: 설명력에 관한 결과이지 표본 밖 예측이 아니다.
- FARMPRICE 적용: 저장 모형을 풀 때 격자를 촘촘히 해야 결론이 뒤집히지 않는다는 실무 교훈이다.

### 48. Storage and Commodity Markets

- 저자·연도·출처: Williams, Wright, 1991, Cambridge University Press. [링크](https://www.cambridge.org/core/books/storage-and-commodity-markets/introduction/34A2918E4FC0AE4FCC30EBADAA90339B)
- 확인 수준: **초록·검색 결과만 확인**(서론 소개만)
- 방법: 산업 전체의 저장이 가격을 얼마나 안정시키는지를 다룬 표준 교과서다.
- 자료: 이론과 모의실험이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 본문은 읽지 못했다.
- FARMPRICE 적용: 저장은 음수가 될 수 없으므로 재고가 바닥나면 가격이 급등한다는 틀의 출처다. 양파 3~4월에 해당한다.

### 49. The Role of Storage in Commodity Markets: Indirect Inference Based on Grains Data

- 저자·연도·출처: Gouel, Legrand, 2025, Quantitative Economics 16(2) (읽은 판은 NCCC-134, 2021). [링크](https://ageconsearch.umn.edu/record/316404/files/Gouel_Legrand_NCCC-134_2021.pdf)
- 확인 수준: **원문 확인**(회의 발표판, 앞 10만 자까지)
- 방법: 가격과 물량을 함께 써서 저장 모형을 간접 추론으로 추정한다.
- 자료: 세계 곡물 연 자료 1961~2017년이다.
- 확인한 결과: 가격 자기상관 0.87 가운데 51%를 저장이, 약 3분의 1을 추세가 설명한다고 나눴다.
- 한계: 과잉식별 검정이 모형을 기각했다(p=0.034). 가격과 소비의 상관은 실제 -0.49인데 모형은 -0.07이다.
- FARMPRICE 적용: 가장 발전한 저장 모형도 수요 쪽이 맞지 않는다. 물량 자료가 있어야 식별되므로 가격만으로 양파 저장을 추정하지 않는다.

### 50. Estimating the Competitive Storage Model with Stochastic Trends in Commodity Prices

- 저자·연도·출처: Osmundsen, Kleppe, Liesenfeld, Oglend, 2020, arXiv 2001.03984. [링크](https://arxiv.org/pdf/2001.03984)
- 확인 수준: **이전 차수 확인**(4차 34번)
- 방법: 저장 모형과 확률 추세를 함께 추정한다.
- 자료: 커피, 면화, 알루미늄, 천연가스 월별이다.
- 확인한 결과: 4차 기록에 따르면 월 가격 변동의 53~81%를 추세가 설명한다.
- 한계: 예측 시험이 없다.
- FARMPRICE 적용: 저장 몫보다 추세 몫이 크다는 점이 앞의 두 결과와 이어진다.

### 51. 양념채소 저장 실태와 효율적인 수급안정체계 구축 방안 -마늘·양파를 중심으로-

- 저자·연도·출처: 김성우 외 (KREI R787), 2016, 한국농촌경제연구원 연구보고. [링크](https://repository.krei.re.kr/handle/2018.oak/21784)
- 확인 수준: **초록·검색 결과만 확인**(서지 화면의 긴 초록. 3차에서 업체 수와 저장량만 인용한 보고서)
- 방법: 저장업체를 조사하고 공급 감소의 영향을 모의한다.
- 자료: 저장업체 조사다. 양파 저장업체는 약 800곳, 연 저장량은 61만 4천~66만 7천 톤이다.
- 확인한 결과: 업체의 가장 큰 어려움은 가격 등락 위험(25.5%)이다. 양파 공급이 10~40% 줄면 저장량은 9.5~15.9% 줄고 저장 출하기 가격은 4.1~29.3% 오르는 것으로 모의했다.
- 한계: 십 년 전 조사이고 표본 밖 예측이 아니다.
- FARMPRICE 적용: 공급이 40% 줄어도 저장이 16%만 준다는 결과는 저장이 덜 조절된다는 뜻이다. 작은 모형의 저장 반응 범위를 이 값으로 묶을 수 있다.

### 52. 양념 채소 저장의 수급 안정 및 경제적 효과 분석

- 저자·연도·출처: 김성우, 2018, 농업경영·정책연구 45(3), 398-420. [링크](https://scholar.kyobobook.co.kr/article/detail/4010026988226)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 시장 균형 모의실험으로 저장 감소의 영향을 본다.
- 자료: 양파와 마늘이다.
- 확인한 결과: 저장이 줄면 수확기 가격이 내리고 비수확기 가격이 오르며, 양파는 수확기 쪽 영향이 더 크다고 한다. 수치는 확인하지 못했다.
- 한계: 초록만 읽었다.
- FARMPRICE 적용: 6~7월의 저장 입고 수요가 수확기 가격을 받친다는 방향을 준다. 6~7월 가격의 해석에 쓴다.

### 53. 양념채소류 저장량 추정 개선방안 연구 (KREI E2025-02)

- 저자·연도·출처: 박영구, 신성철, 이미숙, 2025, 한국농촌경제연구원. [링크](https://repository.krei.re.kr/bitstream/2018.oak/32773/1/E2025-02.pdf)
- 확인 수준: **이전 차수 확인**(4차 11번)
- 방법: 저장량 추정 방식을 다시 만든다.
- 자료: 양파와 마늘 저장업체 표본 150곳쯤이다.
- 확인한 결과: 4차 기록에 따르면 새 추정이 공표값과 7.0~13.6% 다르고, 2024년산 재고의 전년 대비 부호가 +3.3%에서 -4.6%로 바뀐다.
- 한계: 확인할 공식 통계가 없다.
- FARMPRICE 적용: 재고를 참값으로 두는 모형은 처음부터 흔들린다. 재고는 '오차가 있는 관측'으로 두고 폭을 10% 안팎으로 잡아야 한다.

### 54. An Analysis of the Impact of Climate Change on the Korean Onion Market

- 저자·연도·출처: Baek, Kim, 2020, Journal of Industrial Distribution & Business 11(3), 39-50. [링크](https://koreascience.kr/article/JAKO202014862060591.pdf)
- 확인 수준: **원문 확인**
- 방법: 면적, 단수, 수요, 수입을 잇는 연 단위 동태 부분균형 모형이다.
- 자료: 한국 양파 1988~2018년 연 자료다.
- 확인한 결과: 기후 시나리오에서 단수가 약 4% 늘고 가격이 3.7~17.4% 내렸다. 연 가격 변동성은 46%에서 56%로 커졌다.
- 한계: 2014~2018년을 다시 계산한 것이며 사전 예측이 아니다. 지역 차이와 대체 작물이 없다.
- FARMPRICE 적용: 한국 양파 구조모형의 방정식 구성을 빌릴 수 있다. 정태 모형보다 동태 모형의 가격 반응이 작다는 점은 충격을 과하게 전달하지 말라는 뜻이다.

### 55. The Economic Impact of Government Purchases on the Price Volatility of Korean Dried Red Pepper

- 저자·연도·출처: Park, Kim, 2018, International Journal of Industrial Distribution & Business 9(10), 73-82. [링크](https://www.koreascience.or.kr/article/JAKO201816357066599.pdf)
- 확인 수준: **원문 확인**
- 방법: 월 단위 재고가 있는 동태 부분균형 모형을 푼다.
- 자료: 한국 건고추 월별 2000~2015년이고 KREI 월보의 재고를 쓴다.
- 확인한 결과: 정부가 7천 톤을 사지 않았다면 도매가가 10월 약 33.2%, 11월 약 12.5% 낮았을 것이라고 계산했다.
- 한계: 일부 탄력성은 가정값이고 소비 수요가 빠져 있다.
- FARMPRICE 적용: 정부 수매·방출의 효과가 두 달쯤 몰린다는 단서다. 양파 비축 발표를 '만약' 계산으로 보여 줄 때 본보기가 된다.

### 56. 농산물 조기예보지수 개발을 위한 위기구간 추정: 양파를 중심으로

- 저자·연도·출처: 김관수, 김정호, 안동환, 2010, 33(4), 19-41 (파일 이름 표기 RE33-4. 학술지 이름은 원문 화면에서 확인 못 함). [링크](https://ageconsearch.umn.edu/record/330402/files/RE33-4-02.PDF)
- 확인 수준: **원문 확인**
- 방법: 중앙값과 확률밀도로 달마다 가격 위기 단계를 나눈다.
- 자료: 가락시장 양파 월별 2005-01~2010-03이다.
- 확인한 결과: 2010년 2월까지 하락 위기 13번, 상승 위기 10번을 집어냈다.
- 한계: 문턱을 전문가 판단으로 정했고 적중률 검정이 없다. KREI 가격 전망에 기댄다.
- FARMPRICE 적용: 가격 점예측 대신 '평년 대비 급등 확률'을 목표로 삼는 방식의 국내 선례다.


## 8. 농가의 판매·재배 행동

### 57. The disposition effect in farmers' selling behavior: an experimental investigation

- 저자·연도·출처: Vollmer, Hermann, Mußhoff, 2019, Agricultural Economics 50(2), 177-189 (읽은 판은 Göttingen DP 1701, 2017). [링크](https://ageconsearch.umn.edu/record/260767/files/DARE_1701.pdf)
- 확인 수준: **원문 확인**(작업논문판)
- 방법: 저장한 물건을 언제 팔지 정하는 유인 실험이다.
- 자료: 독일 농민 112명이다.
- 확인한 결과: 이익일 때 파는 비율 0.330이 손실일 때 0.150보다 높아 처분 효과가 0.183이었다(p<0.001).
- 한계: 표본이 젊고 학력이 높으며 설명력(수정 R²)이 0.036이다. 실험실의 비용 기준이다.
- FARMPRICE 적용: 저장업체가 입고가보다 낮으면 버티고 넘으면 판다는 가설의 근거다. 시장 가격까지 움직이는지는 이 논문이 말해 주지 않는다.

### 58. Formation and Adaptation of Reference Prices in Grain Marketing: An Experimental Study

- 저자·연도·출처: Mattos, Poirier, 2013, AAEA & CAES 공동 학술대회. [링크](https://ageconsearch.umn.edu/record/149672/files/Mattos_Poirier_AAEA_2013.pdf)
- 확인 수준: **원문 확인**
- 방법: 밀 판매를 열 달 동안 되풀이하는 실험에서 기준 가격을 물어본다.
- 자료: 캐나다 매니토바 생산자 75명, 관측 1,297개다.
- 확인한 결과: 기준 가격은 최근 평균과 지금까지의 최고가에 묶였다. 시장이 1달러 오르면 만족 가격이 약 0.49달러 오르지만 1달러 내리면 약 0.25달러만 내렸다.
- 한계: 모의 가격이고 표본이 작으며 상승장 때 했다.
- FARMPRICE 적용: 기준 가격을 '입고 뒤 최고가와 최근 평균의 가중값'으로 만들고 내릴 때 절반만 따라가게 하는 구체적 숫자를 준다.

### 59. Reference Dependence in Commodity Marketing: Understanding Differences in Marketing Outcomes Among Farmers

- 저자·연도·출처: Dhakal, Janzen, 2026, NCCC-134 학술대회. [링크](https://farmdoc.illinois.edu/assets/meetings/nccc134/conf_2026/pdf/Aayush_Dhakal_Reference_Pricing_Dhakal_Janzen_NCCC134.pdf)
- 확인 수준: **원문 확인**
- 방법: 농가별 비용과 지난해 받은 값을 기준점으로 둔 패널·혼합 모형이다.
- 자료: 미국 일리노이 농가 약 5천 곳, 2003~2023년이다.
- 확인한 결과: 선물 가격이 지난해 받은 값보다 낮으면 옥수수 판매 비율이 약 6%포인트 줄었다. 비용보다 낮을 때는 1.4%포인트 줄었다.
- 한계: 연 1회 기록이라 시점을 모르고 인과 추정이 아니다.
- FARMPRICE 적용: 실험이 아닌 실제 장부에서도 기준 가격 효과가 나왔다. 비용보다 **지난해 가격**이 더 센 기준점이라는 점을 변수 설계에 쓴다.

### 60. How does food supply respond to high and volatile international food prices?

- 저자·연도·출처: Haile, Kalkuhl, von Braun, 2013, 아프리카농업경제학회 학술대회. [링크](https://ageconsearch.umn.edu/record/161472/files/Mekbib%20G.%20Haile_%20Matthias%20Kalkuhl%20and%20Joachim%20von%20Braun.pdf)
- 확인 수준: **원문 확인**(Nerlove(1956)의 원문은 읽지 않았고 이 논문의 인용으로만 확인했다)
- 방법: Nerlove의 부분 조정과 적응 기대를 따르는 재배 면적 반응식이다.
- 자료: 세계 밀, 콩, 옥수수, 쌀 1961~2010년이다.
- 확인한 결과: 단기 자기 가격 탄력성은 쌀 거의 0, 밀 약 0.07, 콩·옥수수 약 0.1~0.14다. 가격 변동성은 밀 면적을 줄였다(약 -0.17).
- 한계: 국제 곡물이며 단수 반응이 빠져 있다.
- FARMPRICE 적용: 면적 반응이 작으므로 거미집의 되먹임도 작을 것이다. 채소는 다를 수 있어 우리 자료로 따로 잰다.

### 61. Analysis of the relationship between garlic and onion acreage response

- 저자·연도·출처: Lee, Hong, 2016, Korean Journal of Agricultural Science 43(1), 136-143. [링크](https://koreascience.kr/article/JAKO201611059007891.pdf)
- 확인 수준: **원문 확인**
- 방법: 면적과 농가 수취가의 VAR 모형이다.
- 자료: 한국 1980~2015년 연 35개다.
- 확인한 결과: 공적분이 없어 장기 탄력성을 내지 못했다. 양파 가격이 마늘 면적을 줄였지만(약 -0.11) 양파 식에서 마늘 가격은 유의하지 않았다.
- 한계: 연평균 가격이라 심기 직전 가격이 아니고 관측이 적다.
- FARMPRICE 적용: 한국 양파의 거미집은 연 자료에서 약하게만 보인다. 심기 직전(8~10월) 가격으로 바꾸어 다시 재면 새 시험이 된다.


## 9. 가격 전이, 환율, 수요 체계

### 62. Prices Rise Faster than They Fall

- 저자·연도·출처: Peltzman, 2000, Journal of Political Economy 108(3), 466-502. [링크](https://scispace.com/papers/prices-rise-faster-than-they-fall-3gb585zo5h)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 원가 상승과 하락에 대한 가격 반응을 견준다.
- 자료: 미국 소비재 77개와 생산재 165개다.
- 확인한 결과: 세 시장 가운데 두 곳 넘게 오를 때 더 빨랐다. 처음 반응이 적어도 두 배이고 차이가 5~8개월 갔다.
- 한계: 농산물 도매가가 아니라 하류 가격의 이야기다. 슈퍼마켓 한 곳에서는 비대칭이 없었다.
- FARMPRICE 적용: 소매가를 예측할 때의 근거다. 도매가 예측에는 바로 쓰이지 않는다.

### 63. Asymmetric Price Transmission: A Survey

- 저자·연도·출처: Meyer, von Cramon-Taubadel, 2004, Journal of Agricultural Economics 55(3), 581-611. [링크](https://ideas.repec.org/a/bla/jageco/v55y2004i3p581-611.html)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 비대칭 전이의 원인, 유형, 추정법을 정리한다.
- 자료: 검토 논문이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 문헌이 통일되지 않았고 결론에 이르지 못했으며 방법 위주라고 스스로 평가한다.
- FARMPRICE 적용: 비대칭 유의성은 추정법에 따라 바뀐다. 검정 결과가 아니라 표본 밖 개선으로 판단한다.

### 64. 돼지고기의 소매 유통채널별 비대칭적 가격전이

- 저자·연도·출처: 장재봉, 2020, 농업경제연구 61(3), 63-80. [링크](https://scholar.kyobobook.co.kr/article/detail/4010027940205)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 시차 분포와 비대칭 오차 수정 모형이다.
- 자료: 한국 일별 2017-01~2020-03이며 국산과 수입 돼지고기다.
- 확인한 결과: 정육점은 대칭이었고 대형마트는 단기에 오를 때 더 빨랐다.
- 한계: 초록만 읽었고 예측 시험은 확인하지 못했다.
- FARMPRICE 적용: 소매 예측을 하면 채널별로 나눈다. 채널을 섞은 소비자가격에서 비대칭이 흐려진 3차 결과를 설명할 수 있다.

### 65. Asymmetric price transmission in the distribution channels of pork: Focusing on the effect of policy regulation of Sunday sales by hypermarkets in Korea

- 저자·연도·출처: Lim, Ahn, 2020, Agricultural Economics (AGRICECON) 66(11), 499-509. [링크](https://agris.fao.org/search/en/records/67598dd9c7a957febdfbffd7)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 부분 조정 모형으로 도매에서 소매로의 전이를 본다.
- 자료: 한국 돼지고기다. 기간은 확인하지 못했다.
- 확인한 결과: 일요일 영업 규제 뒤 전통시장 쪽 비대칭은 줄었지만 도매와 대형마트 사이의 비효율은 남았다.
- 한계: 초록만 읽었다.
- FARMPRICE 적용: 전이 계수가 정책으로 바뀐다. 오래된 자료로 배운 전이식을 고정하지 않는다.

### 66. An Asymmetric Price Transmission Analysis in the U.S. Pork Market Using Threshold Co-integration Analysis

- 저자·연도·출처: Yoon, Brown, 2018, 농촌경제(Journal of Rural Development) 41 특별호. [링크](https://ageconsearch.umn.edu/record/303004/files/RE41-5-02.pdf)
- 확인 수준: **원문 확인**(4차에서도 원문을 읽은 논문을 다시 열었다)
- 방법: 문턱 공적분과 비대칭 오차 수정 모형이다.
- 자료: 미국 월별 2005~2015년 132개다.
- 확인한 결과: 도매는 산지 가격이 오를 때의 이탈을 약 8.8개월, 내릴 때를 약 39.8개월에 바로잡았다.
- 한계: 표본이 작고 앞선 미국 연구와 일부 어긋난다. 예측 시험이 없다.
- FARMPRICE 적용: 월 132개로 얻은 비대칭이 얼마나 불안정한지 보여 준다. 우리 표본도 비슷한 크기다.

### 67. Price Transmission, Threshold Behavior, and Asymmetric Adjustment in the U.S. Pork Sector

- 저자·연도·출처: Harper, Goodwin, 1999, AAEA 학술대회. [링크](https://ageconsearch.umn.edu/record/21666/files/sp99ha03.pdf)
- 확인 수준: **원문 확인**
- 방법: 두 문턱 세 국면의 오차 수정 모형이다.
- 자료: 미국 주별 1987~1999년 626개다.
- 확인한 결과: 비대칭은 작고 주로 초기에 나타나며 최근 자료에서는 뚜렷하지 않았다.
- 한계: 추정값 표가 없고 표본 밖 비교가 없다.
- FARMPRICE 적용: 같은 나라 돼지에서도 결론이 앞 논문과 다르다. 비대칭을 핵심 가설로 삼지 않는다.

### 68. COVID-19 전후 환율이 식품 물가에 미치는 비대칭성에 대한 연구

- 저자·연도·출처: 석준호, 정대희, 문한필, 2023, 농촌경제 46(3), 129-148. [링크](https://repository.krei.re.kr/bitstream/2018.oak/30445/1/RE46-3-06.pdf)
- 확인 수준: **원문 확인**
- 방법: 비선형 자기회귀 시차 모형(NARDL)이다.
- 자료: 한국 월별이며 코로나 이전 36개, 이후 40개다.
- 확인한 결과: 이전에는 장기 관계가 없었다. 이후에는 환율이 1% 오르면 식품 물가가 장기에 약 0.5% 올랐다.
- 한계: 표본이 아주 작고 수입 원료 가격을 넣지 않았다.
- FARMPRICE 적용: 전이가 기간에 따라 있다가 없다가 한다. 환율 요인이 6차까지의 시험에서 떨어진 것과 맞는다.

### 69. Spikes and Pass-Through of Global Grain Prices on the Korean Agricultural and Food Markets

- 저자·연도·출처: Han, Lee, 2009, 農業経済研究 81(2). [링크](https://ageconsearch.umn.edu/record/164918/files/Volume%2081_%20Issue%2002_%20September%202009_6_.pdf)
- 확인 수준: **원문 확인**
- 방법: VAR와 벡터 오차 수정 모형의 분산 분해다.
- 자료: 한국 월별 1995~2008년이다.
- 확인한 결과: 24개월 뒤 수입 곡물 가격이 사료 가격 변동의 약 52%, 육류 생산자물가의 약 39%, 육류 소비자물가의 약 4%를 설명했다.
- 한계: 변수 순서에 따라 바뀌는 분해이고 예측 시험이 아니다.
- FARMPRICE 적용: 사료비가 돼지에 닿기까지 1~2년이 걸린다. 연간 예측에서만 뜻이 있지만 관측할 해가 적다.

### 70. Measuring Agricultural Price Shocks in a Small Open Economy: Imported Crop in South Korea

- 저자·연도·출처: Kang, Lee, 2024, NCCC-134 학술대회. [링크](https://ageconsearch.umn.edu/record/379007/files/Kang_Lee_NCCC-134_2024.pdf)
- 확인 수준: **원문 확인**
- 방법: 기업 재무 자료로 마진을 추정해 수입 작물 원가의 전가율을 구한다.
- 자료: 한국 식품·음료 기업 10,780곳, 2000~2021년이다.
- 확인한 결과: 평균 전가 탄력성은 약 0.195, 업종별로 0.085~0.510이다.
- 한계: 가공식품이며 환율 전가를 따로 재지 않았다.
- FARMPRICE 적용: 전가가 부분적이고 업종마다 다르다는 상한의 감을 준다. 신선 양파와 돼지 도매가에는 직접 쓰지 않는다.

### 71. 돼지고기 수급 및 유통체계 분석 (KREI P262)

- 저자·연도·출처: 국승용, 이용건, 이형우, 김명수, 2020, 한국농촌경제연구원 정책연구보고. [링크](https://repository.krei.re.kr/bitstream/2018.oak/25603/1/P262.pdf)
- 확인 수준: **원문 확인**(앞 10만 자까지)
- 방법: 유통 단계 조사와 산업연관 가격 파급 분석이다.
- 자료: 한국 돼지고기 2000~2019년이다.
- 확인한 결과: 2019년 냉장 국산 삼겹살 소매가는 수입 냉동의 1.92배다. 환율이 10% 오르면 양돈 부문 가격이 2.84% 오르는 것으로 계산했다.
- 한계: 산업연관 계산은 전가가 다 된다고 가정하고 시점이 없다.
- FARMPRICE 적용: 환율 10%라는 큰 변화도 3% 미만이다. 달마다의 환율 변화로 지금의 오차(다음 달 약 4%)를 줄이기는 어렵다.

### 72. AIDS모형을 이용한 육류수요변화 요인 분석

- 저자·연도·출처: 김원태, 2017, 농업경영·정책연구 44(3), 389-409. [링크](https://scholar.kyobobook.co.kr/article/detail/4010025929501)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 선형 근사 준이상 수요 체계(LA/AIDS)를 SUR로 추정한다.
- 자료: 원산지별 육류 소비 자료다. 기간은 확인하지 못했다.
- 확인한 결과: 국산 돼지고기의 자기 가격 탄력성은 약 -0.66, 지출 탄력성은 약 0.80이다. **다른 고기 가격의 대체 탄력성은 유의하지 않았다.**
- 한계: 초록만 읽었다.
- FARMPRICE 적용: 수입육이나 한우 가격을 돼지 예측에 넣어도 얻을 것이 적다는 수요 쪽 근거다. 공급 충격을 가격으로 바꿀 때 -0.66을 상식 확인에 쓴다.

### 73. Demand for Meat in Korea: Estimation and Test for Structural Change

- 저자·연도·출처: Lee, Koo, Yang, 1992, North Dakota State University AER 288. [링크](https://ageconsearch.umn.edu/record/23434/files/aer288.pdf)
- 확인 수준: **원문 확인**
- 방법: 계수가 서서히 바뀌는 LA/AIDS다.
- 자료: 한국 연 1970~1989년이다.
- 확인한 결과: 1977년쯤 구조 변화가 있었고 그 뒤 돼지 수요는 가격에 덜 민감해졌다.
- 한계: 아주 오래된 연 20개 자료다.
- FARMPRICE 적용: 수요 탄력성이 시간에 따라 바뀐다는 점만 쓴다.

### 74. Estimation of the Demand Elasticities of Meat in South Korea: A System-wide Approach

- 저자·연도·출처: 김원년, Batbayar, Dandarchuluun, 2015, Journal of The Korean Data Analysis Society 17(2), 639-646. [링크](https://scholar.korea.ac.kr/handle/2021.sw.korea/95293?mode=full)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 네 품목 수요 체계를 SUR로 추정한다.
- 자료: 한국 분기 2003~2012년이다.
- 확인한 결과: 교차 가격 탄력성이 유의하다고 한다. 값은 확인하지 못했다.
- 한계: 초록만 읽었다.
- FARMPRICE 적용: 앞의 2017년 연구와 대체 관계의 결론이 다르다. 대체 효과는 불확실한 것으로 둔다.

### 75. Price relationship among domestic and imported beef products in South Korea

- 저자·연도·출처: Moon, Seok, 2021, Empirical Economics 61(6). [링크](https://ideas.repec.org/a/spr/empeco/v61y2021i6d10.1007_s00181-021-02014-6.html)
- 확인 수준: **이전 차수 확인**(4차 21번. 그때도 초록만 확인)
- 방법: 국산과 수입 소고기 가격 관계를 분석한다.
- 자료: 한국 월별 2009~2016년이다.
- 확인한 결과: 4차 기록에 따르면 수입 소고기는 육우와 경쟁하지만 한우와는 경쟁하지 않는다.
- 한계: 예측 시험이 없다.
- FARMPRICE 적용: 한우에 수입 가격을 넣지 않는 근거다.


## 10. 예측 평가, 결합, 기타 모형

### 76. The M5 Accuracy competition: Results, findings and conclusions

- 저자·연도·출처: Makridakis, Spiliotis, Assimakopoulos, 2022, International Journal of Forecasting 38(4), 1346-1364 (읽은 판은 2020년 초고). [링크](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)
- 확인 수준: **원문 확인**(초고, 앞 10만 자까지)
- 방법: 월마트 판매 예측 대회의 결과를 분석한다.
- 자료: 시계열 42,840개와 5,507팀이다.
- 확인한 결과: 우승 방법은 가장 좋은 기준보다 22.4% 나았지만, 그 기준을 이긴 팀은 7.5%뿐이다. 상위 다섯 방법을 같은 비중으로 섞으면 우승 방법보다 약 2% 더 나았다.
- 한계: 서로 배울 시계열이 수만 개인 판매량 문제다.
- FARMPRICE 적용: 기준이 강하면 대부분의 새 모델이 진다. 행위자 모형도 같은 비중 결합에 더했을 때의 이득으로만 평가한다.

### 77. A Reality Check for Data Snooping

- 저자·연도·출처: White, 2000, Econometrica 68(5), 1097-1126. [링크](https://econometricsociety.org/publications/econometrica/browse/2000/09/01/reality-check-data-snooping)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 여러 모델을 뒤진 뒤 가장 좋은 모델이 기준을 정말 이기는지 검정한다.
- 자료: 방법 논문이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 아주 나쁜 후보를 섞으면 검정력이 떨어진다(아래 Hansen의 지적).
- FARMPRICE 적용: 11차에서 돌린 모든 모의 설정을 후보 수에 넣는다.

### 78. Asymptotic Tests of Composite Hypotheses

- 저자·연도·출처: Hansen, 2003, Brown University WP 2003-09. [링크](https://economics.brown.edu/sites/g/files/dprerj726/files/papers/2003-9_paper.pdf)
- 확인 수준: **원문 확인**(널리 인용되는 2005년 논문 'A Test for Superior Predictive Ability'의 원문은 읽지 못했고, 같은 생각을 담은 이 작업논문을 읽었다)
- 방법: White의 검정을 표준화하고 쓸모없는 후보의 영향을 줄인다.
- 자료: S&P 500 예측 모델 3,654개를 다시 분석한다.
- 확인한 결과: 나쁜 모델 하나를 더하자 White 검정의 p값이 27.3%에서 59.4%로 커졌지만 새 검정은 그대로였다.
- 한계: 많은 관측을 전제로 한 점근 이론이다.
- FARMPRICE 적용: 후보를 여러 개 견줄 때 표준화한 검정을 쓴다. 우리가 쓰는 Holm과 함께 적는다.

### 79. Comparing Predictive Accuracy, Twenty Years Later: A Personal Perspective on the Use and Abuse of Diebold-Mariano Tests

- 저자·연도·출처: Diebold, 2015, Journal of Business & Economic Statistics 33(1). [링크](https://ideas.repec.org/a/taf/jnlbes/v33y2015i1p1-1.html)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 예측 비교 검정의 쓰임과 잘못된 쓰임을 정리한다.
- 자료: 논평이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 이 검정은 모형이 아니라 예측을 견주는 것이라고 한다.
- FARMPRICE 적용: 겹치는 여러 달 앞 예측은 오차가 이어지므로 해 단위로 묶은 검정을 함께 쓴다.

### 80. Forecast combinations: an over 50-year review

- 저자·연도·출처: Wang, Hyndman, Li, Kang, 2022, arXiv 2205.04216. [링크](https://arxiv.org/abs/2205.04216)
- 확인 수준: **초록·검색 결과만 확인**
- 방법: 단순 평균부터 시간에 따라 바뀌는 비중까지 결합 방법을 정리한다.
- 자료: 검토 논문이다.
- 확인한 결과: 읽은 범위에 수치 결과가 없다.
- 한계: 초록만 읽었다.
- FARMPRICE 적용: 행위자 모형의 가치를 '결합에 새 정보를 더하는가'로 묻는 틀이다.

### 81. On the Forecast Combination Puzzle

- 저자·연도·출처: Qian, Rolling, Cheng, Yang, 2015, arXiv 1505.00475. [링크](https://arxiv.org/pdf/1505.00475)
- 확인 수준: **원문 확인**
- 방법: 단순 평균이 정교한 결합을 이기는 까닭을 비중 추정 비용으로 설명한다.
- 자료: 모의 자료와 미국 전문가 전망이다.
- 확인한 결과: 구조 변화가 있을 때 단순 평균을 1로 두면 회귀로 배운 비중은 1.64로 나빴고 성적 기반 비중(AFTER)은 0.952였다.
- 한계: 상황에 따라 순위가 바뀐다.
- FARMPRICE 적용: 비중을 회귀로 배우지 않는다. 기대 전환 규칙은 성적 기반 비중의 한 종류라 시험할 근거가 있다.

### 82. 예측 조합을 활용한 양념채소 가격 예측 및 예측성과 분석

- 저자·연도·출처: 한은수, 김선웅, 윤병삼, 2025, 농촌경제 48(3). [링크](https://repository.krei.re.kr/bitstream/2018.oak/32283/1/RE48-3-01.pdf)
- 확인 수준: **이전 차수 확인**(4차 1번)
- 방법: 개별 시계열 모델과 여섯 결합을 견준다.
- 자료: 가락시장 양파 등 월별 2003~2024년이다.
- 확인한 결과: 4차 기록에 따르면 양파 1개월 앞 MAPE는 지난 값 그대로 10.21%, 단순 평균 결합 10.12%다.
- 한계: 최대 6개월 앞이다.
- FARMPRICE 적용: 한국 양파에서 단순 기준이 얼마나 센지 보여 주는 가장 가까운 비교다.

### 83. Composite and Outlook Forecast Accuracy

- 저자·연도·출처: Colino, Irwin, Garcia, Etienne, 2012, Journal of Agricultural and Resource Economics 37. [링크](https://ageconsearch.umn.edu/record/134270)
- 확인 수준: **이전 차수 확인**(4차 24번)
- 방법: 전문가 전망, 시계열, 선물을 섞는다.
- 자료: 미국 돼지 분기 자료다.
- 확인한 결과: 4차 기록에 따르면 결합이 전망보다 RMSE를 14~16% 줄였다.
- 한계: 한국에는 돼지 선물이 없다.
- FARMPRICE 적용: 돼지에서 검증된 이득은 구조모형이 아니라 결합에서 나왔다.

### 84. 동시균형모형을 이용한 국내산 돼지고기 수급예측 모형 개발

- 저자·연도·출처: 오병무, 김선웅, 서홍석, 2025, 농촌경제 48(3). [링크](https://repository.krei.re.kr/bitstream/2018.oak/32282/1/RE48-3-02.pdf)
- 확인 수준: **이전 차수 확인**(4차 16번)
- 방법: 번식에서 수요까지 잇는 연립방정식이다.
- 자료: 한국 월별 2016~2025년이다.
- 확인한 결과: 4차 기록에 따르면 도매가 오차는 실제 외생값을 쓴 가장 좋은 방식에서 3.01%, 실전에 가까운 방식에서 12.82%다.
- 한계: 시험이 석 달뿐이다.
- FARMPRICE 적용: 한국 돼지 구조모형의 실전 성적이 지금 우리 오차(3개월 뒤 약 6%)보다 나쁘다. 표본과 가격 기준이 달라 참고로만 본다.

### 85. Spectral temporal graph neural network for multivariate agricultural price forecasting

- 저자·연도·출처: Özden, Bulut, 2024, Ciência Rural 54(1). [링크](https://scielo.br/j/cr/a/fTQZddyndYCFXh3sSQpchjG/?lang=en)
- 확인 수준: **원문 확인**
- 방법: 품목 사이의 관계를 스스로 배우는 그래프 신경망이다.
- 자료: 튀르키예 채소 네 품목 일별 1,791일이다.
- 확인한 결과: 5일 앞 평균 절대 오차가 1.37로 LSTM의 3.38보다 작았다.
- 한계: **지난 값 그대로와 견주지 않았고** 시험 구간이 하나(179일)다.
- FARMPRICE 적용: 기준이 약해 근거로 쓰지 않는다. GPU 없이 월별 180개로 배우기에도 맞지 않는다.

### 86. Benchmarking Deep and Foundation Models for Agricultural Crop Price Forecasting and Market Interventions

- 저자·연도·출처: Kodur 외, 2026, arXiv 2612.05503. [링크](https://arxiv.org/pdf/2612.05503)
- 확인 수준: **이전 차수 확인**(4차 31번. 이번에도 일부를 다시 읽음)
- 방법: 사전학습 시계열 모델과 직접 배운 모델을 견준다.
- 자료: 인도 10개 작물 일별 2014~2025년이다.
- 확인한 결과: 4차 기록에 따르면 가장 나은 사전학습 모델의 양파 평균 MASE는 0.808이다.
- 한계: 급등의 크기와 시점을 놓친다.
- FARMPRICE 적용: 가격만 쓰는 강한 비교 기준 후보다. 행위자 모형이 이겨야 할 상대다.

### 87. A hybrid commodity price-forecasting model applied to the sugar-alcohol sector

- 저자·연도·출처: Ribeiro, Oliveira, 2011, Australian Journal of Agricultural and Resource Economics 55, 180-198. [링크](https://ageconsearch.umn.edu/record/176895/files/j.1467-8489.2011.00534.x.pdf)
- 확인 수준: **원문 확인**
- 방법: 편의 수익이 든 상태공간 모형을 칼만 필터로 추정하고 작은 신경망으로 고친다.
- 자료: 브라질 82개월과 인도 64개월의 설탕 가격이다.
- 확인한 결과: 한 달 앞 MAPE는 브라질에서 기준 8.88%, 칼만 필터 5.30%였다. 인도에서는 3.53%와 3.51%로 같았다.
- 한계: 표가 스스로 어긋나는 곳이 있고 유의성 검정이 없다. 선물 가격을 쓴다.
- FARMPRICE 적용: 자료 80개로도 작은 상태공간 모형은 돌아간다. 다만 이득은 한 나라에서만 나왔고 우리에게는 선물이 없다.

## 종합

### 1. 행위자 모형은 단순 통계 기준을 표본 밖에서 이기는가

농산물 가격에서 이겼다는 증거는 이번 조사에서 **찾지 못했다.** 거시경제에서는 증거가 엇갈린다.

- **유리한 증거.** Poledna 외(23번)는 VAR·DSGE와 겨룰 수 있다고 하고, Wiese 외(24번)는 38개국에서 AR(1)보다 GDP 오차가 38~63% 작다고 보고한다. 발표 슬라이드에서 이득은 1분기가 아니라 1년 넘는 거리에서 커진다.
- **불리한 증거.** 24번의 같은 표에서 Poledna 모형은 AR(1)보다 GDP와 소비가 나빴다. Delli Gatti와 Grazzini(25번)에서는 VAR(1)이 유의하게 나았다(표본 안 비교). 23번 슬라이드의 오스트리아 GDP 이득은 유의하지 않다.
- **비교가 빠진 증거.** 시드니 주택(26번), 전력(30번), 감자(31번), 밀(32번), 중국 돼지(34번)는 단순 기준과 견주지 않았거나 사후 재현이다. 34번은 한 기간에 상관이 -0.24였다.
- 비교 상대는 모두 AR(1)이나 VAR(1)이다. 우리 상대인 강한 결합 예측을 이겼다는 연구는 보지 못했다.

### 2. 세계 모델과 언어 모델 행위자

세계 모델(10~12번)은 환경과 많이 상호작용하며 보상을 높이는 기술이다. 월별 자료 180개쯤과 GPU 없는 장비에는 맞지 않는다. 언어 모델 행위자는 돈이 걸린 선택에서 개선이 없었고(2번), 사람 시장의 거품을 재현하지 못했으며(8번), 과거 시험에서 답을 미리 알 위험이 크다(9번). 둘 다 예측 후보에서 빼고, 쓴다면 가설 목록을 만드는 데까지만 쓴다.

### 3. 행동 이론 가운데 쓸 만한 것

- **기준 가격과 처분 효과**는 실험(57, 58번)과 실제 농가 장부(59번)에서 모두 나타났다. 다만 시장 가격을 움직인다는 증거는 아니다.
- **기대 규칙의 전환**(38, 39번)은 성적에 따라 비중을 바꾸는 결합으로 싸게 시험할 수 있다.
- **저장 이론**은 재고가 바닥날 때의 급등을 설명하지만, 가격이 이어지는 성질은 단순 모형도 이미 담는다(46번). 한국 양파 재고는 전년 대비 부호조차 불확실하다(53번).
- **면적 반응**은 국제 곡물에서 작고(60번) 한국 양파·마늘에서도 약하다(61번).
- **비대칭 전이, 환율 전가, 고기 대체**는 연구마다 결론이 다르거나 크기가 작다. 도매가 예측의 새 재료로는 기대가 낮다.
- **돼지 주기**는 비선형이고 5년 안팎이라 우리 자료에 세 번쯤만 들어 있다(42~44번).

### 4. 시험할 만한 것(최대 여섯 가지)

모두 CPU 4개와 메모리 15GB로 할 수 있다. 각 시험은 그때 알 수 있던 자료만 쓰고, 운영 예측 및 10차 결합과 견주며, 채점 전에 설정을 고정한다. 가능성은 이 문서의 주관적 판단이다.

1. **양파 저장업체의 기준 가격 압력(가능성 낮음~중간).** 입고기(6~7월) 평균 가격, 입고 뒤 최고가, 지난해 같은 때 가격으로 기준 가격을 만들고 내릴 때는 절반만 따라가게 한다(58번). 현재가가 기준보다 낮은 정도와 저장이 끝날 때까지 남은 달을 곱한 요인 하나만 11~4월 예측의 오차에 붙인다. 앞 차수에서 떨어진 저장 비용식과 달리 비용이 아니라 손실 회피를 잰다. 관문은 요인이 1~3개월 뒤 반입량이나 가격 오차의 부호를 단순 기준보다 잘 맞히는 것이다. 저장철이 15번쯤뿐이라 해를 통째로 빼는 검증을 한다.
2. **기대 전환 결합(가능성 낮음~중간, 양파와 돼지 1~6개월).** 단순, 적응, 추세, 계절 회귀의 네 규칙과 운영 예측을 두고, 최근 성적에 따라 비중을 바꾼다. 전환 세기는 하나로 고정한다. 반드시 같은 비중 평균과 견준다. 이기지 못하면 전환이 새 정보를 주지 않은 것이다.
3. **양파 면적 반응(가능성 낮음, 7~12개월과 연간).** 심기 직전 8~10월의 양파·마늘 상대 가격으로 다음 해 면적 변화를 예측한다. 1980년부터의 연 자료를 쓴다. 관문은 면적 오차가 '작년과 같음'보다 10% 이상 작은 것이고, 넘을 때만 기존 생산량 탄력성을 거쳐 가격에 넣는다.
4. **돼지 공급 단계 모형(가능성 낮음, 3~10개월).** 어미돼지 수에서 도축까지의 생물학적 시차를 작은 상태공간 모형으로 둔다. 관문은 도축 마릿수 오차가 계절과 도축일수만 쓴 모형보다 10% 이상 작은 것이다. 분기 마릿수를 가격에 바로 넣은 시험은 이미 떨어졌으므로 되풀이하지 않는다.
5. **매개변수 다섯 개 이하의 작은 양파 행위자 모형(점예측 가능성 낮음, 확률 예측은 불확실).** 농가, 저장업체, 수입업체, 소비자의 네 유형을 배열로 계산하고, 재고는 10% 안팎의 오차가 있는 관측으로 둔다. 합성 자료에서 참값을 되찾는지 먼저 보고 근사 베이즈로 보정한다. 점예측보다 3~4월 급등 확률과 80% 범위를 기존 방식과 견준다.
6. **가짜 모형 대조(반드시 할 것).** 위 모든 후보에 대해 행동 규칙을 무작위로 섞은 모형과, 같은 입력을 쓴 릿지를 함께 돌린다. 진짜 행동 규칙이 둘 다 이겨야 '행동 구조가 도움이 됐다'고 적는다. 돌린 설정 수를 모두 세어 Holm과 표준화한 우월 예측력 검정을 붙인다.

### 5. 전망

문헌만 놓고 보면 행위자 모형이 다음 달 점예측을 줄일 가능성은 낮다. 이득이 있다면 6개월 넘는 거리, 급등 확률, '만약' 설명 쪽이다. 돼지에서 확인된 이득은 구조모형이 아니라 결합에서 나왔다(4차 24번). 실제 저장업체의 입출고 기록이나 월별 재고가 없으면 저장 행동을 식별할 수 없고, 이것이 방법보다 큰 한계다.

### 6. 이 조사의 한계

- Ezekiel(1938), Nerlove(1956), Deaton과 Muellbauer(1980), Hansen(2005)은 원문을 읽지 못해 따로 세지 않았다. 앞의 둘과 Hansen은 다른 문헌을 통해 다루었고, Deaton과 Muellbauer는 검색 결과로 [서지](https://deaton.scholar.princeton.edu/publications/almost-ideal-demand-system)만 확인했다.
- 한국 농산물 가격을 표본 밖에서 예측한 행위자 모형은 한 번의 검색에서 찾지 못했다. 없다는 뜻은 아니다.
- 한국 저장업체의 손실 회피를 직접 잰 연구도 찾지 못했다. 근거는 독일, 캐나다, 미국 농가다.
- 중국어 문헌과 유료 학술지 본문은 거의 보지 못했다.
