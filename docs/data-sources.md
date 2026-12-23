# 수집할 데이터 전체 목록 (2026-12-21)

양파·마늘 도매가 과거 이력(농림 정산정보)은 회사 Mac에서 12/27까지 나눠 받는 중입니다. 이 문서는 **그 밖에 모아야 할 데이터 전부**를 정리합니다.

- **클라우드**: Claude 클라우드 세션에서 바로 호출할 수 있는지. 지금 허용된 호스트는 `apis.data.go.kr`뿐입니다.
- **우선순위**: P1 = 첫 예측 모델에 꼭 필요, P2 = 2단계(축산·이벤트) 전에 필요, P3 = 있으면 좋음.
- 공공데이터포털 API는 **이미 가진 키 하나로** 데이터셋마다 '활용신청'만 하면 됩니다. 대부분 자동승인입니다.

## 1. 지금 해야 할 일 (체크리스트)

> 2026-12-21: A·B·C 모두 완료. **추가로 [15058822 축산물품질평가원_축산물등급판정정보](https://www.data.go.kr/data/15058822/openapi.do) 활용신청이 필요합니다** (소·돼지 전국 경락가는 15057912가 아니라 여기에 있음). 소매가·수입실적·KOSIS 수집을 클라우드에서 마쳤고 결과는 프로젝트 파일 `data/raw/`에 있습니다.

### A. 공공데이터포털 활용신청 (각 1분, 같은 키 사용)
각 링크에서 **[활용신청]** → 활용목적 "개인 연구/개발" → 신청. 자동승인이면 바로, 아니면 1~2일 걸립니다.

- [ ] [15156065 한국농수산식품유통공사_기간별 소매가격 정보 조회](https://www.data.go.kr/data/15156065/openapi.do) — **KAMIS 소매가 대체** (P1)
- [ ] [15100475 관세청_품목별 국가별 수출입실적](https://www.data.go.kr/data/15100475/openapi.do) — 수입 양파·마늘·쇠고기·돼지고기 (P1)
- [ ] [15000577 축산물품질평가원_축산물유통정보](https://www.data.go.kr/data/15000577/openapi.do) — 소비자가격·재고동향 (P1)
- [ ] [15057912 축산물품질평가원_축산물경락가격정보](https://www.data.go.kr/data/15057912/openapi.do) — 소·돼지 경락가 (P1)
- [ ] [15155089 행정안전부_동물_가축사육업 조회서비스](https://www.data.go.kr/data/15155089/openapi.do) — 농장 폐업률 계산 (P2)
- [ ] [15156060 한국농수산식품유통공사_연월별 도,소매가격정보 조회](https://www.data.go.kr/data/15156060/openapi.do) — 월별 통계 검증용 (P2)
- [ ] [15078057 농촌진흥청_농업기상 기본 관측데이터 조회](https://www.data.go.kr/data/15078057/openapi.do) — 주산지 농업기상 (P3)

### B. KOSIS(국가통계포털) Open API 키 받기 (P1, 5분)
- [ ] [kosis.kr](https://kosis.kr) 회원가입 → [KOSIS 공유서비스(OpenAPI)](https://kosis.kr/openapi/) → 활용신청 → 인증키 발급 (즉시)
- [ ] `.env`의 `KOSIS_API_KEY`에 넣기. 재배면적·생산량과 한우·돼지 사육두수 둘 다 이 키로 받습니다.

### C. 클라우드 접속 허용 (P1)
- [ ] 클라우드 환경 네트워크에 `kosis.kr`, `data.ekape.or.kr`(축산물품질평가원) 추가. 추가하지 않으면 이 둘은 Mac에서 돌려야 합니다.
- [ ] 클라우드 세션은 새로 시작할 때 `.env`가 사라집니다. 매번 키를 붙여 넣기 싫으면 프로젝트 설정의 클라우드 환경 변수에 `DATA_GO_KR_SERVICE_KEY`, `KOSIS_API_KEY`를 넣어 두세요(본인만 보는 환경일 때).

## 2. 농작물 (양파·마늘)

| # | 데이터 | 출처 | 형태 | 신청 | 클라우드 | 우선 | 상태 |
|---|---|---|---|---|---|---|---|
| C1 | 도매가 과거 이력 (2020~, 일별) | 농림축산식품 공공데이터포털 전국 공영도매시장 정산정보 | API | 완료 | 불가 (IP 제한, Mac) | P1 | **수집 중 (~12/27)**, `mafra_settlement` |
| C2 | 도매가 최근 (1~2개월, 경매 건별) | [15141808 aT 실시간 경매정보](https://www.data.go.kr/data/15141808/openapi.do) | API | 완료 | 가능 | P1 | 구현·실수집 확인, `at_auction` |
| C3 | **소매가** (KAMIS 조사가격, 일별) | [15156065 aT 기간별 소매가격](https://www.data.go.kr/data/15156065/openapi.do) | API | 활용신청 | 가능 | P1 | **구현·실수집**, `retail_price`. 2010-01부터 나옴 (서울 등 전국 조사 시장별, kg 환산가 포함) |
| C4 | 소매·도매 월별 통계 | [15156060 aT 연월별 도,소매가격](https://www.data.go.kr/data/15156060/openapi.do) | API | 완료 | 가능 | P2 | **구현·실수집**, `monthly_price` (`/B552845/perYearMonth/price`). 2010~, 소매·중도매 월평균·최고·최저·변동계수 |
| C4b | 지역별 중도매 일별 가격 | [15156062 aT 지역별 품목별 도·소매가격](https://www.data.go.kr/data/15156062/openapi.do) | API | 완료 | 가능 | P2 | **구현·실수집(Mac)**, `region_price` (`/B552845/perRegion/price`). 2010-01~, 중도매는 서울·부산·대구·광주·대전 5개 도시만, 지역코드 필수 |
| C5 | 기상 (주산지 일별) | [15059093 기상청 ASOS 일자료](https://www.data.go.kr/data/15059093/openapi.do) | API | 완료 | 가능 | P1 | 구현·실수집 확인, `asos` |
| C6 | 농업기상 (농진청 관측소) | [15078057 농업기상 기본 관측데이터](https://www.data.go.kr/data/15078057/openapi.do) | API | 완료 | 가능 | P3 | **구현·실수집**, `agri_weather` (`getWeatherMonDayList3`, 월마다 주산지 시군 이름으로 검색). 토양수분·결로시간 포함 |
| C7 | **재배면적·10a당 생산량·생산량** (연) | KOSIS 통계청 「농작물생산조사」 채소(양파·마늘) | API (또는 KOSIS 화면에서 CSV 내려받기) | KOSIS 키 | 가능 | P1 | **구현·실수집**, `kosis_area`. DT_1ET0291 채소생산량(조미채소), 1980~, 시도별 |
| C8 | **수입 양파·마늘** 물량·금액 (월, 국가별) | [15100475 관세청 품목별 수출입실적](https://www.data.go.kr/data/15100475/openapi.do) HS 0703.10 / 0703.20 | API | 활용신청 | 가능 | P1 | **구현·실수집**, `customs_trade`. 신선·냉동·건조·초산조제 모두 (마늘 2024년 냉동 4만 톤 vs 신선 460톤) |
| C9 | 재배의향면적·저장량·관측 전망 (월) | [KREI 농업관측센터](https://aglook.krei.re.kr) 양파·마늘 관측월보 | PDF/HWP, 수작업 표 | 불필요 | 불가 (수작업) | P2 | 월보 숫자를 표로 옮김. 모델 비교 기준선으로도 씀 |
| C10 | 정부 수매·비축·방출 | 농식품부·aT 보도자료 ([정책브리핑](https://www.korea.kr)) | 수작업 이벤트 표 | 불필요 | 불가 | P2 | 날짜·품목·물량·종류(수매/방출/할당관세) |

## 3. 축산 (한우·돼지)

| # | 데이터 | 출처 | 형태 | 신청 | 클라우드 | 우선 | 상태 |
|---|---|---|---|---|---|---|---|
| L1 | **한·육우, 돼지 사육두수·농가수** (분기) | KOSIS 통계청 「가축동향조사」 | API | KOSIS 키 | 가능 | P1 | **구현·실수집**, `kosis_area -i beef/pork`. DT_1EO099(1983~2017) + DT_1EO200 한육우(2014~) / DT_1EO311 돼지(2017~) |
| L2 | 시군별 사육규모 (연, 2018~) | 공공데이터포털 파일 가축위생방역지원본부 [15147317](https://www.data.go.kr/data/15147317/fileData.do) 외 축종별 | CSV 파일 | 로그인 다운로드 | 불가 (`www.data.go.kr`) | P3 | 지역 분석용 |
| L3 | **농장 폐업률·지속운영률** | [15155089 행안부 가축사육업 조회서비스](https://www.data.go.kr/data/15155089/openapi.do) (인허가일·영업상태·폐업) | API | 완료 | 가능 | P2 | **구현·실수집**, `livestock_farms` (`/1741000/livestock_farming_v2/info_v2`, 한우·육우·돼지). 인허가일·폐업일로 연도별 폐업률 계산 |
| L4 | **소·돼지 경락가** (일, 등급별) | [15057912 축평원 축산물경락가격정보](https://www.data.go.kr/data/15057912/openapi.do) | API | **[15058822 축산물등급판정정보](https://www.data.go.kr/data/15058822/openapi.do) 활용신청 필요** | 가능 | P1 | **구현**, `ekape_auction` (소 `auct/cattle`, 돼지 `auct/pigGrade`, 하루씩). 전국 경락가는 15057912가 아니라 15058822에 있음 |
| L5 | **축산물 소비자가격·재고동향** (일·월) | [15000577 축평원 축산물유통정보](https://www.data.go.kr/data/15000577/openapi.do) | API | 완료 | 가능 | P1 | **구현·실수집**, `ekape_consumer`(부위·등급별 월 소비자가격, 평년가), `ekape_stock`(부위별 월 재고) |
| L6 | 한우·돼지·**수입 소고기** 소매가 | C3와 같은 API, 축산물 부류(500) | API | C3와 같음 | 가능 | P1 | **구현·실수집**, `retail_price -i beef/pork`. 소 4301, 수입 소고기 4401, 돼지 4304, 수입 돼지고기 4402 (부위별) |
| L7 | **수입 쇠고기·돼지고기** 물량·금액 (월, 국가별) | [15100475 관세청](https://www.data.go.kr/data/15100475/openapi.do) HS 0201·0202 / 0203 | API | 활용신청 | 가능 | P1 | **구현·실수집**, `customs_trade -i beef/pork`. 금액÷중량 = 수입단가 |
| L8 | 국내 가축질병 (구제역·ASF·럼피스킨·AI) | [KAHIS](https://home.kahis.go.kr) 발생현황, 농식품부 보도자료 | 수작업 이벤트 표 | 불필요 | 불가 | P2 | 공공데이터포털 15167336은 합성데이터라 쓰지 않음 |
| L9 | **세계 가축질병** (ASF, BSE, FMD) | [WOAH WAHIS](https://wahis.woah.org) 이벤트 내보내기(Excel) | 파일, 수작업 | 불필요 | 불가 (`wahis.woah.org`) | P2 | 주요 수입국(미국·호주·스페인·독일 등)만 걸러 이벤트 표로 |
| L10 | 정책·지원금·할당관세·비축 | 농식품부 보도자료, 기재부 할당관세 규정 | 수작업 이벤트 표 | 불필요 | 불가 | P2 | 한우 수급안정 대책, 돼지고기 할당관세(0%) 물량 등 |
| L11 | 축산 가격동향 보고서 | [15102029 국립축산과학원 축산 가격 동향](https://www.data.go.kr/data/15102029/openapi.do) | API (보고서 목록·파일) | **활용신청 필요** | 가능 | P3 | **구현**, `nias_report` (`getList_api1`). 신청 전이라 '등록되지 않은 서비스키' |
| L12 | **돼지고기 재고(국내산·수입산 부위별), 월별 도축 마릿수** | [한국육류유통수출협회](https://www.kmta.or.kr/kr/info/pork_stock.php) | 웹 화면 | 불필요 | 가능 | P2 | **구현·실수집**, `scripts/fetch_kmta.py`. L5의 재고보다 범위가 넓음. 이용 조건 미확인 |
| L13 | 돼지 부위별 식육포장가격 (주·월) | [축산유통정보 다봄](https://www.ekapepia.com/v3/price/livestock/pig/wholesale/partPrice.do) | 웹 화면 | 불필요 | 가능 | P2 | 월별 값 한 번 받음(2018-10~). 영리 목적 이용은 사전 승낙 필요 |
| L14 | 돼지 도매가 전망 (월보) | [농업관측센터 축산관측](https://aglook.krei.re.kr/main/uObserveMonth/OVR0000000017) | PDF, 수작업 표 | 불필요 | 가능 | P2 | 2018-07~2026-12 옮김. 1년에 네 번(3·6·9·12월) 나옴 |
| L15 | 미국·유럽 돼지 가격 (월·주) | [IMF(FRED)](https://fred.stlouisfed.org/series/PPORKUSDM), [유럽연합 집행위원회](https://agridata.ec.europa.eu/extensions/API_Documentation/Pigmeat.html) | CSV, API | 불필요 | 가능 | P2 | `scripts/fetch_world_pork.py`. 시험 결과 예측에 쓰지 않음 |

## 4. 이벤트 표 (수작업) 형식

질병·정책·비축은 API가 없어 한 표에 모읍니다. `data/events/events.csv` (프로젝트 파일에 12건 초안. `verified`가 N이나 부분인 행은 날짜·출처 확인 필요)

```
date,end_date,domain,item,country,type,magnitude,unit,source_url,verified,note
2019-09-17,,livestock,pork,KR,disease_ASF,,,https://...,Y,국내 첫 ASF
2024-07-30,,crop,onion,KR,stock_purchase,3000,ton,https://...,Y,정부수매 1차
```

`type` 예: `disease_ASF`, `disease_FMD`, `disease_BSE`, `disease_LSD`, `stock_purchase`, `stock_release`, `tariff_quota`, `subsidy`, `import_ban`.

## 5. 12/27까지 순서 제안

1. **오늘**: 1-A 활용신청 7개, 1-B KOSIS 키, 1-C 네트워크 허용.
2. 승인되는 대로 클라우드에서 `retail_price`(양파·마늘 2020~), `customs_trade`(4개 품목 2015~) 실수집.
3. KOSIS 통계표 ID를 찾아 재배면적·생산량(C7)과 사육두수(L1) 수집.
4. 축평원(L4·L5) 수집기 작성.
5. 틈틈이 이벤트 표(L8~L10, C9~C10) 채우기. 2019 ASF, 2023 럼피스킨처럼 큰 것부터.
6. 12/27 정산정보가 끝나면 월평균 가격 + 재배면적 + 기상 + 수입량으로 양파·마늘 첫 모델.
