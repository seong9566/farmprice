# 0번: API 확인 결과 (2026-12-28 15:40 무렵, 사용자 Mac에서 호출)

## 요약

- 요청한 다섯 API는 **모두 지금 키로 되지 않는다. 활용신청이 안 돼 있다.** 응답 자료가 없으므로 응답 예시 3행과 과거 조회 범위는 확인하지 못했다.
- 키 자체는 정상이다. 같은 키로 같은 기관의 실시간 경매(15141808, `katRealTime2/trades2`)는 HTTP 200이다.
- 다섯 개 모두 오류 원문이 같다(HTTP 403).

```json
{"OpenAPI_ServiceResponse": {"cmmMsgHeader": {"errMsg": "SERVICE_KEY_IS_NOT_REGISTERED_ERROR", "returnAuthMsg": "등록되지 않은 서비스키", "returnReasonCode": "30"}}}
```

## API별

경로와 항목은 포털 상세페이지에 든 swagger에서 옮겼다. **실제 응답으로 확인한 것이 아니다.**

| | API | 정확한 경로 (`https://apis.data.go.kr/B552845/` 뒤) | 필수 조건 | 날짜별 결과 |
|---|---|---|---|---|
| a | 출하예측 [15141815](https://www.data.go.kr/data/15141815/openapi.do) | `katForecast/electronicInvoiceShipments` | 없음 | 403 |
| b | 정산정보 [15141809](https://www.data.go.kr/data/15141809/openapi.do) | `katSale/trades` | `cond[trd_clcln_ymd::EQ]`(YYYY-MM-DD), `cond[whsl_mrkt_cd::EQ]` | 2018-06-12, 2020-06-11, 2022-06-14, 2024-06-11, 2025-06-10, 2026-11-10, 2026-12-27 모두 403 |
| c | 출하량 추이 [15156075](https://www.data.go.kr/data/15156075/openapi.do) | `shipmentSequel/info` | `cond[spmt_ymd::EQ]`(YYYYMMDD) | 같은 날짜 모두 403 |
| d | 산지공판장 [15156054](https://www.data.go.kr/data/15156054/openapi.do) | `originTrialHall/dealings` (`/info`가 아님) | `cond[clcln_ymd::EQ]`(YYYYMMDD), `cond[trhl_cd::EQ]` | 같은 날짜 모두 403 |
| e | 표준코드 [15141818](https://www.data.go.kr/data/15141818/openapi.do) | `katCode/goods`, `/wholesaleMarkets`, `/units`, `/sizes`, `/corps`, `/placeOrigins`, `/packagings`, `/grades` | 없음 | 403 |

### 응답 항목 이름 (명세 기준)

- a: `predc_ymd` 예측일자, `whsl_mrkt_cd/nm`, `gds_lclsf_cd/nm`, `gds_mclsf_cd/nm`, `unit_cd/nm`, `predc_prd` 예측기간, `predc_qty` 예측물량, `uplmt_predc_qty` 상한, `llmt_predc_qty` 하한, `prvmm_qty` 전월물량, `prvmm_prd` 전월기간
  - **예측일자로 거르는 요청 조건이 명세에 없다**(시장, 대분류, 중분류뿐). 지난 예측을 되돌려 받을 수 있는지는 신청 뒤에 확인해야 한다. 안 되면 매일 받아 쌓는 길뿐이라 과거 시험에는 못 쓴다.
- b: `trd_clcln_ymd`, `whsl_mrkt_cd/nm`, `corp_cd/nm`, `gds_lclsf/mclsf/sclsf_cd/nm`, `trd_se`, `unit_qty`, `unit_cd/nm`, `pkg_cd/nm`, `sz_cd/nm`, `grd_cd/nm`, `plor_cd/nm`, `unit_tot_qty` 단위총물량, `totprc` 총가격, `avgprc`, `lwprc`, `hgprc`
- c: `spmt_ymd`, `whsl_mrkt_cd/nm`, `corp_cd/nm`, `gds_lclsf/mclsf/sclsf_cd/nm`, `unit_cd/nm`, `unit_qty`, `avg_spmt_qty/amt`, `ww1~ww4_bfr_avg_spmt_qty/amt`
  - 하루 합계가 아니라 **평균** 출하량이다. 물량 자료로는 b가 맞다.
- d: `clcln_ymd`, `trhl_cd/nm`, `spm_no`, `auctn_seq`, `trd_se`, `gds_*`, `corp_gds_*`, `unit_cd/nm`, `pkg_*`, `sz_*`, `grd_*`, `qty`, `scsbd_prc`, `plor_cd/nm`, `spmt_se`, `unit_tot_qty`, `tot_prc`, `unit_qty`, `orgnl_reg_dt`, `scsbd_dt`

## 대신 쓸 수 있는 자료: 농식품부 정산정보 (이미 승인된 키)

`Grid_20240625000000000653_1`. b와 항목 구성이 거의 같은 전국 공영도매시장 정산정보다. 가락시장(110001)에서 확인했다.

| 날짜 | 2018-06-12 | 2020-06-11 | 2022-06-14 | 2024-06-11 | 2025-06-10 | 2026-11-10 | 2026-12-26 |
|---|---|---|---|---|---|---|---|
| 행 수 | 0 | 6,186 | 6,643 | 6,226 | 6,025 | 5,747 | 3,974 |

- 항목: `SALEDATE`, `WHSALCD/NAME`, `CMPCD/NAME`, `LARGE/MID/SMALL`(+`NAME`), `DANQ`, `DANCD`, `STD`, `SIZECD/NAME`, `LVCD/NAME` 등급, `SANCD/SANNAME` 산지, `TOTQTY`, `TOTAMT`, `MINAMT`, `MAXAMT`, `AVGAMT`
- `TOTQTY`는 kg이다. 2026-11-10의 단위 코드는 전부 12(kg)이고, 금액 ÷ (포장당 평균가 ÷ 포장 kg)와 5,723행 중 4,902행이 5% 안에서 맞는다. 나머지는 `AVGAMT`가 물량 가중 평균이 아니어서 어긋난 것으로 보인다.
- 가락시장 하루 전 품목이 6~7회면 받아진다. 다른 시장도 2026-11-10에 자료가 있다(강서 1,258행, 부산엄궁 1,599, 대구북부 2,302, 광주각화 1,624, 대전오정 1,602).
- **여기에 올리지 않는다.** 이용허락범위 칸이 비어 있고, [포털 이용약관](https://data.mafra.go.kr/intro/indexTerms.do)이 얻은 정보를 사전승낙 없이 타인에게 제공하지 못하게 한다. 이 저장소는 공개다. 사용자 Mac의 `~/farmprice_r9_fetch/`에만 둔다.
- 다섯 개 data.go.kr API는 상세페이지의 이용허락범위가 "제한 없음"이다. b가 열리면 같은 내용을 올릴 수 있다.
