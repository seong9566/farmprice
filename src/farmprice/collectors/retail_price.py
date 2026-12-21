"""aT 기간별 소매가격 정보 (공공데이터포털 15156065, KAMIS 소매 조사가격).

KAMIS 사이트 가입 없이 공공데이터포털 키(DATA_GO_KR_SERVICE_KEY)로 KAMIS 소매가를 받는다.
https://www.data.go.kr/data/15156065/openapi.do

- 엔드포인트: https://apis.data.go.kr/B552845/periodRetail/price
  (2026-12-21 키 없이 호출해 '등록되지 않은 서비스키'가 오는 것으로 경로 확인. 다른 경로는 '서비스 없음')
- 필수: cond[exmn_ymd::GTE], cond[exmn_ymd::LTE] (조사일자 YYYYMMDD), returnType
- 선택: cond[ctgry_cd::EQ] 부류(200 채소류), cond[item_cd::EQ] 품목(KAMIS 품목코드와 같음),
  품종·등급·시군구·시장 필터. 품종·등급은 일부러 걸지 않고 모두 받아 정제 단계에서 고른다.
- 응답 필드(명세 한글명): 조사일자, 구분, 부류, 품목, 품종, 등급, 시군구, 단위, 단위크기,
  시장, 조사일가격, 조사일kg환산가격. 영문 필드명은 첫 실수집 때 확인한다.
- 영문 필드(2026-12 실제 응답): exmn_ymd 조사일자, se_nm 구분(소매), ctgry/item/vrty/grd_cd·nm,
  sgg_cd/nm 지역, mrkt_cd/nm 조사 시장, unit·unit_sz 단위, exmn_dd_prc 가격, exmn_dd_cnvs_prc kg 환산가.
- 2010-01-04 자료까지 나오는 것을 확인했다. 연 단위로 나눠 요청한다.
- 축산물은 부류 500: 소 4301, 수입 소고기 4401, 돼지 4304, 수입 돼지고기 4402 (부위가 품종코드).
"""

from __future__ import annotations

from datetime import date
from typing import Any

from farmprice.collectors.base import Collector, NotReadyError, data_go_kr_items, year_chunks
from farmprice.httpclient import Request
from farmprice.items import Item

URL = "https://apis.data.go.kr/B552845/periodRetail/price"


class RetailPriceCollector(Collector):
    source = "retail_price"
    title = "aT 기간별 소매가격 (KAMIS 소매가, 공공데이터포털 키로 수집)"
    dataset_url = "https://www.data.go.kr/data/15156065/openapi.do"
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    page_param = "pageNo"
    rows_param = "numOfRows"
    item_kinds = ("crop", "livestock")

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        codes = item.retail_codes or (
            ((item.kamis.category, item.kamis.item),) if item.kamis else ()
        )
        if not codes:
            raise NotReadyError(f"{item.name}의 소매가격 품목코드가 없습니다")
        key = self.key("DATA_GO_KR_SERVICE_KEY")
        return [
            Request(
                URL,
                {
                    "serviceKey": key,
                    "returnType": "json",
                    "cond[exmn_ymd::GTE]": s.strftime("%Y%m%d"),
                    "cond[exmn_ymd::LTE]": e.strftime("%Y%m%d"),
                    "cond[ctgry_cd::EQ]": ctgry,
                    "cond[item_cd::EQ]": code,
                },
            )
            for ctgry, code in codes
            for s, e in year_chunks(start, end)
        ]

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        return data_go_kr_items(payload)
