"""aT 연월별 도·소매가격 정보 (공공데이터포털 15156060).

https://www.data.go.kr/data/15156060/openapi.do
- 엔드포인트: https://apis.data.go.kr/B552845/perYearMonth/price (2026-12-22 실제 호출로 확인)
- 필터: cond[exmn_ym::GTE] / cond[exmn_ym::LTE] (조사연월 YYYYMM), cond[ctgry_cd::EQ], cond[item_cd::EQ]
  (품목코드는 KAMIS·기간별 소매가격과 같다. 양파 245, 깐마늘 258, 피마늘(통마늘) 244. 축산은 닭고기·계란뿐)
- 응답 필드: exmn_ym 조사연월, se_cd/nm 구분(소매·중도매), sgg_cd/nm 지역, ctgry/item/vrty/grd_cd·nm,
  unit·unit_sz 단위, pmm_avgprc/hgprc/lwprc/stddvtn 월별 평균·최고·최저가·표준편차,
  pmm_cfcntvrtn 변동계수, pmm_cfcntrng 진폭계수, pyy_* 같은 값의 연별 통계, orgnl_reg_dt 등록일시
- 일별 소매가(retail_price)로 직접 낸 월평균을 검증하는 용도다. 도매(중도매) 월평균도 함께 온다.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from farmprice.collectors.base import Collector, NotReadyError, data_go_kr_items, year_chunks
from farmprice.httpclient import Request
from farmprice.items import Item

URL = "https://apis.data.go.kr/B552845/perYearMonth/price"


class MonthlyPriceCollector(Collector):
    source = "monthly_price"
    title = "aT 연월별 도·소매가격 (월평균·최고·최저, 검증용)"
    dataset_url = "https://www.data.go.kr/data/15156060/openapi.do"
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    page_param = "pageNo"
    rows_param = "numOfRows"
    # 1000행씩 받으면 서버가 자주 끊긴다. 작게 나눠 받는다.
    rows_per_page = 300
    strict_total = True
    # 축산물 부류(500)에는 닭고기·계란만 있고 소·돼지는 없다 (2026-12 확인).
    item_kinds = ("crop", "bulb", "fruit")

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        codes = item.retail_codes or (
            ((item.kamis.category, item.kamis.item),) if item.kamis else ()
        )
        if not codes:
            raise NotReadyError(f"{item.name}의 품목코드가 없습니다")
        key = self.key("DATA_GO_KR_SERVICE_KEY")
        return [
            Request(
                URL,
                {
                    "serviceKey": key,
                    "returnType": "json",
                    "cond[exmn_ym::GTE]": s.strftime("%Y%m"),
                    "cond[exmn_ym::LTE]": e.strftime("%Y%m"),
                    "cond[ctgry_cd::EQ]": ctgry,
                    "cond[item_cd::EQ]": code,
                },
            )
            for ctgry, code in codes
            for s, e in year_chunks(start, end)
        ]

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        return data_go_kr_items(payload)
