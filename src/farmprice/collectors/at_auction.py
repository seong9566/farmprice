"""aT 전국 공영도매시장 실시간 경매정보 (공공데이터포털 15141808).

https://www.data.go.kr/data/15141808/openapi.do
- 엔드포인트: https://apis.data.go.kr/B552845/katRealTime2/trades2
- 필수: serviceKey, cond[trd_clcln_ymd::EQ] (정산일자 YYYY-MM-DD)
- 하루 단위 조회라서 기간을 일 단위로 쪼갠다. 전국 하루 약 10만 건이라 품목 필터를 꼭 건다.
- 응답 레코드 1건 = 경매 1건. 주요 필드(2026-12 실제 응답으로 확인):
    trd_clcln_ymd 정산일자, scsbd_dt 낙찰일시, whsl_mrkt_cd/nm 도매시장,
    corp_cd/nm 법인, gds_lclsf/mclsf/sclsf_cd/nm 품목 대·중·소분류(품종),
    scsbd_prc 낙찰가(원, 포장단위당), qty 수량, unit_qty/unit_cd/unit_nm 포장 단위(예: 10 kg),
    pkg_nm 포장, plor_cd/nm 산지, trd_se 거래구분(경매/정가 등)
- 헤더 resultCode는 "0"이 정상이다.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from farmprice.collectors.base import Collector, data_go_kr_items
from farmprice.httpclient import Request
from farmprice.items import Item

URL = "https://apis.data.go.kr/B552845/katRealTime2/trades2"


class AtAuctionCollector(Collector):
    source = "at_auction"
    title = "aT 공영도매시장 실시간 경매정보 (도매가)"
    dataset_url = "https://www.data.go.kr/data/15141808/openapi.do"
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    page_param = "pageNo"
    rows_param = "numOfRows"

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        key = self.key("DATA_GO_KR_SERVICE_KEY")
        reqs = []
        day = start
        while day <= end:
            params: dict[str, Any] = {
                "serviceKey": key,
                "returnType": "json",
                "cond[trd_clcln_ymd::EQ]": day.isoformat(),
            }
            if item.at_lclsf:
                params["cond[gds_lclsf_cd::EQ]"] = item.at_lclsf
            if item.at_mclsf:
                params["cond[gds_mclsf_cd::EQ]"] = item.at_mclsf
            reqs.append(Request(URL, params))
            day += timedelta(days=1)
        return reqs

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        return data_go_kr_items(payload)
