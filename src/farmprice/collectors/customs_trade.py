"""관세청 품목별 국가별 수출입실적 (공공데이터포털 15100475).

수입 양파·마늘, 수입 쇠고기·돼지고기의 월별 물량(kg)과 금액(달러)을 받는다.
금액 ÷ 중량으로 수입 단가(달러/kg)를 구해 수입 시세 동향으로 쓴다.
https://www.data.go.kr/data/15100475/openapi.do

- 엔드포인트: https://apis.data.go.kr/1220000/nitemtrade/getNitemtradeList (XML 응답)
- 파라미터: strtYymm, endYymm (YYYYMM, 한 번에 1년 이내), hsSgn (HS 코드), cntyCd (국가코드)
- 명세에는 cntyCd가 필수로 적혀 있다. 비우면 전체 국가가 오는지 첫 실수집 때 확인한다.
  안 되면 COUNTRIES에 주요 수입국을 넣어 국가별로 요청한다.
- 응답: 기간, 국가, 품목명, HS코드, 수출·수입 중량(kg)과 금액(달러), 무역수지
- 개발계정 하루 10,000건. HS 1개 × 1년 = 1건이라 넉넉하다.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from farmprice.collectors.base import Collector, NotReadyError, data_go_kr_items, month_chunks
from farmprice.httpclient import Request
from farmprice.items import Item

URL = "https://apis.data.go.kr/1220000/nitemtrade/getNitemtradeList"

# 국가를 나눠 받아야 할 때 쓴다. 비어 있으면 cntyCd 없이 요청한다.
COUNTRIES: tuple[str, ...] = ()


class CustomsTradeCollector(Collector):
    source = "customs_trade"
    title = "관세청 품목별 수출입실적 (수입 물량·금액)"
    dataset_url = "https://www.data.go.kr/data/15100475/openapi.do"
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    item_kinds = ("crop", "livestock")
    xml_response = True

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        if not item.hs_codes:
            raise NotReadyError(f"{item.name}의 HS 코드가 없습니다")
        key = self.key("DATA_GO_KR_SERVICE_KEY")
        reqs = []
        for hs in item.hs_codes:
            for s, e in month_chunks(start, end, 12):
                for cnty in COUNTRIES or (None,):
                    params: dict[str, Any] = {
                        "serviceKey": key,
                        "strtYymm": s,
                        "endYymm": e,
                        "hsSgn": hs,
                    }
                    if cnty:
                        params["cntyCd"] = cnty
                    reqs.append(Request(URL, params))
        return reqs

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        records, _ = data_go_kr_items(payload)
        # 결과 맨 끝에 '총계' 행이 붙는 경우가 있어 따로 표시만 하고 남겨 둔다.
        return records, None
