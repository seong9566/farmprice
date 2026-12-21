"""KAMIS 농산물유통정보 기간별 품목 가격 (소매·도매).

- 엔드포인트: http://www.kamis.or.kr/service/price/xml.do?action=periodProductList
- p_productclscode: 01 소매, 02 도매
- 한 번에 긴 기간을 받으면 잘릴 수 있어 연 단위로 나눈다.
- 응답: {"data": {"error_code": "000", "item": [...]}}
"""

from __future__ import annotations

from datetime import date
from typing import Any

from farmprice.collectors.base import Collector, year_chunks
from farmprice.httpclient import Request
from farmprice.items import Item

URL = "http://www.kamis.or.kr/service/price/xml.do"


class _KamisCollector(Collector):
    required_keys = ("KAMIS_CERT_KEY", "KAMIS_CERT_ID")
    dataset_url = "https://www.kamis.or.kr/customer/reference/openapi_list.do"
    product_cls = ""

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        key = self.key("KAMIS_CERT_KEY")
        cert_id = self.key("KAMIS_CERT_ID")
        rank = item.kamis.retail_rank if self.product_cls == "01" else item.kamis.wholesale_rank
        reqs = []
        for s, e in year_chunks(start, end):
            reqs.append(
                Request(
                    URL,
                    {
                        "action": "periodProductList",
                        "p_productclscode": self.product_cls,
                        "p_startday": s.isoformat(),
                        "p_endday": e.isoformat(),
                        "p_itemcategorycode": item.kamis.category,
                        "p_itemcode": item.kamis.item,
                        "p_kindcode": item.kamis.kind,
                        "p_productrankcode": rank,
                        "p_countrycode": "",  # 빈 값 = 전국 평균
                        "p_convert_kg_yn": "Y",
                        "p_cert_key": key,
                        "p_cert_id": cert_id,
                        "p_returntype": "json",
                    },
                )
            )
        return reqs

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):  # 데이터가 없으면 data가 리스트(["001"])로 온다
            return [], 0
        code = str(data.get("error_code", "000"))
        if code == "001":
            return [], 0
        if code != "000":
            raise RuntimeError(f"KAMIS 오류 {code}")
        items = data.get("item") or []
        if isinstance(items, dict):
            items = [items]
        return list(items), None


class KamisRetailCollector(_KamisCollector):
    source = "kamis_retail"
    title = "KAMIS 소매가격"
    product_cls = "01"


class KamisWholesaleCollector(_KamisCollector):
    source = "kamis_wholesale"
    title = "KAMIS 도매가격"
    product_cls = "02"
