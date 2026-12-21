"""기상청 종관기상관측(ASOS) 일자료 (공공데이터포털 15059093).

- 엔드포인트: https://apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList
- 지점 하나씩, 연 단위로 요청한다 (numOfRows 최대 999 > 366일).
- 전날까지 자료만 제공된다.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from farmprice.collectors.base import Collector, data_go_kr_items, year_chunks
from farmprice.httpclient import Request
from farmprice.items import Item

URL = "https://apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList"


class AsosCollector(Collector):
    source = "asos"
    title = "기상청 ASOS 일자료 (주산지)"
    dataset_url = "https://www.data.go.kr/data/15059093/openapi.do"
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    page_param = "pageNo"
    rows_param = "numOfRows"
    rows_per_page = 999

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        key = self.key("DATA_GO_KR_SERVICE_KEY")
        reqs = []
        for stn in item.asos_stations:
            for s, e in year_chunks(start, end):
                reqs.append(
                    Request(
                        URL,
                        {
                            "serviceKey": key,
                            "dataType": "JSON",
                            "dataCd": "ASOS",
                            "dateCd": "DAY",
                            "startDt": s.strftime("%Y%m%d"),
                            "endDt": e.strftime("%Y%m%d"),
                            "stnIds": stn,
                        },
                    )
                )
        return reqs

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        return data_go_kr_items(payload)
