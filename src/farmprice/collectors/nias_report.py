"""국립축산과학원 축산 가격 동향 보고서 목록 (공공데이터포털 15102029).

https://www.data.go.kr/data/15102029/openapi.do
- 엔드포인트: https://apis.data.go.kr/1390906/nias_gong_api1/getList_api1 (XML)
- 파라미터: startDate, endDate (YYYYMMDD), pageNo, numOfRows
- 응답(2026-12 확인): contentId, subject 제목, regDate 등록일, viewCnt, atchfileNm/atchfileUrl 첨부(hwpx),
  previewUrl, contentsKor 요약(HTML), originUrl. 정상 resultCode는 "200". 주간 보고서라 1년에 약 52건.
- 숫자 시계열이 아니라 보고서 목록이다. 품목 구분이 없어서 축산 품목 중 소(beef)로 한 번만 받는다.
- 첨부 hwpx 안의 숫자는 이 API로 오지 않는다. 필요하면 내려받아 따로 읽는다.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from farmprice.collectors.base import Collector, data_go_kr_items, year_chunks
from farmprice.httpclient import Request
from farmprice.items import Item

URL = "https://apis.data.go.kr/1390906/nias_gong_api1/getList_api1"


class NiasReportCollector(Collector):
    source = "nias_report"
    title = "국립축산과학원 축산 가격 동향 보고서 목록"
    dataset_url = "https://www.data.go.kr/data/15102029/openapi.do"
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    page_param = "pageNo"
    rows_param = "numOfRows"
    rows_per_page = 100
    xml_response = True
    item_kinds = ("livestock",)

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        if item.key != "beef":  # 품목 구분 없는 목록이라 한 번만 받는다
            return []
        key = self.key("DATA_GO_KR_SERVICE_KEY")
        return [
            Request(
                URL,
                {"serviceKey": key, "startDate": s.strftime("%Y%m%d"), "endDate": e.strftime("%Y%m%d")},
            )
            for s, e in year_chunks(start, end)
        ]

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        return data_go_kr_items(payload)
