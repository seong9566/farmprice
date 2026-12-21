"""축산물품질평가원(data.ekape.or.kr) API. 공공데이터포털 키(DATA_GO_KR_SERVICE_KEY)를 쓴다.

호스트가 data.ekape.or.kr이라 클라우드 환경 네트워크에 이 호스트를 허용해야 한다. 응답은 XML.
resultCode 99 = 그 데이터셋에 활용신청이 안 된 키.

1) 축산물유통정보 (15000577) https://www.data.go.kr/data/15000577/openapi.do
   - grade/consumerPriceMonth: standYm(YYYYMM), judgeKind → 부위·등급별 월 소비자가격(원/100g)과 평년가격
   - grade/LPStock: standYyyy, standMm, judgeKind → 부위별 재고량과 합계(소 kg, 돼지 ton)
   (2026-12-21 실제 호출로 확인. 2015년 자료도 나옴)
2) 축산물등급판정정보 (15058822) https://www.data.go.kr/data/15058822/openapi.do
   - grade/auct/cattle: 도매시장 소도체 등급별 경락가격 (startYmd, endYmd, breedCd, sexCd ...)
   - grade/auct/pigGrade: 돼지도체 등급별 경락가격 (startYmd, endYmd, skinYn, sexCd ...)
   기간을 길게 주면 합산값이 와서 하루씩 요청한다.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from farmprice.collectors.base import Collector, NotReadyError, data_go_kr_items
from farmprice.httpclient import Request
from farmprice.items import Item

BASE = "http://data.ekape.or.kr/openapi-data/service/user/grade"


def _months(start: date, end: date) -> list[tuple[int, int]]:
    out = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


class _EkapeCollector(Collector):
    dataset_url = "https://www.data.go.kr/data/15000577/openapi.do"
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    item_kinds = ("livestock",)
    xml_response = True

    def kind(self, item: Item) -> str:
        if not item.ekape_kind:
            raise NotReadyError(f"{item.name}의 축평원 축종코드가 없습니다")
        return item.ekape_kind

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        return data_go_kr_items(payload)


class EkapeConsumerPriceCollector(_EkapeCollector):
    source = "ekape_consumer"
    title = "축평원 부위·등급별 월 소비자가격"

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        kind, key = self.kind(item), self.key("DATA_GO_KR_SERVICE_KEY")
        return [
            Request(f"{BASE}/consumerPriceMonth",
                    {"serviceKey": key, "standYm": f"{y}{m:02d}", "judgeKind": kind})
            for y, m in _months(start, end)
        ]

    def _iter_pages(self, req: Request):  # 응답에 기준월이 없어 넣어 준다
        for page in super()._iter_pages(req):
            yield [{"standYm": req.params["standYm"], **r} for r in page]


class EkapeStockCollector(_EkapeCollector):
    source = "ekape_stock"
    title = "축평원 부위별 월 재고동향"

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        kind, key = self.kind(item), self.key("DATA_GO_KR_SERVICE_KEY")
        return [
            Request(f"{BASE}/LPStock",
                    {"serviceKey": key, "standYyyy": str(y), "standMm": str(m), "judgeKind": kind})
            for y, m in _months(start, end)
        ]


class EkapeAuctionCollector(_EkapeCollector):
    source = "ekape_auction"
    title = "축평원 소·돼지 도체 등급별 경락가격 (일)"
    dataset_url = "https://www.data.go.kr/data/15058822/openapi.do"

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        kind, key = self.kind(item), self.key("DATA_GO_KR_SERVICE_KEY")
        path = "auct/cattle" if kind == "4301" else "auct/pigGrade"
        reqs = []
        day = start
        while day <= end:
            ymd = day.strftime("%Y%m%d")
            reqs.append(Request(f"{BASE}/{path}", {"serviceKey": key, "startYmd": ymd, "endYmd": ymd}))
            day += timedelta(days=1)
        return reqs

    def _iter_pages(self, req: Request):
        for page in super()._iter_pages(req):
            yield [{"auctYmd": req.params["startYmd"], **r} for r in page]
