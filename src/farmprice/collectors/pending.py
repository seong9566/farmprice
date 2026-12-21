"""엔드포인트가 활용신청 후에야 공개되는 소스들.

공공데이터포털의 'LINK' 유형 API는 상세 명세가 신청 후 마이페이지에서 보인다.
키를 받으면 명세를 확인해 build_requests/parse를 채운다.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from farmprice.collectors.base import Collector, NotReadyError
from farmprice.httpclient import Request
from farmprice.items import Item


class _PendingCollector(Collector):
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    todo = ""

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        raise NotReadyError(f"{self.title}: 아직 구현 전입니다. {self.todo} ({self.dataset_url})")

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        raise NotReadyError(self.title)


class SettlementCollector(_PendingCollector):
    source = "settlement"
    title = "농림축산식품부 도매시장 정산 가격 정보"
    dataset_url = "https://www.data.go.kr/data/15140583/openapi.do"
    todo = "정산일자·시장·법인별 거래량과 가격. 과거 이력 수집의 주 소스 후보."


class AuctionStandardCollector(_PendingCollector):
    source = "auction_standard"
    title = "전국 농수축산물 도매시장 경락가격 표준데이터"
    dataset_url = "https://www.data.go.kr/data/15029181/standard.do"
    todo = "표준데이터라 파일 내려받기도 가능. 장기 이력 보강용."


class GarakCollector(_PendingCollector):
    source = "garak"
    title = "서울 가락시장 경락가격"
    dataset_url = "https://www.data.go.kr/data/15004517/openapi.do"
    todo = "가격 기준점(가락시장) 일별 경락가."
