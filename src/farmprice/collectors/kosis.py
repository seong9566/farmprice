"""KOSIS 재배면적·생산량 (연 단위).

- 엔드포인트: https://kosis.kr/openapi/Param/statisticsParameterData.do
- 통계표 ID(tblId)와 항목 ID(itmId)는 KOSIS '개발가이드 > URL 생성'에서
  표를 고른 뒤 확인해 KOSIS_TABLES에 채운다. 비어 있으면 NotReadyError.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from farmprice.collectors.base import Collector, NotReadyError
from farmprice.httpclient import Request
from farmprice.items import Item

URL = "https://kosis.kr/openapi/Param/statisticsParameterData.do"


@dataclass(frozen=True)
class KosisTable:
    org_id: str
    tbl_id: str
    itm_id: str = "ALL"
    obj_l1: str = "ALL"


# 통계청(orgId=101) 농작물생산조사 표. 키 발급 후 채운다.
KOSIS_TABLES: dict[str, KosisTable | None] = {
    "onion": None,
    "garlic": None,
}


class KosisCollector(Collector):
    source = "kosis_area"
    title = "KOSIS 재배면적·생산량"
    dataset_url = "https://kosis.kr/openapi/"
    required_keys = ("KOSIS_API_KEY",)

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        table = KOSIS_TABLES.get(item.key)
        if table is None:
            raise NotReadyError(
                f"{item.name}의 KOSIS 통계표 ID가 아직 없습니다. "
                "farmprice/collectors/kosis.py의 KOSIS_TABLES를 채우세요."
            )
        return [
            Request(
                URL,
                {
                    "method": "getList",
                    "apiKey": self.key("KOSIS_API_KEY"),
                    "orgId": table.org_id,
                    "tblId": table.tbl_id,
                    "itmId": table.itm_id,
                    "objL1": table.obj_l1,
                    "format": "json",
                    "jsonVD": "Y",
                    "prdSe": "Y",
                    "startPrdDe": str(start.year),
                    "endPrdDe": str(end.year),
                },
            )
        ]

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        if isinstance(payload, dict) and "err" in payload:
            raise RuntimeError(f"KOSIS 오류 {payload.get('err')}: {payload.get('errMsg')}")
        return (list(payload) if isinstance(payload, list) else []), None
