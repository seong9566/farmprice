"""KOSIS 재배면적·생산량(연)과 가축 사육두수(분기).

- 엔드포인트: https://kosis.kr/openapi/Param/statisticsParameterData.do
- 통계표는 2026-12-21 KOSIS 검색·메타 API로 확인했다 (orgId 101 = 국가데이터처/통계청).
    DT_1ET0291 채소생산량(조미채소), 연 1980~: 시도별 면적(ha)·10a당 생산량(kg)·생산량(톤)
    DT_1ET0292 과실생산량(성과수+미과수), 연 1980~: 시도별 면적(ha)·10a당 생산량(kg)·생산량(톤)
    DT_1EO200  축종별 시도별 농장수 및 마릿수, 분기 2014~: 한육우·한우
    DT_1EO099  축종별 시도별 가구수 및 마리수, 분기 1983~2017: 한육우·한우·돼지
    DT_1EO311  돼지 시도/사육규모별 농장수 및 마릿수, 분기 2017~
  2017년에 표가 바뀌어(가구수 → 농장수) 옛 표와 새 표를 둘 다 받아 이어 붙인다.
- itmId는 공백으로 여러 개를 넘긴다 (쿼리에서 '+'로 바뀜). 분기 기간은 YYYYQQ(예: 201401).
- 한 번에 4만 셀까지라 시도 19 × 항목 4 × 분기 50 정도는 한 번에 된다.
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
    itm_ids: tuple[str, ...] = ("ALL",)
    obj_l1: str = "ALL"  # 시도: ALL = 전국과 모든 시도
    obj_l2: str | None = None
    period: str = "Y"  # Y 연, Q 분기
    first_year: int = 1900
    last_year: int = 9999


KOSIS_TABLES: dict[str, tuple[KosisTable, ...]] = {
    "onion": (KosisTable("101", "DT_1ET0291", ("T76", "T78", "T80")),),
    "garlic": (KosisTable("101", "DT_1ET0291", ("T88", "T90", "T92")),),
    "apple": (KosisTable("101", "DT_1ET0292", ("T06", "T08", "T10")),),
    "pear": (KosisTable("101", "DT_1ET0292", ("T12", "T14", "T16")),),
    "beef": (
        KosisTable("101", "DT_1EO099", ("T11", "T12", "T01", "T02"), period="Q", last_year=2017),
        KosisTable("101", "DT_1EO200", ("T11", "T12", "T01", "T02"), period="Q", first_year=2014),
    ),
    "pork": (
        KosisTable("101", "DT_1EO099", ("T07", "T08"), period="Q", last_year=2017),
        # 사육규모 합계(00)만
        KosisTable("101", "DT_1EO311", ("T01", "T02"), obj_l2="00", period="Q", first_year=2017),
    ),
}


class KosisCollector(Collector):
    source = "kosis_area"
    title = "KOSIS 재배면적·생산량(연), 한우·돼지 사육두수(분기)"
    dataset_url = "https://kosis.kr/openapi/"
    required_keys = ("KOSIS_API_KEY",)
    item_kinds = ("crop", "fruit", "livestock")

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        tables = KOSIS_TABLES.get(item.key)
        if not tables:
            raise NotReadyError(f"{item.name}의 KOSIS 통계표가 없습니다 (kosis.py KOSIS_TABLES)")
        reqs = []
        for t in tables:
            y0, y1 = max(start.year, t.first_year), min(end.year, t.last_year)
            if y0 > y1:
                continue
            if t.period == "Q":
                s, e = f"{y0}01", f"{y1}04"
            else:
                s, e = str(y0), str(y1)
            params: dict[str, Any] = {
                "method": "getList",
                "apiKey": self.key("KOSIS_API_KEY"),
                "orgId": t.org_id,
                "tblId": t.tbl_id,
                "itmId": " ".join(t.itm_ids) + " ",
                "objL1": t.obj_l1,
                "format": "json",
                "jsonVD": "Y",
                "prdSe": t.period,
                "startPrdDe": s,
                "endPrdDe": e,
            }
            if t.obj_l2:
                params["objL2"] = t.obj_l2
            reqs.append(Request(URL, params))
        return reqs

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        if isinstance(payload, dict) and "err" in payload:
            if str(payload.get("err")) == "30":  # 데이터 없음
                return [], 0
            raise RuntimeError(f"KOSIS 오류 {payload.get('err')}: {payload.get('errMsg')}")
        return (list(payload) if isinstance(payload, list) else []), None
