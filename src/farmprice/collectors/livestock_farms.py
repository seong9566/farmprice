"""행정안전부 동물_가축사육업 조회서비스 (공공데이터포털 15155089).

농장별 인허가일자·폐업일자·영업상태로 연도별 신규·폐업 농장 수와 폐업률·지속운영률을 계산한다.
https://www.data.go.kr/data/15155089/openapi.do

- 엔드포인트: https://apis.data.go.kr/1741000/livestock_farming_v2/info_v2 (2026-12-21 실제 호출로 확인)
- 필터: cond[PRMN_LSFBIZ_SPECS::LIKE] 주사육업종(한우·육우·돼지 등),
        cond[LCPMT_YMD::GTE] / cond[LCPMT_YMD::LT] 인허가일자(YYYYMMDD)
- numOfRows 최대 100. 한우 약 15만 건, 돼지 약 1.4만 건.
- 하루 호출 한도가 있다(2026-12-21에 약 1,500회 부근에서 429 코드 22). 깊은 페이지는 자주 끊기므로
  --start/--end(인허가일자)를 월 단위로 잘게 나눠 돌리는 편이 안전하다.
- 주요 필드: MNG_NO 관리번호, FRMHS_UNQ_NO 농장식별번호, PRMN_LSFBIZ_SPECS 업종,
  LCPMT_YMD 인허가일, CLSBIZ_YMD 폐업일, TCBIZ_BGNG_YMD/END_YMD 휴업 기간, LCPMT_RTRCN_YMD 취소일,
  SALS_STTS_CD/NM 영업상태(01 영업/정상, 03 폐업 등), OPN_ATMY_GRP_CD 자치단체, LOTNO_ADDR 주소(일부 가림)
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from farmprice.collectors.base import Collector, NotReadyError, data_go_kr_items, year_chunks
from farmprice.httpclient import Request
from farmprice.items import Item

URL = "https://apis.data.go.kr/1741000/livestock_farming_v2/info_v2"


class LivestockFarmsCollector(Collector):
    source = "livestock_farms"
    title = "행안부 가축사육업 인허가 (농장 신규·폐업)"
    dataset_url = "https://www.data.go.kr/data/15155089/openapi.do"
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    item_kinds = ("livestock",)
    page_param = "pageNo"
    rows_param = "numOfRows"
    rows_per_page = 100

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        if not item.farm_specs:
            raise NotReadyError(f"{item.name}의 가축사육업 업종명이 없습니다")
        key = self.key("DATA_GO_KR_SERVICE_KEY")
        return [
            Request(
                URL,
                {
                    "serviceKey": key,
                    "returnType": "json",
                    "cond[PRMN_LSFBIZ_SPECS::LIKE]": spec,
                    "cond[LCPMT_YMD::GTE]": s.strftime("%Y%m%d"),
                    "cond[LCPMT_YMD::LT]": (e + timedelta(days=1)).strftime("%Y%m%d"),
                },
            )
            for spec in item.farm_specs
            for s, e in self._chunks(start, end)
        ]

    @staticmethod
    def _chunks(start: date, end: date) -> list[tuple[date, date]]:
        """인허가는 2000년 이전이 거의 없어 2000년 전은 한 구간으로 묶고 이후는 연 단위."""
        cut = date(2000, 1, 1)
        if end < cut:
            return [(start, end)]
        head = [(start, cut - timedelta(days=1))] if start < cut else []
        return head + year_chunks(max(start, cut), end)

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        return data_go_kr_items(payload)
