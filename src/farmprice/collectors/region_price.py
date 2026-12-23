"""aT 지역별 품목별 도·소매가격 (공공데이터포털 15156062).

https://www.data.go.kr/data/15156062/openapi.do
- 엔드포인트: https://apis.data.go.kr/B552845/perRegion/price (2026-12-23 Mac에서 실제 호출로 확인)
- 필수: cond[exmn_ymd::GTE] / cond[exmn_ymd::LTE] (YYYYMMDD), cond[sgg_cd::EQ] 지역코드 (빠지면 0건)
- 선택: cond[se_cd::EQ] 구분(01 소매, 02 중도매), cond[ctgry_cd::EQ], cond[item_cd::EQ], vrty_cd, grd_cd
- 한 페이지 최대 1000행, 1년 범위를 한 번에 조회할 수 있다. 정상 resultCode "0". 하루 10,000회.
- 응답 필드: exmn_ymd, se_cd/nm, ctgry/item/vrty/grd_cd·nm, sgg_cd/nm, unit, unit_sz,
  exmn_dd_min/avg/max_prc 일별 최저·평균·최고가, exmn_dd_cnvs_min/avg/max_prc kg 환산가
- 중도매 가격은 서울·부산·대구·광주·대전 5개 도시에만 있다(2010·2015·2026 확인). 2010-01부터 있다.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from farmprice.collectors.base import Collector, NotReadyError, data_go_kr_items, year_chunks
from farmprice.httpclient import Request
from farmprice.items import Item

URL = "https://apis.data.go.kr/B552845/perRegion/price"

# 중도매 가격이 있는 도시: 서울, 부산, 대구, 광주, 대전
WHOLESALE_CITIES = ("1101", "2100", "2200", "2401", "2501")
SE_WHOLESALE = "02"


class RegionPriceCollector(Collector):
    source = "region_price"
    title = "aT 지역별 품목별 도·소매가격 (5개 도시 중도매 일별)"
    dataset_url = "https://www.data.go.kr/data/15156062/openapi.do"
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    page_param = "pageNo"
    rows_param = "numOfRows"
    rows_per_page = 1000
    strict_total = True
    item_kinds = ("crop", "fruit")

    cities: tuple[str, ...] = WHOLESALE_CITIES
    # None이면 소매·중도매를 모두 받는다.
    se_cd: str | None = SE_WHOLESALE

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        codes = item.retail_codes or (
            ((item.kamis.category, item.kamis.item),) if item.kamis else ()
        )
        if not codes:
            raise NotReadyError(f"{item.name}의 품목코드가 없습니다")
        key = self.key("DATA_GO_KR_SERVICE_KEY")
        reqs = []
        for ctgry, code in codes:
            for s, e in year_chunks(start, end):
                for city in self.cities:
                    params = {
                        "serviceKey": key,
                        "returnType": "json",
                        "cond[exmn_ymd::GTE]": s.strftime("%Y%m%d"),
                        "cond[exmn_ymd::LTE]": e.strftime("%Y%m%d"),
                        "cond[sgg_cd::EQ]": city,
                        "cond[ctgry_cd::EQ]": ctgry,
                        "cond[item_cd::EQ]": code,
                    }
                    if self.se_cd:
                        params["cond[se_cd::EQ]"] = self.se_cd
                    reqs.append(Request(URL, params))
        return reqs

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        return data_go_kr_items(payload)
