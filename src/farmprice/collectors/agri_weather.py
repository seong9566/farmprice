"""농촌진흥청 농업기상 기본 관측데이터 (공공데이터포털 15078057).

https://www.data.go.kr/data/15078057/openapi.do
- 엔드포인트: https://apis.data.go.kr/1390802/AgriWeather/WeatherObsrInfo/V3/GnrlWeather/getWeatherMonDayList3
  (월 단위 일자료. 2026-12-22 실제 호출로 확인. 10분 자료는 getWeatherTenMinList3)
- 파라미터: Page_No, Page_Size(최대 1000), search_Year, search_Month,
  obsr_Spot_Nm(관측지점명 부분 일치, 예: "무안" → 무안군 ○○면 지점들), obsr_Spot_Cd
- 응답(XML): stn_Cd/stn_Name 지점, date, temp/hghst_Artmp/lowst_Artmp 기온, hum 습도,
  widdir/wind/max_Wind 바람, rn 강수, sun_Time 일조, srqty 일사량, condens_Time 결로시간,
  gr_Temp 초상온도, soil_Temp 지중온도, soil_Wt 토양수분
- 전국 약 200여 지점, 2010년대 초부터 지점이 늘었다(2010-05 1,273행, 2024-05 6,583행).
- 개발계정 하루 1,000회 제한. 주산지 시군 이름으로 걸러 월마다 1회씩 부른다.
- ASOS(기상청)보다 주산지 들녘에 가까운 지점이 많고 토양수분·결로시간이 있다.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from farmprice.collectors.base import Collector, NotReadyError
from farmprice.httpclient import Request
from farmprice.items import Item

URL = (
    "https://apis.data.go.kr/1390802/AgriWeather/WeatherObsrInfo/V3/GnrlWeather/"
    "getWeatherMonDayList3"
)


def month_iter(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


class AgriWeatherCollector(Collector):
    source = "agri_weather"
    title = "농진청 농업기상 일자료 (주산지 시군)"
    dataset_url = "https://www.data.go.kr/data/15078057/openapi.do"
    required_keys = ("DATA_GO_KR_SERVICE_KEY",)
    page_param = "Page_No"
    rows_param = "Page_Size"
    rows_per_page = 1000
    xml_response = True
    item_kinds = ("crop",)

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        if not item.agri_weather_areas:
            raise NotReadyError(f"{item.name}의 농업기상 주산지 시군이 없습니다")
        key = self.key("DATA_GO_KR_SERVICE_KEY")
        return [
            Request(
                URL,
                {
                    "serviceKey": key,
                    "search_Year": str(y),
                    "search_Month": f"{m:02d}",
                    "obsr_Spot_Nm": area,
                },
            )
            for area in item.agri_weather_areas
            for y, m in month_iter(start, end)
        ]

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        resp = payload.get("response", {}) if isinstance(payload, dict) else {}
        header = resp.get("header") or {}
        code = str(header.get("result_Code", ""))
        if code != "200":
            raise RuntimeError(f"농업기상 오류 {code}: {header.get('result_Msg')}")
        body = resp.get("body") or {}
        items = body.get("items") or []
        if isinstance(items, dict):
            items = items.get("item") or []
        if isinstance(items, dict):
            items = [items]
        total = body.get("total_Count")
        return list(items), int(total) if total not in (None, "") else None
