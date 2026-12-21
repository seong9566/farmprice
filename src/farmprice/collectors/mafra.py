"""농림축산식품 공공데이터포털(data.mafra.go.kr) Open API.

- 주소 형식: http://211.237.50.150:7080/openapi/{API_KEY}/json/{GRID_ID}/{START}/{END}?파라미터
  (인증키가 URL 경로에 들어간다. 한 번에 최대 1,000행)
- 응답: {GRID_ID: {"totalCnt": n, "result": {"code": "INFO-000"}, "row": [...]}}
- 주의: 이 주소는 IP와 7080 포트라서 클라우드 작업 환경에서는 막힐 수 있다.

현재 구현: 도매시장 실시간 경락 정보 (Grid_20240625000000000654_1)
  필수 SALEDATE(YYYYMMDD), WHSALCD(도매시장 코드). 선택 LARGE/MID/SMALL.
  2024-12 이전부터 최근까지 조회된다 (2026-12 샘플 키로 확인).
  응답 필드: SALEDATE, WHSALCD/WHSALNAME, CMPCD/CMPNAME, LARGE/MID/SMALL(+NAME),
            SANCD/SANNAME 산지, COST 경락가, QTY 물량, STD 규격, SBIDTIME 경락일시
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Iterator

from farmprice.collectors.base import Collector
from farmprice.httpclient import KEY_PLACEHOLDER, Request, fetch_json
from farmprice.items import Item

BASE = "http://211.237.50.150:7080/openapi"
PAGE_SIZE = 1000

# 기본 수집 시장. 110001 = 서울 가락. 다른 시장은 필요할 때 추가한다.
DEFAULT_MARKETS = ("110001",)


def parse_mafra(payload: Any) -> tuple[list[dict], int | None]:
    if not isinstance(payload, dict) or not payload:
        raise RuntimeError(f"MAFRA 응답 형식이 예상과 다릅니다: {str(payload)[:200]}")
    # 키 오류 등은 그리드로 감싸지 않고 {"result": {...}}로 온다.
    grid = payload if "result" in payload else next(iter(payload.values()))
    if not isinstance(grid, dict):
        raise RuntimeError(f"MAFRA 응답 형식이 예상과 다릅니다: {str(payload)[:200]}")
    result = grid.get("result") or {}
    code = str(result.get("code", ""))
    if code == "INFO-200":  # 해당하는 데이터가 없음
        return [], 0
    if code != "INFO-000":
        raise RuntimeError(f"MAFRA 오류 {code}: {result.get('message')}")
    rows = grid.get("row") or []
    if isinstance(rows, dict):
        rows = [rows]
    total = grid.get("totalCnt")
    return list(rows), int(total) if total is not None else None


class MafraAuctionCollector(Collector):
    source = "mafra_auction"
    title = "농림축산식품 공공데이터 도매시장 경락 정보"
    dataset_url = "https://data.mafra.go.kr/opendata/data/indexOpenDataDetail.do?data_id=20240625000000002460"
    required_keys = ("MAFRA_API_KEY",)
    grid_id = "Grid_20240625000000000654_1"
    markets: tuple[str, ...] = DEFAULT_MARKETS

    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        key = self.key("MAFRA_API_KEY")
        reqs = []
        day = start
        while day <= end:
            for market in self.markets:
                params: dict[str, Any] = {"SALEDATE": day.strftime("%Y%m%d"), "WHSALCD": market}
                if item.mafra_large:
                    params["LARGE"] = item.mafra_large
                if item.mafra_mid:
                    params["MID"] = item.mafra_mid
                url = f"{BASE}/{KEY_PLACEHOLDER}/json/{self.grid_id}/1/{PAGE_SIZE}"
                reqs.append(Request(url, params, path_key=key or None))
            day += timedelta(days=1)
        return reqs

    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        return parse_mafra(payload)

    def _iter_pages(self, req: Request) -> Iterator[list[dict]]:
        start = 1
        while True:
            url = req.url.replace(f"/1/{PAGE_SIZE}", f"/{start}/{start + PAGE_SIZE - 1}")
            records, total = self.parse(
                fetch_json(Request(url, req.params, path_key=req.path_key), self.session)
            )
            yield records
            start += PAGE_SIZE
            if not records or total is None or start > total:
                return


class MafraSettlementCollector(MafraAuctionCollector):
    """전국 공영도매시장 정산정보 (Grid_20240625000000000653_1).

    경매 1건이 아니라 시장·법인·품목·등급·규격별로 하루치를 묶은 값이다.
    2020-01-01부터 제공된다고 안내돼 있어 과거 이력의 주 소스로 쓴다.
    응답 필드: SALEDATE, WHSALCD/WHSALNAME, CMPCD/CMPNAME, LARGE/MID/SMALL(+NAME),
              DANQ 단위수량, DANCD 단위코드, POJCD 포장코드, STD 규격, SIZECD/SIZENAME,
              LVCD/LVNAME 등급, SANCD/SANNAME 산지,
              TOTQTY 총물량, TOTAMT 총금액(원), MINAMT/MAXAMT/AVGAMT 최저·최고·평균 경락가
    """

    source = "mafra_settlement"
    title = "농림축산식품 공공데이터 전국 공영도매시장 정산정보"
    dataset_url = "https://data.mafra.go.kr/opendata/data/indexOpenDataDetail.do?data_id=20240625000000002459"
    grid_id = "Grid_20240625000000000653_1"
