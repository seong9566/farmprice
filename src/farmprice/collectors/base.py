"""수집기 공통 틀.

각 수집기는 두 가지만 구현한다.
  - build_requests(item, start, end): 첫 페이지 요청 목록
  - parse(payload): (레코드 목록, 전체 건수 또는 None)
페이지 넘김, 키 확인, dry-run, 저장은 이 클래스가 맡는다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from typing import Any, Iterator

import requests

from farmprice.config import MissingKeyError, Settings
from farmprice.httpclient import Request, fetch_json
from farmprice.items import Item


class NotReadyError(RuntimeError):
    """엔드포인트나 코드가 아직 확정되지 않은 수집기."""


@dataclass
class CollectResult:
    source: str
    item: str
    records: list[dict]
    requests: list[Request]


class Collector(ABC):
    source: str = ""
    title: str = ""
    dataset_url: str = ""
    required_keys: tuple[str, ...] = ()
    # 페이지 파라미터가 있는 API면 이름을 지정한다 (공공데이터포털 공통: pageNo/numOfRows)
    page_param: str | None = None
    rows_param: str | None = None
    rows_per_page: int = 1000
    # 받을 수 있는 품목 종류 (Item.kind). 대부분 농산물 전용이다.
    item_kinds: tuple[str, ...] = ("crop",)
    # 전체 건수보다 적게 받고 끝나면 오류로 볼지. 전체 건수가 정확한 API에만 켠다.
    strict_total: bool = False
    # XML로만 응답하는 API면 True
    xml_response: bool = False

    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self.settings = settings
        self.session = session

    # --- 하위 클래스 구현 부분 ---------------------------------------------
    @abstractmethod
    def build_requests(self, item: Item, start: date, end: date) -> list[Request]:
        ...

    @abstractmethod
    def parse(self, payload: Any) -> tuple[list[dict], int | None]:
        ...

    # --- 공통 동작 ---------------------------------------------------------
    def key(self, env_name: str) -> str:
        """인증키. plan()(dry-run) 중에는 키가 없어도 빈 문자열을 돌려준다."""
        if self.dry_run and not self._has(env_name):
            return ""
        return self.settings.require(env_name)

    def _has(self, env_name: str) -> bool:
        try:
            self.settings.require(env_name)
            return True
        except MissingKeyError:
            return False

    def supports(self, item: Item) -> bool:
        return item.kind in self.item_kinds

    def _check_item(self, item: Item) -> None:
        if not self.supports(item):
            raise NotReadyError(f"{self.source}는 {item.name}({item.kind})을 받지 않습니다")

    def plan(self, item: Item, start: date, end: date) -> list[Request]:
        """실제 호출 없이 보낼 요청 목록(첫 페이지)을 만든다. 키가 없어도 된다."""
        self._check_item(item)
        self._dry_run = True
        try:
            return self.build_requests(item, start, end)
        finally:
            self._dry_run = False

    def collect(self, item: Item, start: date, end: date) -> CollectResult:
        self._dry_run = False
        self._check_item(item)
        for env_name in self.required_keys:
            self.settings.require(env_name)
        reqs = self.build_requests(item, start, end)
        records: list[dict] = []
        for req in reqs:
            for page_records in self._iter_pages(req):
                for rec in page_records:
                    records.append(self.tag(rec, item))
        return CollectResult(self.source, item.key, records, reqs)

    def tag(self, rec: dict, item: Item) -> dict:
        return {"_source": self.source, "_item": item.key, **rec}

    def _iter_pages(self, req: Request) -> Iterator[list[dict]]:
        if not self.page_param:
            records, _ = self.parse(fetch_json(req, self.session, xml=self.xml_response))
            yield records
            return
        page = 1
        seen = 0
        while True:
            params = {**req.params, self.page_param: page}
            if self.rows_param:
                params[self.rows_param] = self.rows_per_page
            records, total = self.parse(
                fetch_json(Request(req.url, params, req.path_key), self.session, xml=self.xml_response)
            )
            yield records
            seen += len(records)
            if self.strict_total and not records and total and seen < total:
                raise RuntimeError(f"{self.source}: {total}건 중 {seen}건만 받았습니다")
            if not records or total is None or seen >= total:
                return
            page += 1

    @property
    def dry_run(self) -> bool:
        return getattr(self, "_dry_run", False)


def data_go_kr_items(payload: Any) -> tuple[list[dict], int | None]:
    """공공데이터포털 표준 응답(response.header/body.items.item)을 푼다."""
    resp = payload.get("response", payload) if isinstance(payload, dict) else {}
    header = resp.get("header") or {}
    code = str(header.get("resultCode", "00"))
    if code not in ("00", "0", "000", "200", "INFO-000"):
        if code == "03":  # NO_DATA
            return [], 0
        raise RuntimeError(f"API 오류 {code}: {header.get('resultMsg')}")
    body = resp.get("body") or {}
    items = body.get("items") or []
    if isinstance(items, dict):
        items = items.get("item") or []
    if isinstance(items, dict):  # 1건이면 dict로 오는 경우
        items = [items]
    total = body.get("totalCount")
    return list(items), int(total) if total is not None else None


def month_chunks(start: date, end: date, months: int = 12) -> list[tuple[str, str]]:
    """[start, end]를 최대 months개월씩 (YYYYMM, YYYYMM) 구간으로 쪼갠다."""
    if start > end:
        raise ValueError("start가 end보다 늦습니다")
    first = start.year * 12 + start.month - 1
    last = end.year * 12 + end.month - 1
    chunks = []
    cur = first
    while cur <= last:
        stop = min(cur + months - 1, last)
        chunks.append((f"{cur // 12}{cur % 12 + 1:02d}", f"{stop // 12}{stop % 12 + 1:02d}"))
        cur = stop + 1
    return chunks


def year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """[start, end] 구간을 연 단위로 쪼갠다. API별 최대 조회기간 대응용."""
    if start > end:
        raise ValueError("start가 end보다 늦습니다")
    chunks = []
    cur = start
    while cur <= end:
        chunk_end = min(date(cur.year, 12, 31), end)
        chunks.append((cur, chunk_end))
        cur = date(cur.year + 1, 1, 1)
    return chunks
