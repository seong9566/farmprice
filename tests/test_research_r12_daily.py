"""daily12: 경매가 없던 날의 빈 줄을 빼고, 받은 날 당일 줄과 이미 있는 줄은 더하지 않는다."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/research/r12"))
import daily12 as D


def row(item, day, won=None, grade="등외제외"):
    k = {"beef": "CTotAmt", "pork": "c_1101eTotAmt"}[item]
    return {"_item": item, "auctYmd": day, "gradeNm": grade, **({k: won} if won else {})}


def test_ingest(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "RAW", tmp_path)
    for i in ("beef", "pork"):
        (tmp_path / "ekape_auction_recent" / i).mkdir(parents=True)
    d = {"to": "2026-12-30", "auction": [row("beef", "20261225"), row("beef", "20261229", "24589"), row("beef", "20261230", "24000"), row("pork", "20261229", "5494"), row("pork", "20261229", "5600", "1+")]}
    assert D.ingest(d) == {"beef": {"new_rows": 1, "days": ["20261229"]}, "pork": {"new_rows": 2, "days": ["20261229"]}}
    assert all(v["new_rows"] == 0 for v in D.ingest(d).values())
    assert len((tmp_path / "ekape_auction_recent/beef/live.jsonl").read_text().splitlines()) == 1
    assert all(json.loads(x) for x in (tmp_path / "ekape_auction_recent/pork/live.jsonl").open())
