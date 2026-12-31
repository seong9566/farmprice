"""14차 연구 코드의 약속을 지키는지: 원장 사슬, 연간 표의 짝, 화면이 앞날을 보여 주지 않는지. 결과 파일 없이 돈다."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R14 = ROOT / "scripts/research/r14"
LEDGER = ROOT / "docs/research/round14/live/r14_forecasts.jsonl"


def test_ledger_chain_and_shape():
    rows = [json.loads(x) for x in LEDGER.read_text().splitlines()]
    assert len(rows) == 702 and len({r["forecast_id"] for r in rows}) == 702
    prev = "0" * 64
    for r in rows:
        assert r["prev_hash"] == prev
        prev = r["row_hash"]
        assert re.fullmatch(r"[0-9a-f]{64}", prev) and r["answer"] is None
        if r["kind"] == "price":
            assert r["future_status"] == "순수 미래" and r["issued_at"][:10] < r["target_start"]
        else:
            assert r["future_status"] != "순수 미래"


def test_intervals_are_ordered():
    for r in map(json.loads, LEDGER.read_text().splitlines()):
        iv = r.get("interval") or {}
        if r["kind"] == "price" and all(k in iv for k in ("50%", "80%", "95%")) and None not in iv["80%"]:
            assert iv["95%"][0] <= iv["80%"][0] <= iv["50%"][0] <= iv["50%"][1] <= iv["80%"][1] <= iv["95%"][1]


def test_annual_uses_only_previous_november():
    s = (R14 / "long14.py").read_text()
    assert 'validate="one_to_one"' in s and "q.goal.str[:4].astype(int) == q.yr0" in s


def test_replay_hides_the_future():
    s = (R14 / "html/replay.html").read_text()
    assert "z.공개<=r.본날" in s and "hide?V.slice(0,-1)" in s and "j1=n-1-X0" in s


def test_settings_file_is_unchanged_since_scoring():
    assert hashlib.sha256((R14 / "frozen14.json").read_bytes()).hexdigest() == FROZEN


FROZEN = "b13f5dfe7bc1761913a1b095a62dee3da0379838242b0eddde123343f734a452"
