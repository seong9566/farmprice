"""실전 기록에 쓸 새 가격만 받는다. 공공데이터포털에 접속되는 컴퓨터(회사 Mac)에서 돌린다. 10차 수집 함수(sources10)를 그대로 쓴다.

    .venv/bin/python scripts/research/r12/collect12.py --out <폴더> [--days 10]
    → live_input_<받은 날>.json (한 파일: 지역 도매가 줄, 소·돼지 경락가 원자료 줄, 원천별 상태)

키는 환경변수 DATA_GO_KR_SERVICE_KEY나 실행 폴더의 .env에서만 읽고 적지 않는다. 축평원은 하루치마다 두 번(--days 10이면 20번 안팎) 부른다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "r10"), str(HERE.parents[2] / "src")]
import sources10 as X

KST = timezone(timedelta(hours=9))


def key() -> str:
    k = os.environ.get("DATA_GO_KR_SERVICE_KEY", "")
    if not k and Path(".env").exists():
        for line in Path(".env").read_text(encoding="utf8").splitlines():
            if line.strip().startswith("DATA_GO_KR_SERVICE_KEY="):
                k = line.split("=", 1)[1].strip().strip("\"'")
    if not k:
        raise SystemExit("DATA_GO_KR_SERVICE_KEY가 없다")
    return k


def auction(s, k: str, first: date, last: date) -> list[dict]:
    rows, day = [], first
    while day <= last:
        if day.weekday() != 6:                                                   # 일요일은 경매가 없다
            for item, path, extra in (("beef", "auct/cattle", {"breedCd": "024001", "sexCd": "025003"}), ("pork", "auct/pigGrade", {"skinYn": "Y"})):
                ymd = day.strftime("%Y%m%d")
                got, _ = X.items(X.call(s, f"{X.EKAPE}/{path}", {"serviceKey": k, "startYmd": ymd, "endYmd": ymd, **extra}, True, 3, 1.0))
                rows += [{**r, "auctYmd": ymd, "_item": item} for r in got]
        day += timedelta(days=1)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--days", type=int, default=10)
    a = ap.parse_args()
    k, s, now = key(), requests.Session(), datetime.now(KST)
    first, last = now.date() - timedelta(days=a.days), now.date()
    out = {"collected_at": now.isoformat(timespec="seconds"), "from": str(first), "to": str(last), "status": {}}
    for name, fn in (("kamis", lambda: X.kamis(s, k, first, last)[["series", "day", "value"]].values.tolist()), ("auction", lambda: auction(s, k, first, last))):
        try:
            out[name] = fn()
            out["status"][name] = {"ok": True, "rows": len(out[name]), "last": max((r[1] if name == "kamis" else r["auctYmd"] for r in out[name]), default=None)}
        except Exception as e:  # noqa: BLE001
            out[name], out["status"][name] = [], {"ok": False, "error": f"{type(e).__name__}: {str(e)[:160]}".replace(k, "***")}
    text = json.dumps(out, ensure_ascii=False)
    if k in text:
        raise SystemExit("결과에 키가 섞여 있어 저장하지 않는다")
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.out / f"live_input_{last:%Y%m%d}.json"
    p.write_text(text, encoding="utf8")
    print(p, p.stat().st_size, json.dumps(out["status"], ensure_ascii=False))
    return 0 if all(v["ok"] for v in out["status"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
