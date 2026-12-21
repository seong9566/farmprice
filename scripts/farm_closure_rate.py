"""가축사육업 인허가 원본으로 연도별 농장 신규·퇴출·폐업률·지속운영률을 계산한다.

    python scripts/farm_closure_rate.py data/raw/livestock_farms out.csv

- 퇴출일 = 폐업일(CLSBIZ_YMD), 없으면 인허가 취소일(LCPMT_RTRCN_YMD).
  영업상태가 폐업·취소인데 두 날짜가 모두 비어 있으면(실데이터에 약 10%) 최종수정시점(LAST_MDFCN_PNT)
  연도로 대신한다. 이 값은 실제 퇴출 연도보다 늦을 수 있다.
- 연초 운영 농장 = 그해 1월 1일 이전 인허가, 퇴출일이 없거나 1월 1일 이후인 농장.
- 폐업률 = 그해 퇴출 수 ÷ 연초 운영 농장 수, 지속운영률 = 1 − 폐업률.
- 같은 농장이 업종(한우·육우 등)별로 여러 건일 수 있어 MNG_NO로 중복을 없앤다.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def year_of(value: str | None) -> int | None:
    value = (value or "").strip()
    return int(value[:4]) if len(value) >= 4 and value[:4].isdigit() else None


def load(raw_dir: Path) -> dict[str, dict]:
    farms: dict[str, dict] = {}
    for path in sorted(raw_dir.rglob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                farms[f"{rec['_item']}:{rec.get('MNG_NO')}"] = rec
    return farms


def rates(farms: dict[str, dict]) -> list[dict]:
    by = defaultdict(lambda: defaultdict(lambda: {"new": 0, "exit": 0}))
    spans = defaultdict(list)
    for rec in farms.values():
        key = (rec["_item"], rec.get("PRMN_LSFBIZ_SPECS") or "")
        start = year_of(rec.get("LCPMT_YMD"))
        end = year_of(rec.get("CLSBIZ_YMD")) or year_of(rec.get("LCPMT_RTRCN_YMD"))
        if end is None and str(rec.get("SALS_STTS_CD", "")) not in ("01", "02"):  # 01 영업, 02 휴업
            end = year_of(rec.get("LAST_MDFCN_PNT"))
        if start is None:
            continue
        by[key][start]["new"] += 1
        if end is not None:
            by[key][end]["exit"] += 1
        spans[key].append((start, end))
    rows = []
    for key, years in sorted(by.items()):
        for y in range(min(years), max(years) + 1):
            active = sum(1 for s, e in spans[key] if s < y and (e is None or e >= y))
            ex = years[y]["exit"]
            rate = ex / active if active else None
            rows.append({
                "item": key[0], "spec": key[1], "year": y, "active_start": active,
                "new": years[y]["new"], "exit": ex,
                "closure_rate": round(rate, 4) if rate is not None else "",
                "continuity_rate": round(1 - rate, 4) if rate is not None else "",
            })
    return rows


def main(argv: list[str]) -> int:
    raw, out = Path(argv[1]), Path(argv[2])
    rows = rates(load(raw))
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)}행 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
