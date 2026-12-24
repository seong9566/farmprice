"""한국육류유통수출협회 공개 화면에서 도매시장별 일별 경락가(돼지, 한우)를 하루씩 받아 jsonl로 쌓는다.

    python scripts/research/r5/fetch_kmta_daily.py pork 2008-01-01 2022-07-19 --out data/raw/kmta_daily

화면의 출처는 축산물품질평가원이다. 2022-07-20부터는 값이 비어 있다(2026-12-24 확인). 최근 날짜부터 받고, 받은 날은 건너뛴다.
협회에 재배포 조건을 확인하지 않았으므로 원값은 저장소와 외부 묶음에 넣지 않는다.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://www.kmta.or.kr/kr/price/info_{}.php?scode=21"
WAIT = 0.4


def page(kind: str, day: str) -> str:
    y, m, d = day.split("-")
    body = urllib.parse.urlencode({"go": "average", "year": y, "month": m, "day": d, "year2": y, "month2": m, "day2": d}).encode()
    with urllib.request.urlopen(URL.format(kind), data=body, timeout=40) as r:
        raw = r.read()
    return raw.decode("utf-8" if b"utf-8" in raw[:3000].lower() else "cp949", "replace")


def table(text: str) -> list[list[str]]:
    """조회 양식 바로 아래 첫 표. 화면 아래의 작년 표는 버린다."""
    start = text.find('name="form"')
    if start < 0:
        raise ValueError("조회 양식이 없습니다")
    rows = [[re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S)]
            for tr in re.findall(r"<tr.*?</tr>", text[start:], flags=re.S)]
    first = next((i for i, r in enumerate(rows) if r and r[0] == "전국"), None)
    if first is None:
        raise ValueError("전국 줄이 없습니다")
    if first + 1 < len(rows) and rows[first + 1] and rows[first + 1][0].startswith("전국(제주"):
        first += 1
    return rows[:first + 1]


def number(s: str) -> float:
    return float(s.replace(",", "")) if s else float("nan")


def parse(rows: list[list[str]], kind: str) -> dict:
    """돼지는 탕박·제주 제외 가격(원/kg)과 낙찰 두수, 한우는 전국 가격과 두수. 제주 제외 줄이 비면 전국에서 제주를 빼 계산한다."""
    width = 3 * sum(r[0] != "구분" and r[0] != "가격" for r in [[c] for c in rows[0][1:]])
    at = {(r[0] if len(r) == width + 1 else r[1]): r[-width:] for r in rows[2:] if len(r) > width}
    part = lambda name, i: (number(at[name][3 * i]), number(at[name][3 * i + 2])) if name in at else (float("nan"),) * 2  # noqa: E731
    if kind == "beef":
        price, heads = part("전국", 0)
        return {"price": price, "heads": heads}
    i = rows[0][1:].index("탕박")
    price, heads = part("전국", i)
    jeju, jeju_heads = part("제주축협", i)
    own = next((r for r in rows if r and r[0].startswith("전국(제주")), None)
    if own and own[1]:
        return {"price": number(own[1]), "heads": number(own[3])}
    if heads > jeju_heads > 0 and jeju > 0:
        return {"price": (price * heads - jeju * jeju_heads) / (heads - jeju_heads), "heads": heads - jeju_heads}
    return {"price": price, "heads": heads}


def load(folder: Path, kind: str) -> pd.DataFrame:
    seen = {}
    for f in sorted(folder.glob(f"{kind}*_daily.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            seen[r["date"]] = parse(r["rows"], kind)
    d = pd.DataFrame.from_dict(seen, orient="index")
    d.index = pd.to_datetime(d.index)
    return d[(d.price > 0) & (d.heads > 0)].sort_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["pork", "beef"])
    parser.add_argument("first")
    parser.add_argument("last")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / f"{args.kind}_daily.jsonl"
    done = {json.loads(x)["date"] for x in file.open(encoding="utf-8")} if file.exists() else set()
    with file.open("a", encoding="utf-8") as out:
        for day in pd.bdate_range(args.first, args.last)[::-1]:
            text = str(day.date())
            if text not in done:
                out.write(json.dumps({"date": text, "rows": table(page(args.kind, text))}, ensure_ascii=False) + "\n")
                time.sleep(WAIT)


if __name__ == "__main__":
    main()
