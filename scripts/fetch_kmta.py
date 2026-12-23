"""한국육류유통수출협회 화면에서 돼지고기 재고와 도축 마릿수를 받아 raw/kmta에 csv로 저장한다.

    python scripts/fetch_kmta.py --html <화면을 저장할 폴더> --out data/raw/kmta --from 2026 --to 2026

이미 저장한 화면은 다시 받지 않는다. 서버에 부담을 주지 않게 한 번에 하나씩 천천히 받는다.
국내산 재고는 회원사를 조사해 전체를 추정한 값, 수입 재고는 검역시행장을 조사한 값이다.
자료의 상업적 이용 조건은 협회에 확인하지 않았다. 서비스 화면에 그대로 싣기 전에 확인해야 한다.
"""

from __future__ import annotations

import argparse
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

SITE = "https://www.kmta.or.kr/kr/"
STOCK = {"국내산": ("dom", "info/pork_stock.php"), "수입산": ("imp", "info/pork_stock_income.php")}
SLAUGHTER = "data/stats_slaughter.php"
SAME = {"전지": "앞다리", "후지": "뒷다리"}  # 해마다 이름이 다르다
WAIT = 0.7


def fetch(path: str, file: Path, **query: str) -> None:
    if file.exists():
        return
    body = urllib.parse.urlencode({"page": "1", **query}).encode()
    with urllib.request.urlopen(SITE + path, data=body, timeout=30) as r:
        file.write_bytes(r.read())
    time.sleep(WAIT)


def rows(file: Path) -> list[list[str]]:
    raw = file.read_bytes()
    text = raw.decode("utf-8" if b"utf-8" in raw[:3000].lower() else "cp949", "replace")
    out = []
    for tr in re.findall(r"<tr.*?</tr>", text, flags=re.S):
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S)
        out.append([re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in cells])
    return out


def number(s: str) -> float:
    return float(s.replace(",", ""))


def stock_table(file: Path) -> dict[str, float]:
    """부위별 재고(톤). 같은 화면 아래에 있는 2017년 표는 읽지 않는다. 자료가 없으면 빈 사전."""
    out: dict[str, float] = {}
    started = False
    for r in rows(file):
        if r and r[0] == "부위별":
            if started:
                break
            started = True
        elif started and len(r) == 4 and re.fullmatch(r"[\d,.]+", r[1]):
            out[SAME.get(r[0], r[0])] = number(r[1])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--from", dest="first", type=int, required=True)
    parser.add_argument("--to", dest="last", type=int, required=True)
    args = parser.parse_args()
    args.html.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    stock, slaughter = [], []
    now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None).to_period("M")
    for year in range(args.first, args.last + 1):
        file = args.html / f"sl_{year}.html"
        fetch(SLAUGHTER, file, year=str(year))
        for r in rows(file):
            if len(r) == 10 and re.fullmatch(r"\d\d", r[0]) and number(r[8]) > 0:
                slaughter.append({"month": f"{year}-{r[0]}", "pork": number(r[8]), "hanwoo": number(r[1])})
        for month in range(1, 13):
            if pd.Period(year=year, month=month, freq="M") >= now:
                continue
            for origin, (short, path) in STOCK.items():
                file = args.html / f"{short}_{year}-{month:02d}.html"
                fetch(path, file, year=str(year), month=f"{month:02d}")
                stock += [{"month": f"{year}-{month:02d}", "origin": origin, "part": p, "ton": t}
                          for p, t in stock_table(file).items()]
    pd.DataFrame(stock).to_csv(args.out / "pork_stock.csv", index=False)
    pd.DataFrame(slaughter).to_csv(args.out / "slaughter.csv", index=False)
    print(f"재고 {len(stock)}줄, 도축 {len(slaughter)}달")


if __name__ == "__main__":
    main()
