"""한국은행 ECOS에서 품목별 생산자물가지수(월)를 받는다. 공개 sample 키라 한 번에 10개월씩 받는다.

    python scripts/research/fetch_ppi.py --out data/raw/ppi
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

CODES = {"garlic": "10112115AA", "onion": "10112117AA", "apple": "10112201AA", "pear": "10112202AA",
         "beef": "10121201AA", "pork": "10121202AA"}
URL = "https://ecos.bok.or.kr/api/StatisticSearch/sample/json/kr/{a}/{b}/404Y016/M/{y}01/{y}12/{code}"


def fetch(job: tuple[str, int, int]) -> list[tuple[str, float]]:
    code, year, first = job
    for attempt in range(5):
        try:
            r = requests.get(URL.format(a=first, b=first + 9, y=year, code=code), timeout=15).json()
            return [(x["TIME"], float(x["DATA_VALUE"])) for x in r.get("StatisticSearch", {}).get("row", [])]
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs=2, default=(1980, 2026))
    parser.add_argument("--items", nargs="*", default=list(CODES))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for item in args.items:
        jobs = [(CODES[item], y, a) for y in range(args.years[0], args.years[1] + 1) for a in (1, 11)]
        with ThreadPoolExecutor(4) as pool:
            rows = sorted(x for part in pool.map(fetch, jobs) for x in part)
        df = pd.DataFrame(rows, columns=["month", "index"]).drop_duplicates("month")
        months = pd.PeriodIndex(df.month, freq="M")
        if len(df) != (months[-1] - months[0]).n + 1:
            raise SystemExit(f"{item}: 빠진 달이 있습니다")
        df.to_csv(args.out / f"{item}.csv", index=False)
        print(item, months[0], months[-1], len(df))


if __name__ == "__main__":
    main()
