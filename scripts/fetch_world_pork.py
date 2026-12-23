"""미국·유럽 돼지 도매가격을 월별로 받는다. 키가 필요 없다.

    python scripts/fetch_world_pork.py --out data/raw/world_pork_price

us_month.csv: 국제통화기금(IMF) 돼지 가격(센트/파운드, 1992~), 미국 연방준비은행 FRED에서 받는다.
eu_month.csv: 유럽연합 집행위원회 E등급 도체 가격(유로/100kg)의 주별 EU 평균을 달로 묶은 값.
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import pandas as pd
import requests

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
EU = "https://api.tech.ec.europa.eu/agrifood/api/pigmeat/prices"
SPAN = 8  # 요청을 잇따라 보내면 429로 막혀 여러 해를 한 번에 받는다
PAUSE = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-year", type=int, default=2004)
    parser.add_argument("--last-year", type=int, default=pd.Timestamp.now().year)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    r = requests.get(FRED, params={"id": "PPORKUSDM"}, timeout=90)
    r.raise_for_status()
    us = pd.read_csv(io.StringIO(r.text))
    us = pd.DataFrame({"month": us.observation_date.str[:7], "price": us.PPORKUSDM})
    us.to_csv(args.out / "us_month.csv", index=False)
    rows = []
    for year in range(args.first_year, args.last_year + 1, SPAN):
        params = {"memberStateCodes": "EU", "pigClasses": "E", "beginDate": f"01/01/{year}",
                  "endDate": f"31/12/{min(year + SPAN - 1, args.last_year)}"}
        r = requests.get(EU, params=params, timeout=90)
        r.raise_for_status()
        rows += r.json()
        time.sleep(PAUSE)
    eu = pd.DataFrame(rows).drop_duplicates("beginDate")
    middle = pd.to_datetime(eu.beginDate, format="%d/%m/%Y") + pd.Timedelta(days=3)  # 주의 가운데 날이 든 달로 본다
    price = eu.price.str.replace("[€,]", "", regex=True).astype(float)
    eu = price.groupby(middle.dt.strftime("%Y-%m").rename("month")).mean().round(3).reset_index()
    eu.to_csv(args.out / "eu_month.csv", index=False)
    print(len(us), us.month.iloc[-1], len(eu), eu.month.iloc[0], eu.month.iloc[-1])


if __name__ == "__main__":
    main()
