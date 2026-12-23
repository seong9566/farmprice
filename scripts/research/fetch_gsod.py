"""미국 해양대기청 GSOD에서 사과·배 산지 가까운 한국 관측소의 일별 기온을 받는다(공개 자료, 키 없음).

    python scripts/research/fetch_gsod.py --out data/raw/gsod
"""

from __future__ import annotations

import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

# 47136 안동, 47135 추풍령, 47137 상주, 47131 청주, 47152 울산, 47156 광주, 47119 수원
STATIONS = {"apple": (47136, 47135, 47137), "pear": (47131, 47137, 47152, 47156, 47119)}
URL = "https://noaa-gsod-pds.s3.amazonaws.com/{year}/{station}099999.csv"


def fetch(job: tuple[int, int]) -> pd.DataFrame | None:
    station, year = job
    for attempt in range(4):
        try:
            r = requests.get(URL.format(year=year, station=station), timeout=30)
            break
        except requests.RequestException:
            if attempt == 3:
                raise
    if r.status_code == 404:
        return None  # 그해 자료가 없는 관측소
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), usecols=["DATE", "TEMP", "MIN"])
    d = d[(d.MIN < 200) & (d.TEMP < 200)]  # 9999.9는 빈 값이다
    c = lambda f: ((f - 32) / 1.8).round(1)  # noqa: E731
    return pd.DataFrame({"station": station, "date": d.DATE, "mean": c(d.TEMP), "min": c(d.MIN)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs=2, default=(1980, 2026))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stations = sorted({s for v in STATIONS.values() for s in v})
    jobs = [(s, y) for s in stations for y in range(args.years[0], args.years[1] + 1)]
    with ThreadPoolExecutor(16) as pool:
        parts = [d for d in pool.map(fetch, jobs) if d is not None]
    df = pd.concat(parts, ignore_index=True)
    df = df[pd.to_datetime(df.date).dt.month <= 6]
    df.to_csv(args.out / "korea_spring.csv", index=False)
    print(df.groupby("station").date.agg(["min", "max", "size"]))
    spring = df[df.date.str[5:7].isin(["02", "03", "04"])]
    n = spring.groupby([spring.date.str[:4], "station"]).size().unstack()
    print("2~4월 관측일이 80일보다 적은 해:", {s: list(n.index[n[s].fillna(0) < 80]) for s in n})


if __name__ == "__main__":
    main()
