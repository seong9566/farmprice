"""미국 해양대기청 ISD에서 사과·배 산지 가까운 한국 관측소의 시간별 봄 기온을 받는다(공개 자료, 키 없음).

    python scripts/research/r2/fetch_isd.py --out data/raw/isd
"""

from __future__ import annotations

import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import requests

# 47136 안동, 47134 예천, 47125 충주, 47157 거창, 47135 추풍령, 47137 상주, 47145 천안, 47119 수원, 47122 오산, 47158 광주, 47152 울산
STATIONS = {"apple": (47136, 47134, 47125, 47157, 47135, 47137), "pear": (47145, 47119, 47122, 47158, 47152, 47137)}
FAR = (47108, 47184, 47159)  # 서울, 제주, 부산. 산지와 먼 곳으로 견주는 데만 쓴다
URL = "https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{station}099999.csv"
GOOD = set("01459")  # 관측소가 통과시킨 값


def parse(text: str, station: int) -> pd.DataFrame:
    """한국 시각의 2~4월 기온(도). 같은 시각이 여럿이면 첫 값만 둔다."""
    d = pd.read_csv(io.StringIO(text), usecols=["DATE", "TMP"], dtype=str).dropna()
    value, flag = d.TMP.str.split(",", expand=True)[[0, 1]].to_numpy().T
    t = pd.DataFrame({"station": station, "time": pd.to_datetime(d.DATE) + pd.Timedelta(hours=9), "temp": pd.to_numeric(value) / 10,
                      "flag": flag})
    t = t[t.flag.isin(GOOD) & t.temp.between(-30, 40) & t.time.dt.month.between(2, 4)]
    return t.drop(columns="flag").drop_duplicates("time").sort_values("time")


def fetch(job: tuple[int, int]) -> pd.DataFrame | None:
    station, year = job
    for attempt in range(4):
        try:
            r = requests.get(URL.format(year=year, station=station), timeout=60)
            break
        except requests.RequestException:
            if attempt == 3:
                raise
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return parse(r.text, station)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs=2, default=(1984, 2026))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stations = sorted({s for v in (*STATIONS.values(), FAR) for s in v})
    jobs = [(s, y) for s in stations for y in range(args.years[0], args.years[1] + 1)]
    with ProcessPoolExecutor(16) as pool:
        parts = [d for d in pool.map(fetch, jobs) if d is not None]
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(args.out / "korea_spring_hourly.parquet", index=False)
    print(df.groupby([df.time.dt.year, "station"]).size().unstack().fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
