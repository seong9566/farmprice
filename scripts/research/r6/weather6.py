"""R6-WX 자료: 산지 관측소 일자료를 잇고 생육 단계별 기상 변수를 만든다. 가격은 쓰지 않는다.

    python scripts/research/r6/weather6.py fetch --ext <받을 폴더>                       # NOAA S3의 GSOD, GHCNh(공개, 키 없음)
    python scripts/research/r6/weather6.py build --data-dir data --ext <받은 폴더> --out out/r6

이탈(z)은 같은 관측소의 앞선 10년(최소 5년)과만 견주고, 산지 비중은 그해 앞의 5년 생산량으로 정한다. known_at은 단계가 끝난 다음 날이다.
GSOD 강수는 2022년부터 결측을 0으로 적어 쓰지 않는다. 2022~2025년은 GHCNh의 한 시간 강수로 잇고, 2026년 강수는 기상청 지점만 쓴다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

GSOD = "https://noaa-gsod-pds.s3.amazonaws.com/{year}/47{station}099999.csv"
GHCNH = "https://noaa-ghcnh-pds.s3.amazonaws.com/hourly/access/by-year/{year}/parquet/GHCNh_{code}_{year}.parquet"
STATIONS = (119, 129, 131, 135, 136, 137, 143, 146, 152, 156, 165, 168, 184, 189, 192)
FIRST, RAIN_TO = 1995, 2021
# 시도 → 관측소. 261 해남, 262 고흥, 278 의성, 285 합천, 288 밀양은 기상청 ASOS(2010~), 나머지는 NOAA
JEONNAM = ("전라남도", "광주광역시", "전남광주통합특별시")
GYEONGBUK, GYEONGNAM = ("경상북도", "대구광역시"), ("경상남도", "부산광역시", "울산광역시")
CHUNGNAM = ("충청남도", "대전광역시", "세종특별자치시")
REGION = {
    "onion": {JEONNAM: (165, 261, 168), GYEONGNAM: (285, 288, 192), GYEONGBUK: (278, 136), ("전북특별자치도",): (146,), CHUNGNAM: (129,), ("제주특별자치도",): (189, 184)},
    "garlic": {JEONNAM: (262, 261, 168), GYEONGNAM: (285, 288, 192), GYEONGBUK: (278, 136), CHUNGNAM: (129,), ("제주특별자치도",): (189, 184)},
    "apple": {GYEONGBUK: (136, 137, 278), ("충청북도",): (131, 135), GYEONGNAM: (285, 135), ("전북특별자치도",): (146,), CHUNGNAM: (129,)},
    "pear": {JEONNAM: (156, 165), CHUNGNAM: (129, 131), ("경기도",): (119,), GYEONGBUK: (137, 143), GYEONGNAM: (152, 192), ("전북특별자치도",): (146,)}}
ORCHARD = {"apple": ["영주", "의성", "거창", "안동", "청송", "장수", "충주", "문경"], "pear": ["나주", "상주", "천안", "울주"]}
CROP = [  # 이름, 시작(해 차이, 월, 일), 끝, 계산, 단수에 미치는 방향(농학 지식, 0은 모름)
    ("sow_temp", (-1, 8, 25), (-1, 9, 30), ("mean", "mean"), 0), ("sow_rain", (-1, 8, 25), (-1, 9, 30), ("rain", "sum"), 0),
    ("plant_temp", (-1, 10, 15), (-1, 11, 30), ("mean", "mean"), 0), ("plant_rain", (-1, 10, 15), (-1, 11, 30), ("rain", "sum"), 0),
    ("winter_tmin", (-1, 12, 1), (0, 2, 28), ("min", "mean"), 1), ("winter_cold_days", (-1, 12, 1), (0, 2, 28), ("min", "below", -8), -1),
    ("grow_gdd", (0, 3, 1), (0, 4, 30), ("mean", "above", 5), 0), ("bulb_tmax", (0, 4, 20), (0, 5, 31), ("max", "mean"), -1),
    ("bulb_hot_days", (0, 4, 20), (0, 5, 31), ("max", "days", 28), -1), ("bulb_rain", (0, 4, 20), (0, 5, 31), ("rain", "sum"), 0),
    ("bulb_sun", (0, 4, 20), (0, 5, 31), ("sun", "sum"), 1), ("harvest_rain", (0, 6, 1), (0, 6, 20), ("rain", "days", 30), -1),
    ("odd_run", (0, 3, 1), (0, 5, 31), ("mean", "odd_run"), -1)]
FRUIT = [
    ("mar_warm", (0, 3, 1), (0, 3, 31), ("mean", "mean"), -1), ("bloom_frost", (0, 4, 1), (0, 4, 30), ("min", "below", 3), -1),
    ("set_temp", (0, 5, 1), (0, 5, 31), ("mean", "mean"), 1), ("swell_rain", (0, 6, 15), (0, 8, 15), ("rain", "sum"), -1),
    ("swell_sun", (0, 6, 15), (0, 8, 15), ("sun", "sum"), 1), ("hot_days", (0, 7, 1), (0, 8, 31), ("max", "days", 33), -1),
    ("harvest_rain", (0, 8, 25), (0, 10, 10), ("rain", "days", 50), -1), ("grow_gdd", (0, 4, 1), (0, 8, 31), ("mean", "above", 5), 0),
    ("odd_run", (0, 4, 1), (0, 8, 31), ("mean", "odd_run"), -1)]
STAGES = {"onion": CROP, "garlic": CROP, "apple": FRUIT, "pear": FRUIT}


def download(url: str, to: Path) -> bool:
    import requests

    if to.exists():
        return True
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        return False
    r.raise_for_status()
    to.parent.mkdir(parents=True, exist_ok=True)
    to.write_bytes(r.content)
    return True


def fetch(ext: Path, last: int) -> None:
    jobs = [(GSOD.format(year=y, station=s), ext / f"gsod/{s}_{y}.csv") for s in STATIONS for y in range(FIRST, last + 1)]
    jobs += [(GHCNH.format(year=y, code=c), ext / f"ghcnh/{s}_{y}_{c}.parquet") for s in STATIONS for y in range(2020, last + 1) for c in (f"KSM00047{s}", f"KSU047{s}-1")]
    with ThreadPoolExecutor(12) as pool:
        print("받은 파일", sum(pool.map(lambda j: download(*j), jobs)), "/", len(jobs))


def noaa(ext: Path) -> pd.DataFrame:
    """GSOD(1995~2025-08)와 GHCNh(2020~2026)를 하루 단위로. 온도는 도, 강수는 mm."""
    parts = []
    for f in sorted((ext / "gsod").glob("*.csv")):
        d = pd.read_csv(f, usecols=["DATE", "TEMP", "MAX", "MIN", "PRCP"])
        c = {k: (d[k].where(d[k] < 900) - 32) / 1.8 for k in ("TEMP", "MAX", "MIN")}
        parts.append(pd.DataFrame({"station": int(f.stem[:3]), "date": pd.to_datetime(d.DATE), "mean": c["TEMP"], "max": c["MAX"], "min": c["MIN"],
                                   "rain": (d.PRCP.where(d.PRCP < 99) * 25.4).where(d.DATE.str[:4].astype(int) <= RAIN_TO)}))
    old = pd.concat(parts, ignore_index=True).set_index(["station", "date"])
    parts = []
    for f in sorted((ext / "ghcnh").glob("*.parquet")):
        station, year = (int(x) for x in f.stem.split("_")[:2])
        if station not in STATIONS:
            continue
        d = pd.read_parquet(f, columns=["DATE", "temperature", "precipitation"]).apply(lambda s: s if s.name == "DATE" else pd.to_numeric(s, errors="coerce"))
        day = (pd.to_datetime(d.DATE) + pd.Timedelta(hours=9)).dt.normalize()  # 한국 날짜
        g = d.assign(temperature=d.temperature.where(d.temperature.between(-30, 42))).groupby(day)
        good = RAIN_TO < year < 2026  # 2026년 파일은 보고 간격이 뒤섞여 기상청 값의 1.6~2.2배로 나온다(check_rain)
        rain = g.precipitation.sum() if good else g.temperature.mean() * np.nan
        enough = g.temperature.count() >= 7
        parts.append(pd.DataFrame({"mean": g.temperature.mean().where(enough), "max": g.temperature.max().where(enough), "min": g.temperature.min().where(enough),
                                   "rain": rain.fillna(0) if good else rain}).rename_axis("date").assign(station=station).reset_index())
    new = pd.concat(parts).groupby(["station", "date"]).first()
    return old.combine_first(new).assign(sun=np.nan)


def asos(data_dir: Path) -> pd.DataFrame:
    d = pd.concat(pd.read_json(f, lines=True) for i in ("onion", "garlic") for f in sorted((data_dir / f"raw/asos/{i}").glob("*.jsonl")))
    n = {k: pd.to_numeric(d[c], errors="coerce") for k, c in (("mean", "avgTa"), ("max", "maxTa"), ("min", "minTa"), ("rain", "sumRn"), ("sun", "sumSsHr"))}
    n["rain"] = n["rain"].fillna(0)
    return pd.DataFrame({"station": d.stnId.astype(int), "date": pd.to_datetime(d.tm), **n}).groupby(["station", "date"]).first()


def daily(data_dir: Path, ext: Path, use: tuple[str, ...] = ("asos", "noaa")) -> pd.DataFrame:
    """관측소 × 날짜. 두 자료가 겹치면 기상청 값을 쓴다."""
    parts = [f for name, f in (("asos", lambda: asos(data_dir)), ("noaa", lambda: noaa(ext))) if name in use]
    d = parts[0]()
    for p in parts[1:]:
        d = d.combine_first(p())
    return d.reset_index().sort_values(["station", "date"])


def longest(on: np.ndarray) -> int:
    best = run = 0
    for x in on:
        run = run + 1 if x else 0
        best = max(best, run)
    return best


def summary(s: pd.Series, how: tuple) -> float:
    if how[1] in ("mean", "sum"):
        return float(getattr(s, how[1])())
    if how[1] == "above":
        return float((s - how[2]).clip(lower=0).sum())
    if how[1] == "below":
        return float((how[2] - s).clip(lower=0).sum())
    return float((s >= how[2]).sum())


def stage_values(one: pd.DataFrame, stages: list, years: range) -> pd.DataFrame:
    """관측소 하나의 해 × 변수 값과, 앞선 10년에 견준 이탈."""
    rows = {}
    for name, a, b, how, _ in stages:
        col, got, windows = one[how[0]], {}, {}
        for y in years:
            span = pd.date_range(pd.Timestamp(y + a[0], a[1], a[2]), pd.Timestamp(y + b[0], b[1], b[2]))
            s = col.reindex(span)
            if s.notna().mean() >= 0.8:
                windows[y] = s.to_numpy()
                got[y] = summary(s, how) * (len(s) / s.notna().sum() if how[1] != "mean" else 1) if how[1] != "odd_run" else np.nan
        if how[1] == "odd_run":  # 앞선 10년 같은 날의 평균에서 1.5 표준편차 넘게 벗어난 날이 이어진 가장 긴 날수
            for y, w in windows.items():
                past = [windows[k] for k in range(y - 10, y) if k in windows]
                if len(past) >= 5:
                    gap = pd.Series(w - np.nanmean(past, axis=0)).rolling(3, min_periods=1).mean()
                    got[y] = longest((gap.abs() > 1.5 * np.nanstd(np.array(past) - np.nanmean(past, axis=0)) / np.sqrt(2)).to_numpy())
        rows[name] = pd.Series(got, dtype=float)
    v = pd.DataFrame(rows).reindex(list(years))
    past = v.shift(1).rolling(10, min_periods=5)
    return pd.concat({"value": v, "normal": past.mean(), "z": ((v - past.mean()) / past.std().clip(lower=past.mean().abs() * 0.05 + 0.1)).clip(-3, 3)}, axis=1)


def shares(data_dir: Path, item: str) -> pd.DataFrame:
    """해 × 산지의 생산 비중. 그해 앞 5년의 생산량만 쓴다."""
    d = pd.concat(pd.read_json(f, lines=True, dtype=str) for f in (data_dir / f"raw/kosis_area/{item}").glob("*.jsonl"))
    d = d[d.ITM_NM.str.endswith(":생산량")]
    p = d.assign(v=pd.to_numeric(d.DT, errors="coerce"), y=d.PRD_DE.astype(int)).pivot_table(index="y", columns="C1_NM", values="v", aggfunc="first").fillna(0)
    r = pd.DataFrame({k[0]: p[[c for c in k if c in p]].sum(axis=1) for k in REGION[item]})
    r = r.reindex(range(r.index.min(), r.index.max() + 2)).shift(1).rolling(5, min_periods=1).mean()
    return r.div(r.sum(axis=1), axis=0).assign(covered=r.sum(axis=1) / p.get("전국").reindex(r.index).shift(1).rolling(5, min_periods=1).mean())


def orchard_frost(data_dir: Path, item: str) -> pd.DataFrame:
    """농진청 농업기상(산지 안 관측소, 2011~)의 4월 영하 정도. 시·군 똑같은 무게."""
    d = pd.read_csv(data_dir / f"raw/agri_weather_fruit/{item}.csv", dtype={"stn_Cd": str}, parse_dates=["date"])
    d = d[d.search_area.isin(ORCHARD[item]) & (d.date.dt.month == 4) & d.lowst_Artmp.between(-30, 40)]
    g = d.assign(f=(-d.lowst_Artmp).clip(lower=0)).groupby(["search_area", "stn_Cd", d.date.dt.year]).f.agg(["sum", "size"])
    v = g["sum"].where(g["size"] >= 24).unstack()
    past = v.T.shift(1).rolling(5, min_periods=2)
    z = ((v.T - past.mean()) / (past.std().clip(lower=2))).clip(-3, 3).T
    mean = lambda x: x.groupby("search_area").mean().mean()
    return pd.DataFrame({"value": mean(v), "normal": mean(past.mean().T), "z": mean(z)})


def features(data_dir: Path, ext: Path, use: tuple[str, ...] = ("asos", "noaa"), day: pd.DataFrame | None = None) -> pd.DataFrame:
    """한 줄 = 품목 × 수확한 해 × 변수."""
    day = daily(data_dir, ext, use) if day is None else day
    by, years, out = {s: g.set_index("date") for s, g in day.groupby("station")}, range(FIRST + 1, day.date.max().year + 1), []
    cache: dict = {}
    for item, regions in REGION.items():
        kind, w = STAGES[item], shares(data_dir, item)
        parts = {}
        for names, stations in regions.items():
            got = []
            for s in stations:
                if s in by:
                    key = (s, id(kind))
                    cache.setdefault(key, None)
                    if cache[key] is None:
                        cache[key] = stage_values(by[s], kind, years)
                    got.append(cache[key])
            if got:
                parts[names[0]] = sum(g.fillna(0) for g in got) / sum(g.notna().astype(float) for g in got).replace(0, np.nan)
        for name, _, b, how, sign in kind:
            row = {}
            for col in ("value", "normal", "z"):
                x = pd.DataFrame({r: p[col, name] for r, p in parts.items()})
                k = w.reindex(x.index)[list(x)].where(x.notna())
                row[col] = (x * k).sum(axis=1, min_count=1) / k.sum(axis=1).replace(0, np.nan)
                row["weight_seen"] = k.sum(axis=1)
            end = [pd.Timestamp(y + b[0], b[1], b[2]) for y in x.index]
            out.append(pd.DataFrame({"item": item, "crop_year": x.index, "feature": name, "stage_end": end, "known_at": [e + pd.Timedelta(days=1) for e in end],
                                     "sign": sign, "unit": how[0] + ":" + ",".join(map(str, how[1:])), **row}))
        if item in ORCHARD and "agri" in use:
            f = orchard_frost(data_dir, item)
            out.append(pd.DataFrame({"item": item, "crop_year": f.index, "feature": "orchard_frost", "stage_end": [pd.Timestamp(y, 4, 30) for y in f.index],
                                     "known_at": [pd.Timestamp(y, 5, 1) for y in f.index], "sign": -1, "unit": "min:below,0", "value": f.value, "normal": f.normal, "z": f.z,
                                     "weight_seen": np.nan}))
    d = pd.concat(out, ignore_index=True)
    return d[d.known_at <= day.date.max() + pd.Timedelta(days=1)].dropna(subset=["value"]).reset_index(drop=True)


def check_rain(data_dir: Path, ext: Path) -> pd.DataFrame:
    """두 자료가 겹치는 목포·서귀포에서 NOAA와 기상청을 견준다."""
    a, b = asos(data_dir), noaa(ext)
    m = a.join(b, rsuffix="_noaa", how="inner").reset_index()
    rows = []
    for (s, y), g in m.groupby(["station", m.date.dt.year]):
        month = g.groupby(g.date.dt.month)[["rain", "rain_noaa"]].sum(min_count=1)
        seen = g.rain_noaa.notna().sum() > 30
        rows.append({"station": s, "year": y, "days": len(g), "mean_gap": (g["mean_noaa"] - g["mean"]).abs().mean(), "min_gap": (g["min_noaa"] - g["min"]).abs().mean(),
                     "rain": g.rain.sum(), "rain_noaa": g.rain_noaa.sum(min_count=1), **({"daily_corr": g.rain.corr(g.rain_noaa), "monthly_corr": month.rain.corr(month.rain_noaa)} if seen else {})})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fetch", "build"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ext", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "fetch":
        return fetch(args.ext, pd.Timestamp.now(tz="Asia/Seoul").year)
    d = features(args.data_dir, args.ext, ("asos", "noaa", "agri"))
    d.to_csv(args.out / "weather_features.csv", float_format="%.4f", index=False)
    pd.concat([shares(args.data_dir, i).loc[[2015, 2026]].assign(item=i) for i in REGION]).round(3).to_csv(args.out / "weather_shares.csv")
    check_rain(args.data_dir, args.ext).round(3).to_csv(args.out / "weather_check.csv", index=False)


if __name__ == "__main__":
    main()
