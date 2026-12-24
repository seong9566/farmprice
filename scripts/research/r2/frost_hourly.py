"""묶음 W1: 산지 가까운 관측소의 시간별 기온으로 만든 냉해 지수가 사과·배 햇과일 예측을 고치는지 채점한다.

    python scripts/research/r2/frost_hourly.py --data-dir data --out data/processed/research-r2

계획은 00_RESEARCH_PLAN.md의 덧붙임 3. raw/isd(fetch_isd.py)가 필요하다. 배우는 법과 판정은 1차 round3.py의 냉해와 같다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fetch_isd import FAR, STATIONS

sys.path.insert(0, str(Path(__file__).parents[1]))

import common  # noqa: E402
from round3 import BLOOM, FIRST_LEARN, FIXED_TO, FROST_CUTS, WARM_BASE, Frost, judge_frost  # noqa: E402

from farmprice.model import fruit as fr  # noqa: E402
from farmprice.model.forecast import ym  # noqa: E402
from farmprice.model.panel import load_raw, yearly_supply  # noqa: E402

LIMIT = {"apple": -2.2, "pear": -1.7}  # 농식품부 2026-04-07 보도자료
MARGIN = 2.0
# 미시간주립대 표에서 꽃눈의 10%가 죽는 온도(섭씨). 앞은 개화에 필요한 온기를 채운 비율
STAGE = {"apple": ((0.0, -7.8), (0.5, -5.0), (0.7, -2.8), (0.85, -2.2), (1.0, -2.2)),
         "pear": ((0.0, -6.7), (0.5, -4.4), (0.7, -3.6), (0.85, -2.8), (1.0, -2.2))}
CANDIDATES = ["limit", "margin", "stage"]
MIN_STATION_YEARS, MIN_DAYS, MIN_OBS = 10, 80, 6


def hourly(d: pd.DataFrame) -> pd.Series:
    """한 관측소 한 해의 2~4월을 한 시간 간격으로 잇는다. 관측이 여섯 시간 넘게 비면 비워 둔다."""
    s = d.set_index("time").temp
    s = s.groupby(s.index.floor("h")).mean()
    year = s.index[0].year
    return s.reindex(pd.date_range(f"{year}-02-01", f"{year}-04-30 23:00", freq="h")).interpolate(limit=6, limit_area="inside")


def usable(d: pd.DataFrame) -> bool:
    return (d.groupby(d.time.dt.date).size() >= MIN_OBS).sum() >= MIN_DAYS


def warmth(s: pd.Series) -> pd.Series:
    """2월 1일부터 더한 온기. 빈 날은 앞뒤 날로 잇는다."""
    day = s.resample("D").mean().interpolate(limit_direction="both")
    return (day - WARM_BASE).clip(lower=0).cumsum()


def limits(item: str, share: np.ndarray) -> np.ndarray:
    at, value = np.array(STAGE[item]).T
    return value[np.searchsorted(at, share, side="right") - 1]


def warmth_needed(weather: pd.DataFrame, item: str) -> float:
    """개화에 필요한 온기. 오래된 산지 관측소들이 2010년까지 평균 만개일에 쌓은 값의 평균."""
    month, day = BLOOM[item]
    d = weather[weather.station.isin(STATIONS[item]) & (weather.time.dt.year <= FIXED_TO)]
    known = pd.Series({k: warmth(hourly(g))[pd.Timestamp(k[1], month, day)]
                       for k, g in d.groupby(["station", d.time.dt.year]) if usable(g)}).groupby(level=0).agg(["mean", "size"])
    return known["mean"][known["size"] >= MIN_STATION_YEARS].mean()


def index_of(s: pd.Series, warm: pd.Series, need: float, item: str) -> dict[str, float]:
    """개화 열흘 전부터 15일 뒤까지, 선 아래로 내려간 깊이의 합(도·시간)."""
    opened = warm.index[warm >= need]
    bloom = opened[0] if len(opened) else warm.index[-1]
    w = s[bloom - pd.Timedelta(days=10): bloom + pd.Timedelta(days=16) - pd.Timedelta(hours=1)]
    line = limits(item, warm.reindex(w.index.floor("D")).to_numpy() / need)
    below = lambda x: float((x - w).clip(lower=0).sum())  # noqa: E731
    return {"limit": below(LIMIT[item]), "margin": below(LIMIT[item] + MARGIN), "stage": below(line), "bloom": bloom.dayofyear}


def frost_table(weather: pd.DataFrame, item: str, stations: tuple[int, ...], need: float) -> pd.DataFrame:
    """관측소와 해마다의 지수."""
    rows = []
    for (station, year), g in weather[weather.station.isin(stations)].groupby(["station", weather.time.dt.year]):
        if usable(g):
            s = hourly(g)
            rows.append({"station": station, "year": year, **index_of(s, warmth(s), need, item)})
    return pd.DataFrame(rows)


def change(table: pd.DataFrame, name: str) -> pd.Series:
    """관측소마다 앞선 5년(3년 이상 있을 때)과의 차이를 구해 평균한다."""
    wide = table.pivot(index="year", columns="station", values=name)
    wide = wide.reindex(range(wide.index.min(), wide.index.max() + 1))
    return (wide - wide.shift(1).rolling(5, min_periods=3).mean()).mean(axis=1)


def run(data_dir: Path, item: str, weather: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    prices, supply = fr.load_prices(data_dir, item), fr.load_supply(data_dir, item)
    raw = load_raw(data_dir, "kosis_area", item)
    stat = yearly_supply(raw[raw.TBL_ID == "DT_1ET0292"])
    yields = stat.production_t / stat.area_ha
    need = warmth_needed(weather, item)
    plain, near = fr.Fruit(prices, supply, item), frost_table(weather, item, STATIONS[item], need)
    models = {}
    for name in CANDIDATES:
        m = models[name] = Frost(prices, supply, item, pd.Series(dtype=float), yields)
        m.x = change(near, name)
    method, rows = fr.METHOD[item], []
    for year in range(common.SELECT[0], common.CONFIRM[1] + 1):
        for month in FROST_CUTS:
            p = plain.predict(year, ym(year, month), (method,))
            rows.append(p.assign(base=p[method], **{n: m.predict(year, ym(year, month), (method,))[method] for n, m in models.items()}))
    df = pd.concat(rows, ignore_index=True)
    df = df[~df.stored].dropna(subset=["actual"]).assign(item=item)
    far = frost_table(weather, item, FAR, need)
    y = models["limit"].y
    learned, links = pd.DataFrame({"yield_change_pct": (np.exp(y) - 1) * 100}), []
    for name, m in models.items():
        learned[name] = m.x
        learned[f"{name}_effect_pct"] = [(np.exp(m.effect(year)) - 1) * 100 for year in learned.index]
        for where, x in (("산지", m.x), ("먼 곳", change(far, name))):
            xy = pd.concat([x, y], axis=1, keys=["x", "y"]).loc[FIRST_LEARN:].dropna()
            links.append({"item": item, "index": name, "stations": where, "years": len(xy), "corr": xy.x.corr(xy.y, method="pearson"),
                          "rank_corr": xy.x.corr(xy.y, method="spearman")})
    return df, learned.loc[FIRST_LEARN:].assign(item=item), links


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weather = pd.read_parquet(args.data_dir / "raw/isd/korea_spring_hourly.parquet")
    scores, years, links = [], [], []
    for item in STATIONS:
        df, learned, link = run(args.data_dir, item, weather)
        t = pd.DataFrame([judge_frost(df.assign(frost=df[c])) | {"candidate": c} for c in CANDIDATES])
        t["challenger"] = t["select"] == t["select"].min()
        t["decision"] = np.where(t.passed & t.challenger, "PASS", "REJECT")
        scores.append(t.drop(columns=["december", "december_base", "passed"]).assign(item=item))
        years.append(learned)
        links += link
    scores, links = pd.concat(scores), pd.DataFrame(links)
    scores.to_csv(args.out / "frost_hourly.csv", index=False)
    pd.concat(years).rename_axis("year").to_csv(args.out / "frost_years.csv")
    links.to_csv(args.out / "frost_links.csv", index=False)
    print(scores.round(2).to_string(), links.round(2).to_string(), sep="\n")


if __name__ == "__main__":
    main()
