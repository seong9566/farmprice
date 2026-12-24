"""묶음 W1b: 농진청 산지 관측소의 하루 최저기온으로 냉해 지수를 만들어 사과·배 햇과일 예측을 고치는지 본다(최고 HOLD).

    python scripts/research/r2/frost_orchard.py --data-dir data --out data/processed/research-r2

계획은 00_RESEARCH_PLAN.md의 덧붙임 4~6. raw/agri_weather_fruit/{apple,pear}.csv(농업기상, 2~5월)와
raw/apple_growth/apple_bloom.csv(사과 만개일)가 필요하다.
개화에 필요한 온기는 frost_hourly.py와 같은 값을 쓴다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import frost_hourly as W
import numpy as np
import pandas as pd
from frost_hourly import FROST_CUTS, Frost, common, fr, judge_frost, load_raw, ym, yearly_supply

AREAS = {"apple": ["영주", "의성", "거창", "안동", "청송", "장수", "충주", "문경"], "pear": ["나주", "상주", "천안", "울주"]}
CANDIDATES = {"orchard_limit": "limit", "orchard_margin": "margin", "orchard_stage": "stage", "orchard_down": "margin", "orchard_bloom": "margin"}
FIRST_THREE = list(CANDIDATES)[:3]  # 덧붙임 4의 후보. 나머지 둘(덧붙임 5, 6)은 이 셋을 본 뒤에 세워 따로 판정한다
LEARN_YEARS = 5
BLOOM_CODE, BLOOM_TO = "apple01", 2018  # 만개가 늦은 품종(후지로 짐작). 효과가 처음 생기는 2019년 앞의 만개일만 쓴다


class ShortFrost(Frost):
    """앞선 해가 다섯이면 배운다. 산지 자료가 2011년부터라 1차의 여덟 해를 기다리면 고르는 기간이 없다."""

    def effect(self, year: int) -> float:
        x, y = self.x.loc[:year - 1].align(self.y.loc[:year - 1], join="inner")
        ok, now = x.notna() & y.notna(), self.x.get(year, np.nan)
        if not np.isfinite(now) or ok.sum() < LEARN_YEARS or not (x[ok] @ x[ok]) > 0:
            return 0.0
        return min(0.0, float(x[ok] @ y[ok] / (x[ok] @ x[ok]))) * now


class DownFrost(ShortFrost):
    """덧붙임 5: 냉해가 적었다고 생산량을 올려 잡지 않는다."""

    def effect(self, year: int) -> float:
        return min(0.0, super().effect(year))


def load(path: Path, item: str) -> pd.DataFrame:
    d = pd.read_csv(path / f"{item}.csv", dtype={"stn_Cd": str}, parse_dates=["date"])
    d = d[d.search_area.isin(AREAS[item]) & d.apply(lambda r: r.stn_Name.startswith(r.search_area), axis=1)]
    d = d[d.date.dt.month.between(2, 4) & d.lowst_Artmp.between(-30, 40) & d.temp.between(-30, 40)]
    return d.drop_duplicates(["stn_Cd", "date"]).sort_values("date")


def table(d: pd.DataFrame, item: str, need: float) -> pd.DataFrame:
    """관측소와 해마다의 지수(도·일). 개화 열흘 전부터 15일 뒤까지, 4월 30일까지."""
    rows = []
    for (area, station, year), g in d.groupby(["search_area", "stn_Cd", d.date.dt.year]):
        if len(g) < W.MIN_DAYS:
            continue
        g = g.set_index("date").reindex(pd.date_range(f"{year}-02-01", f"{year}-04-30"))
        warm = W.warmth(g.temp)
        rows.append({"area": area, "station": station, "year": year, **W.index_of(g.lowst_Artmp, warm, need, item)})
    return pd.DataFrame(rows)


def observed_bloom(path: Path) -> pd.Series:
    """시·군과 해마다의 실제 만개일(그해 몇째 날)."""
    d = pd.read_csv(path / "apple_bloom.csv", parse_dates=["flblms_datetm"])
    d = d[d.spciesCode == BLOOM_CODE]
    return d.flblms_datetm.dt.dayofyear.groupby([d.area, d.year]).mean()


def warmth_at_bloom(d: pd.DataFrame, bloom: pd.Series, last: int = BLOOM_TO) -> float:
    """실제 만개일까지 쌓인 온기를 시·군마다 평균하고 다시 평균한다. last년까지의 만개일만 본다."""
    rows = []
    for (area, _, year), g in d.groupby(["search_area", "stn_Cd", d.date.dt.year]):
        if year > last or (area, year) not in bloom.index or len(g) < W.MIN_DAYS:
            continue
        warm = W.warmth(g.set_index("date").temp.reindex(pd.date_range(f"{year}-02-01", f"{year}-04-30")))
        day = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=round(bloom[area, year]) - 1)
        rows.append((area, warm[min(day, warm.index[-1])]))
    return float(pd.DataFrame(rows, columns=["area", "warm"]).groupby("area").warm.mean().mean())


def change(t: pd.DataFrame, name: str) -> pd.Series:
    """관측소마다 앞선 5년과의 차이를 시·군으로, 시·군을 산지 전체로 똑같이 평균한다."""
    return pd.DataFrame({area: W.change(g, name) for area, g in t.groupby("area")}).mean(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    hourly = pd.read_parquet(args.data_dir / "raw/isd/korea_spring_hourly.parquet")
    scores, years, stations, prices_by_year = [], [], [], []
    bloom = observed_bloom(args.data_dir / "raw/apple_growth")
    for item in AREAS:
        weather, need = load(args.data_dir / "raw/agri_weather_fruit", item), W.warmth_needed(hourly, item)
        t = table(weather, item, need)
        names = {n: i for n, i in CANDIDATES.items() if item == "apple" or n != "orchard_bloom"}
        if item == "apple":
            seen = warmth_at_bloom(weather, bloom)
            fitted = table(weather, item, seen)
            both = pd.DataFrame({"actual": bloom, **{k: v.groupby(["area", "year"]).bloom.mean() for k, v in (("fixed", t), ("fitted", fitted))}})
            both.dropna().rename_axis(["area", "year"]).to_csv(args.out / "frost_bloom.csv")
            print(f"개화에 필요한 온기: 고정 날짜 {need:.0f}, 실제 만개일 {seen:.0f}")
        prices, supply = fr.load_prices(args.data_dir, item), fr.load_supply(args.data_dir, item)
        raw = load_raw(args.data_dir, "kosis_area", item)
        stat = yearly_supply(raw[raw.TBL_ID == "DT_1ET0292"])
        plain, method, models = fr.Fruit(prices, supply, item), fr.METHOD[item], {}
        for name, index in names.items():
            m = models[name] = (DownFrost if name == "orchard_down" else ShortFrost)(prices, supply, item, pd.Series(dtype=float), stat.production_t / stat.area_ha)
            m.x = change(fitted if name == "orchard_bloom" else t, index)
        rows = []
        for year in range(common.SELECT[0], common.CONFIRM[1] + 1):
            for month in FROST_CUTS:
                p = plain.predict(year, ym(year, month), (method,))
                rows.append(p.assign(base=p[method], **{n: m.predict(year, ym(year, month), (method,))[method] for n, m in models.items()}))
        df = pd.concat(rows, ignore_index=True)
        df = df[~df.stored].dropna(subset=["actual"])
        s = pd.DataFrame([judge_frost(df.assign(frost=df[c])) | {"candidate": c} for c in names])
        first = s.candidate.isin(FIRST_THREE)
        s["challenger"] = ~first | (s["select"] == s["select"][first].min())
        s["decision"] = np.where(s.passed & s.challenger, "HOLD", "REJECT")
        err = pd.DataFrame({c: common.ape(df[c], df.actual) for c in ("base", *names)}).groupby(df.year.to_numpy()).mean()
        prices_by_year.append(err.rename_axis("year").assign(item=item))
        y = models["orchard_limit"].y
        s["corr"] = [pd.concat([m.x, y], axis=1).dropna().corr().iloc[0, 1] for m in models.values()]
        s["corr_years"] = [len(pd.concat([m.x, y], axis=1).dropna()) for m in models.values()]
        scores.append(s.drop(columns=["december", "december_base", "passed"]).assign(item=item))
        level = t.groupby(["year", "area"])[["limit", "margin", "stage", "bloom"]].mean().groupby("year").mean()
        learned = level.join(pd.DataFrame({"yield_change_pct": (np.exp(y) - 1) * 100}))
        for name, m in models.items():
            learned[f"{name}_effect_pct"] = [(np.exp(m.effect(v)) - 1) * 100 for v in learned.index]
        years.append(learned.assign(item=item))
        stations.append(t.assign(item=item))
    scores = pd.concat(scores)
    scores.to_csv(args.out / "frost_orchard.csv", index=False)
    pd.concat(years).to_csv(args.out / "frost_orchard_years.csv")
    pd.concat(prices_by_year).to_csv(args.out / "frost_orchard_errors.csv")
    pd.concat(stations).to_csv(args.out / "frost_orchard_stations.csv", index=False)
    print(scores.round(2).to_string(), pd.concat(years).round(1).to_string(), sep="\n")


if __name__ == "__main__":
    main()
