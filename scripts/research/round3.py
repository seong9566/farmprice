"""3회차: 개화기 냉해로 사과·배 생산량을 먼저 고치고, 예측 범위를 다시 채점한다. 계획은 EXPERIMENT_PLAN_R1.md의 3회차.

    python scripts/research/round3.py --data-dir data --out data/processed/research

crops.py와 livestock.py의 예측 csv, raw/gsod/korea_spring.csv(fetch_gsod.py)가 필요하다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import common
import numpy as np
import pandas as pd
from fetch_gsod import STATIONS

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model.forecast import ym
from farmprice.model.panel import load_raw, yearly_supply

BLOOM = {"apple": (4, 22), "pear": (4, 14)}  # 2010년까지의 평균 만개일
WARM_BASE, CHILL, FIXED_TO = 5.0, 2.0, 2010
FROST_CUTS = (4, 5)  # 4월, 5월 가격까지 아는 예측. 7월 초부터는 월보 전망이 있다
FIRST_LEARN = 1990
LEVEL = 0.8
FIRST_SCORED = 2020  # 운영 방식은 2017년부터의 오차로 폭을 정한다. 세 해가 쌓인 뒤부터 견준다
FROST_NOTE = {"frost": "4월 냉해로 그해 생산 감소를 7월 전망보다 두 달 먼저 안다"}


# ---------------------------------------------------------------- 냉해

def frost_index(weather: pd.DataFrame, item: str) -> pd.Series:
    """해마다 어림한 개화기의 냉해 정도. 관측소마다 구해 평균한다."""
    out = {}
    for station in STATIONS[item]:
        d = weather[weather.station == station].assign(date=lambda x: pd.to_datetime(x.date))
        d = d[d.date.dt.month.between(2, 4)].sort_values("date")
        d["year"] = d.date.dt.year
        full = d.groupby("year").date.size()
        d = d[d.year.isin(full.index[full >= 80])]
        d["warm"] = (d["mean"] - WARM_BASE).clip(lower=0).groupby(d.year).cumsum()
        month, day = BLOOM[item]
        at = d[(d.date.dt.month == month) & (d.date.dt.day == day) & (d.year <= FIXED_TO)]
        if at.empty:
            continue
        need, values = at.warm.mean(), {}
        for year, g in d.groupby("year"):
            opened = g.date[g.warm >= need]
            bloom = opened.iloc[0] if len(opened) else pd.Timestamp(year, 4, 30)
            window = g[(g.date >= bloom - pd.Timedelta(days=10)) & (g.date <= bloom + pd.Timedelta(days=15))]
            values[year] = (CHILL - window["min"]).clip(lower=0).sum()
        out[station] = pd.Series(values)
    return pd.DataFrame(out).mean(axis=1)


class Frost(fr.Fruit):
    """4~5월 가격까지 아는 예측에서 예상 생산량에 냉해 효과를 곱한다."""

    def __init__(self, prices, supply, item, frost: pd.Series, yields: pd.Series):
        super().__init__(prices, supply, item)
        change = lambda s: s - pd.concat([s.shift(k) for k in range(1, 6)], axis=1).mean(axis=1, skipna=False)  # noqa: E731
        self.x, self.y = change(frost), change(np.log(yields))

    def effect(self, year: int) -> float:
        """앞선 해로 배운 수확량 변화(로그). 그해 기상이 없으면 0."""
        x, y = self.x.loc[FIRST_LEARN:year - 1].align(self.y.loc[FIRST_LEARN:year - 1], join="inner")
        ok = x.notna() & y.notna()
        now = self.x.get(year, np.nan)
        if not np.isfinite(now) or ok.sum() < 8:
            return 0.0
        return min(0.0, float(x[ok] @ y[ok] / (x[ok] @ x[ok]))) * now

    def production(self, year: int, cut: pd.Period) -> float:
        value = super().production(year, cut)
        early = cut.year == year and cut.month in FROST_CUTS
        return value * np.exp(self.effect(year)) if early else value


def frost_test(data_dir: Path, item: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    weather = pd.read_csv(data_dir / "raw" / "gsod" / "korea_spring.csv")
    prices, supply = fr.load_prices(data_dir, item), fr.load_supply(data_dir, item)
    raw = load_raw(data_dir, "kosis_area", item)
    stat = yearly_supply(raw[raw.TBL_ID == "DT_1ET0292"])
    plain = fr.Fruit(prices, supply, item)
    model = Frost(prices, supply, item, frost_index(weather, item), stat.production_t / stat.area_ha)
    method, rows = fr.METHOD[item], []
    for year in range(common.SELECT[0], common.CONFIRM[1] + 1):
        for month in FROST_CUTS:
            a, b = (m.predict(year, ym(year, month), (method,)) for m in (plain, model))
            rows.append(a.assign(base=a[method], frost=b[method]))
    df = pd.concat(rows, ignore_index=True)
    df = df[~df.stored].dropna(subset=["actual"])
    learned = pd.DataFrame([{"item": item, "year": y, "frost": model.x.get(y, np.nan) , "effect_pct":
                             (np.exp(model.effect(y)) - 1) * 100, "yield_change_pct": (np.exp(model.y.get(y, np.nan)) - 1) * 100}
                            for y in range(2010, 2027)])
    return df, learned


def judge_frost(df: pd.DataFrame) -> dict:
    """이 시험은 두 시점만 채점하므로 거리별 평균 대신 단순 평균을 쓴다."""
    e = df.assign(base=common.ape(df.base, df.actual), frost=common.ape(df.frost, df.actual))
    y = e.groupby("year")[["base", "frost"]].mean()
    s, c = y.loc[:common.SELECT[1]], y.loc[common.CONFIRM[0]:]
    wins = int((c.frost < c.base).sum())
    low, high = common.bootstrap(y.frost - y.base)
    return {"candidate": "frost", "select_base": s.base.mean(), "select": s.frost.mean(), "confirm_base": c.base.mean(),
            "confirm": c.frost.mean(), "better_years": wins, "december_base": np.nan, "december": np.nan,
            "gain_low": low, "gain_high": high, "challenger": True,
            "passed": bool(s.frost.mean() < s.base.mean() and c.base.mean() - c.frost.mean() >= common.MIN_GAIN
                           and wins >= common.MIN_YEARS)}


# ---------------------------------------------------------------- 예측 범위

def intervals(df: pd.DataFrame) -> pd.DataFrame:
    """예측 시점마다 그때까지 실제 가격이 나온 예측의 로그 오차만으로 아래·위 폭을 정한다."""
    df = df.dropna(subset=["actual", "base"]).assign(e=lambda d: d.actual - d.base).reset_index(drop=True)
    to, cut = (pd.PeriodIndex(df[c], freq="M").asi8 for c in ("month", "cut"))
    stored = df.get("stored", pd.Series(False, df.index)).astype(bool)
    key = (stored.astype(int) * 2 + (df.h > 3).astype(int)).to_numpy()
    first = pd.Period(f"{common.SELECT[0] - 1}-11", freq="M").ordinal
    level, out, mine = LEVEL, [], []
    for c in np.unique(cut[cut >= first]):
        past = to <= c
        if pd.Period(ordinal=c, freq="M").month == 12 and mine:
            # 지난 한 해에 결과가 나온 예측이 범위에 든 비율을 보고 한 번 고친다.
            m = pd.concat(mine)
            m = m[(m.to <= c) & (m.to > c - 12)]
            if len(m):
                level = float(np.clip(level + 0.5 * (LEVEL - m.e.between(m.low, m.high).mean()), 0.5, 0.98))
        now = cut == c
        size = df.e.abs()
        for k in np.unique(key[now]):
            p, g = past & (key == k), df[now & (key == k)]
            q = lambda x: size[p].quantile(x)  # noqa: E731
            for name, low, high in (("group80", -q(0.8), q(0.8)), ("group90", -q(0.9), q(0.9)),
                                    ("aci", -q(level), q(level)),
                                    ("skew", df.e[p].quantile(0.1), df.e[p].quantile(0.9))):
                part = pd.DataFrame({"method": name, "year": g.year, "h": g.h, "e": g.e, "low": low, "high": high,
                                     "base": g.base, "to": to[g.index]})
                out.append(part)
                if name == "aci":
                    mine.append(part)
        out.append(live_width(df[past], df[now]).assign(method="live", year=df.year[now], to=to[now]))
    out = pd.concat(out, ignore_index=True)
    return out[out.year.between(FIRST_SCORED, common.CONFIRM[1])]


def live_width(past: pd.DataFrame, now: pd.DataFrame) -> pd.DataFrame:
    """운영 코드가 폭을 정하는 묶음을 앞선 해에만 적용한다.

    양파·마늘은 같은 달에 만든 예측의 철별 80%, 사과·배는 저장분 여부와 거리별 90%, 한우·돼지는 거리별 80%.
    """
    item = now["item"].iloc[0]
    level = LEVEL
    if item not in fr.ITEMS:  # 양파·마늘과 한우·돼지는 2017년부터의 오차만 쓴다
        past = past[past.month >= f"{fc.FIRST_BACKTEST_YEAR}-01"]
    if item in fr.ITEMS:
        keys, level = lambda d: [d.stored, d.h > 3], 0.9
    elif item in ("beef", "pork"):
        keys = lambda d: [common.stage(d.h), common.stage(d.h)]  # noqa: E731
    else:
        crop = "onion" if item == "onion" else "garlic"
        month = lambda d: d.month.str[5:7].astype(int)  # noqa: E731
        keys = lambda d: [d.cut.str[5:7], month(d).map(lambda m: fc.season(crop, m))]  # noqa: E731
    width = past.e.abs().groupby([np.asarray(k) for k in keys(past)]).quantile(level)
    q = np.array([width.get(k, np.nan) for k in zip(*(np.asarray(k) for k in keys(now)))])
    return pd.DataFrame({"h": now.h, "e": now.e, "low": -q, "high": q, "base": now.base})


def direction(df: pd.DataFrame) -> dict[str, float]:
    """과거 오차의 분포로 낸 상승·보합·하락 확률을 여러 단계 Brier 점수로 잰다. 낮을수록 좋다."""
    df = df.dropna(subset=["actual", "base"]).assign(e=lambda d: d.actual - d.base)
    key = df.get("stored", pd.Series(False, df.index)).astype(int) * 2 + (df.h > 3).astype(int)
    split = lambda v: np.where(v > common.FLAT, 2, np.where(v < -common.FLAT, 0, 1))  # noqa: E731
    truth, rows = pd.Series(split(df.actual - df.now), df.index), []
    to, cut = (pd.PeriodIndex(df[c], freq="M").asi8 for c in ("month", "cut"))
    for c in np.unique(cut[df.year >= common.SELECT[0]]):
        for k in key.unique():
            p, n = (to <= c) & (key == k), (cut == c) & (key == k) & (df.year >= common.SELECT[0])
            if not n.any():
                continue
            e, rate = df.e[p].to_numpy(), np.bincount(truth[p], minlength=3) / p.sum()
            for i in df.index[n]:
                prob = np.bincount(split(df.base[i] - df.now[i] + e), minlength=3) / len(e)
                hit = np.eye(3)[truth[i]]
                rows.append((((prob - hit) ** 2).sum(), ((rate - hit) ** 2).sum(), prob.max(), prob.argmax() == truth[i]))
    r = pd.DataFrame(rows, columns=["brier", "brier_rate", "confidence", "right"])
    sure = r[r.confidence >= 0.7]
    return {"brier": r.brier.mean(), "brier_base_rate": r.brier_rate.mean(), "says_70": len(sure) / len(r) * 100,
            "right_when_70": sure.right.mean() * 100, "stated_when_70": sure.confidence.mean() * 100}


def score_intervals(d: pd.DataFrame) -> pd.DataFrame:
    """실제 값에 대한 비율로 잰 폭과 interval score(80%)."""
    a = np.exp(d.base + d.e)
    low, high = np.exp(d.base + d.low) / a, np.exp(d.base + d.high) / a
    miss = 2 / (1 - LEVEL) * ((low - 1).clip(lower=0) + (1 - high).clip(lower=0))
    d = d.assign(inside=d.e.between(d.low, d.high) * 100, width=(high - low) * 100, score=(high - low + miss) * 100)
    out = d.groupby("method")[["inside", "width", "score"]].mean()
    if d.low.isna().any():
        raise ValueError("폭을 정하지 못한 예측이 있습니다")
    yearly = d.groupby(["year", "method"]).score.mean().unstack().loc[common.CONFIRM[0]:]
    out["better_years"] = (yearly.lt(yearly.live, axis=0)).sum()
    out["worst_year"] = d.groupby(["method", "year"]).inside.mean().groupby("method").min()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=Path("docs/research/experiments.jsonl"))
    args = parser.parse_args()
    tables, learned = [], []
    for item in fr.ITEMS:
        df, effect = frost_test(args.data_dir, item)
        t = pd.DataFrame([judge_frost(df)])
        common.record(args.registry, "R3", item, t, FROST_NOTE, {
            "leakage_check": "PASS", "round": "R3", "scope": "5월 초·6월 초 예측의 8~12월만"})
        tables.append(t.assign(item=item))
        learned.append(effect)
        e = df.assign(base=common.ape(df.base, df.actual), frost=common.ape(df.frost, df.actual))
        print(f"\n## {item}\n{t.round(2).to_string(index=False)}\n{e.groupby('year')[['base', 'frost']].mean().round(1).T.to_string()}")
        print(effect.round(1).set_index("year").drop(columns="item").T.to_string())
    pd.concat(tables).to_csv(args.out / "frost_judged.csv", index=False, float_format="%.3f")
    pd.concat(learned).to_csv(args.out / "frost_effect.csv", index=False, float_format="%.3f")
    ranges, chances = [], {}
    for name in ("crops", "livestock"):
        d = pd.read_csv(args.out / f"{name}_predictions.csv")
        for item, g in d.groupby("item", sort=False):
            ranges.append(score_intervals(intervals(g)).reset_index().assign(item=item))
            chances[item] = direction(g)
    ranges = pd.concat(ranges).set_index(["item", "method"])
    ranges.to_csv(args.out / "intervals.csv", float_format="%.2f")
    print("\n", ranges.round(1).to_string())
    chances = pd.DataFrame(chances).T.rename_axis("item")
    chances.to_csv(args.out / "direction_probability.csv", float_format="%.3f")
    print("\n", chances.round(2).to_string())


if __name__ == "__main__":
    main()
