"""R3-NOW, R3-MIX: 달 평균을 맞히는 예측에서 운영 값(월중 갱신 포함), 일별 모델, 둘의 결합을 견준다.

    python scripts/research/r3/monthly_mix.py --data-dir data --out data/processed/research-r3   # 약 3분(운영 표가 있을 때)

계획은 docs/research/round3/RESEARCH_PLAN_R3.md. 정답은 일별 도매가(5대 도시 평균)의 달 평균이다.
일별 모델은 2차 묶음 A와 같은 특징·같은 설정으로 달 평균을 맞히게 다시 배운다(해마다 1월 1일, 정답이 나온 것만).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r2"))
sys.path.insert(0, str(Path(__file__).parent))
import daily as D  # noqa: E402
import judge3 as J3  # noqa: E402
import operational as O  # noqa: E402
import short_term as S  # noqa: E402

from farmprice.model import weekly  # noqa: E402

TARGETS = {"current_month": 0, "next_calendar_month": 1, "month_2": 2, "month_3": 3}
DAYS = {"current_month": 30, "next_calendar_month": 30, "month_2": 60, "month_3": 90}  # 정답이 다 나오기까지의 날 수(독립 구간을 세는 데 씀)
MIX_H = {"current_month": 0.75, "next_calendar_month": 0.5, "month_2": 0.25, "month_3": 0.25}  # 일별 모델의 무게(미리 고정)
FIRST = 2013
MIN_DAYS = 10


def monthly(price: pd.Series) -> pd.Series:
    """달 평균(원 가격의 평균을 로그로). 조사일이 10일 못 되는 달과 아직 끝나지 않은 달은 뺀다."""
    level, month = np.exp(price), price.index.to_period("M")
    m = np.log(level.groupby(month).mean())[level.groupby(month).size() >= MIN_DAYS]
    return m[m.index < month[-1]]


def target_end(day: pd.DatetimeIndex, target: str) -> pd.DatetimeIndex:
    if target in TARGETS:
        return (day.to_period("M") + TARGETS[target]).to_timestamp(how="end").normalize()
    return _target_end(day, target)


_target_end = D.target_end
D.target_end = target_end  # short_term.learnable이 달 목표의 끝을 알게 한다


def usual(price: pd.Series, m: pd.Series, k: int, years: int = 5) -> np.ndarray:
    """앞선 다섯 해 같은 날에서 k달 뒤 달 평균까지 오른 정도의 평균. 목표 달이 한 해 전에 끝나 모두 이미 아는 값이다."""
    day, smooth = price.index, price.rolling("5D").mean()
    a = []
    for j in range(1, years + 1):
        ref = day - pd.DateOffset(years=j)
        a.append(m.reindex(ref.to_period("M") + k).to_numpy() - D.at_or_before(smooth, ref, 7))
    a = np.array(a)
    count = np.isfinite(a).sum(axis=0)
    return np.where(count < 3, np.nan, np.nansum(a, axis=0) / np.maximum(count, 1))


def frame(d: pd.DataFrame, item: str, target: str) -> pd.DataFrame:
    m, k = monthly(d.price), TARGETS[target]
    x = D.price_features(d)
    x["usual"] = usual(d.price, m, k)
    x["season_sin"], x["season_cos"] = (f(2 * np.pi * x.index.dayofyear / 365.25) for f in (np.sin, np.cos))
    return x.assign(item=item, now=d.price, y=m.reindex(d.index.to_period("M") + k).to_numpy() - d.price)


def month_to_date(price: pd.Series) -> pd.DataFrame:
    """그날까지의 가격으로 이번 달 평균을 어림한다. ma7은 최근 7일 평균, mtd는 지나간 날의 합에 남은 평일을 ma7로 채운 평균."""
    level, day = np.exp(price), price.index
    month = day.to_period("M")
    ma7 = level.rolling("7D").mean()
    past, seen = level.groupby(month).cumsum(), level.groupby(month).cumcount() + 1
    left = np.array([np.busday_count((d + pd.Timedelta(days=1)).date(), (d.to_period("M") + 1).to_timestamp().date()) for d in day])
    return pd.DataFrame({"ma7": np.log(ma7), "mtd": np.log((past + left * ma7) / (seen + left))}, index=day)


def refresh_days(day: pd.DatetimeIndex) -> np.ndarray:
    """8·15·22·28일 뒤 첫 조사일."""
    s = pd.Series(np.arange(len(day)), index=day)
    month = day.to_period("M")
    first = {s[(month == m) & (day.day >= on)].min() for m in month.unique() for on in weekly.DAYS}
    return np.isin(np.arange(len(day)), [f for f in first if f == f])


def shrunk_weight(g: pd.DataFrame, target: str) -> np.ndarray:
    """해마다 1월 1일에 그때까지 정답이 나온 예측의 오차 제곱으로 일별 모델의 무게를 정하고 0.5 쪽으로 절반 당긴다."""
    w = np.full(len(g), 0.5)
    end = target_end(pd.DatetimeIndex(g.date), target)
    for year in sorted(g.date.dt.year.unique()):
        past = g[(end < pd.Timestamp(year, 1, 1)) & g.actual.notna() & g.oper.notna()]
        if len(past) >= 100:
            a, b = (((past[c] - past.actual) ** 2).mean() for c in ("oper", "blend"))
            w[(g.date.dt.year == year).to_numpy()] = 0.5 * (a / (a + b)) + 0.25
    return w


def build(data_dir: Path, out: Path) -> pd.DataFrame:
    cache = out / "operational_table.parquet"
    table = pd.read_parquet(cache) if cache.exists() else O.table(data_dir)
    if not cache.exists():
        table.to_parquet(cache)
    days = {i: D.load(data_dir, i) for i in D.SERIES}
    parts = []
    for target, k in TARGETS.items():
        p = S.run_target({i: frame(d, i, target) for i, d in days.items()}, target, first=FIRST)
        for item, g in p.groupby("item", sort=False):
            day = pd.DatetimeIndex(g.date)
            o = O.by_date(table, item, k, day)
            g = g.assign(oper=o.oper.to_numpy(), shown=o.shown.to_numpy(), on=o.on.to_numpy(), goal=(day.to_period("M") + k).astype(str),
                         refresh=refresh_days(day))
            g["mix50"] = (g.oper + g.blend) / 2
            g["mix_h"] = MIX_H[target] * g.blend + (1 - MIX_H[target]) * g.oper
            w = shrunk_weight(g, target)
            g["mix_shrunk"] = w * g.blend + (1 - w) * g.oper
            if k == 0:
                g = g.join(month_to_date(days[item].price), on="date")
            parts.append(g)
    return pd.concat(parts, ignore_index=True)


def score(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, extra = [], []
    for (item, target), g in p.groupby(["item", "target"], sort=False):
        g = g[g.oper.notna() & g.actual.notna()]
        mix = ["mix50", "mix_shrunk", "mix_h", "blend", "last", "season"]
        sets = [("R3-MIX", mix, "mix50", "last")]
        if target == "current_month":
            sets.append(("R3-NOW", ["mtd", "ma7", "last"], "mtd", None))
        for bundle, methods, primary, floor in sets:
            for scope, part in (("refresh_shown", g[g.refresh & g.shown]), ("refresh_all", g[g.refresh]), ("every_day", g[g.shown])):
                e = J3.evaluate(part, DAYS[target], methods, "oper", primary if scope == "refresh_shown" else None, floor=floor)
                if not e.empty:
                    rows.append(e.assign(bundle=bundle, item=item, target=target, scope=scope))
            part = g[g.refresh & g.shown]
            for m in methods:
                extra.append({"bundle": bundle, "item": item, "target": target, "method": m,
                              **J3.confirmed_elsewhere(part, m, "oper", (2013, 2016))})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(extra)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    p = build(args.data_dir, args.out)
    p.to_parquet(args.out / "monthly_mix.parquet", index=False)
    judged, unseen = score(p)
    judged.round(4).to_csv(args.out / "monthly_mix_judge.csv", index=False)
    unseen.round(4).to_csv(args.out / "monthly_mix_unseen.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["bundle", "item", "target", "method", "n", "windows", "select_base", "select", "confirm_base", "confirm", "relative_gain",
            "better_years", "ci_high", "dm_p", "floor_mape", "decision"]
    print(judged[judged.scope == "refresh_shown"][show].round(3).to_string())
    print(unseen[unseen.method.isin(["mix50", "mtd"])].round(3).to_string())


if __name__ == "__main__":
    main()
