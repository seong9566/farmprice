"""R4-SHORT, R4-SPACE: 다음 달·두 달·석 달 평균(공식 월평균)과 7일·30일 예측.

    python scripts/research/r4/short.py --data-dir data --out data/processed/research-r4   # 약 4분. now.py가 만든 oper4.parquet을 쓴다

계획은 docs/research/round4/RESEARCH_PLAN_R4.md. 해마다 1월 1일에, 그때까지 정답이 나온 자료로만 다시 배운다.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "r2"), str(Path(__file__).parents[1] / "r3")]
import daily as D  # noqa: E402
import judge4 as J  # noqa: E402
import monthly_mix as M  # noqa: E402  (달 목표의 끝을 D.target_end에 더한다)
import official as O  # noqa: E402
import oper4  # noqa: E402
import short_term as S  # noqa: E402
from scipy.optimize import nnls  # noqa: E402

FIRST = 2013
MONTHS = {"next_calendar_month": 1, "month_2": 2, "month_3": 3}
DAILY = ("d7", "d30", "avg7", "avg30")
EXTRA = ("d1", "d3", "d14")  # 기간별 표에만 쓴다. 통과할 수 없다(계획 덧붙임 1)
SPAN = {"next_calendar_month": 30, "month_2": 60, "month_3": 90, "d7": 7, "d30": 30, "avg7": 7, "avg30": 30, "d1": 1, "d3": 3, "d14": 14}
SPACE = ("d7", "d30", "next_calendar_month")
WEEKS = 12


def daily(data_dir: Path, item: str) -> pd.DataFrame:
    """2차와 같은 칸이지만 price가 공식 집계(도시 산술 평균)다."""
    d = D.load(data_dir, item)
    return d.assign(price=np.log(O.series(data_dir, item)[O.group_of(item, 1)]).reindex(d.index)).dropna(subset=["price"])


def frame(d: pd.DataFrame, city: pd.DataFrame, truth: pd.Series, item: str, target: str) -> pd.DataFrame:
    x = D.price_features(d)
    day, month = d.index, d.index.to_period("M")
    if target in MONTHS:
        k = MONTHS[target]
        main = truth[[O.group_of(item, m.month) == O.group_of(item, 1) for m in truth.index]]
        goal = main.reindex(month + k).to_numpy()
        x["usual"] = M.usual(d.price, main, k)
        past = np.array([main.reindex(month + k - 12 * j).to_numpy() for j in range(1, 6)])
    else:
        goal = D.targets(d.price)[target].to_numpy()
        x["usual"] = D.usual_move(d.price, target)
        past = np.array([D.at_or_before(d.price.rolling("15D").mean(), day + pd.Timedelta(days=SPAN[target]) - pd.DateOffset(years=j)) for j in range(1, 6)])
    with np.errstate(invalid="ignore"):
        x["goal_normal"] = np.where(np.isfinite(past).sum(axis=0) < 3, np.nan, np.nansum(past, axis=0) / np.maximum(np.isfinite(past).sum(axis=0), 1))
    x["season_sin"], x["season_cos"] = (f(2 * np.pi * day.dayofyear / 365.25) for f in (np.sin, np.cos))
    smooth = d.price.rolling("7D").mean()
    ago = [D.at_or_before(smooth, day - pd.Timedelta(days=7 * j)) for j in range(WEEKS + 1)]
    for j in range(WEEKS):
        x[f"w{j}"] = ago[j] - ago[j + 1]
    lag = np.arange(WEEKS) / WEEKS
    for p in range(3):  # Almon 2차: 무게가 시차의 2차식이 되도록 묶은 세 특징
        x[f"almon{p}"] = np.nansum([x[f"w{j}"] * lag[j] ** p for j in range(WEEKS)], axis=0)
    c = city.reindex(day)
    for i, name in enumerate(c):
        x[f"gap{i}"] = c[name] - c.mean(axis=1)
        x[f"c7_{i}"] = c[name] - D.at_or_before(c[name].dropna(), day - pd.Timedelta(days=7))
        x[f"c14_{i}"] = c[name] - D.at_or_before(c[name].dropna(), day - pd.Timedelta(days=14))
    # 이번 달과 목표 달의 조사 품종이 주 품종일 때만 견준다
    return x.assign(item=item, now=d.price, y=goal - d.price)


CITY = [f"{a}{i}" for a in ("gap", "c7_", "c14_") for i in range(5)]
SAME = [*S.FEATURES, "now", "goal_normal", "oper_gap"]  # 목표 변수 A~E가 함께 쓰는 특징


def yearly_ridge(f: pd.DataFrame, target: str, cols: list[str], y: np.ndarray) -> np.ndarray:
    out = np.full(len(f), np.nan)
    for year in range(FIRST, f.index.year.max() + 1):
        know, test = S.learnable(f.index, y, target, pd.Timestamp(year, 1, 1)), f.index.year == year
        if know.sum() >= 200 and test.any():
            out[test] = S.ridge_fit(f.loc[know, cols].to_numpy(float), y[know])(f.loc[test, cols].to_numpy(float))
    return out


def stack(g: pd.DataFrame, names: list[str], target: str) -> tuple[np.ndarray, list[dict]]:
    """앞선 해의 표본 밖 예측으로 배운 0 이상·합 1 무게를 같은 무게 쪽으로 절반 당긴다."""
    equal, pred, log = np.full(len(names), 1 / len(names)), g[names].to_numpy(), []
    out, end, year = pred @ equal, D.target_end(pd.DatetimeIndex(g.date), target), g.date.dt.year.to_numpy()
    ok = np.isfinite(pred).all(axis=1) & g.actual.notna().to_numpy()
    for y in np.unique(year):
        past = ok & (end < pd.Timestamp(y, 1, 1))
        w = equal
        if past.sum() >= 300:
            a, b = pred[past] - g.now.to_numpy()[past, None], (g.actual - g.now).to_numpy()[past]
            big = 1e3  # 합이 1이라는 조건
            w, _ = nnls(np.vstack([a, np.full(len(names), big)]), np.append(b, big))
            w = 0.5 * w / w.sum() + 0.5 * equal
        out[year == y] = pred[year == y] @ w
        log.append({"year": int(y), **dict(zip(names, w.round(3)))})
    return out, log


def run(job: tuple[Path, Path, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir, out, target = job
    truth, table = O.official(data_dir), pd.read_parquet(out / "oper4.parquet")
    days = {i: daily(data_dir, i) for i in O.ITEMS}
    frames = {i: frame(d, O.cities(data_dir, i), truth[i], i, target) for i, d in days.items()}
    p = S.run_target(frames, target, first=FIRST)
    parts, weights = [], []
    for item, g in p.groupby("item", sort=False):
        g, f = g.set_index("date", drop=False), frames[item]
        day = pd.DatetimeIndex(g.date)
        if target in MONTHS:
            o = oper4.by_date(table, item, MONTHS[target], f.index)
            f = f.assign(oper_gap=(o.oper.where(o.shown.astype(bool)) - f.now).to_numpy())
        else:
            f = f.assign(oper_gap=0.0)
        g["oper"] = (f.now + f.oper_gap).reindex(day) if target in MONTHS else np.nan
        y, now = f.y.to_numpy(), f.now.to_numpy()
        gap = f.oper_gap.fillna(0).to_numpy()
        usual, normal = f.usual.fillna(0).to_numpy(), f.goal_normal.fillna(f.now).to_numpy()
        shift = {"A_level": -now, "B_change": 0 * now, "C_vs_normal": normal - now, "D_deseason": usual, "E_oper_error": gap}
        for name, base in shift.items():
            if name != "E_oper_error" or target in MONTHS:
                g[name] = pd.Series(now + base + yearly_ridge(f, target, SAME, y - base), f.index).reindex(day)
        g["midas"] = pd.Series(now + yearly_ridge(f, target, ["almon0", "almon1", "almon2", "usual", "vs_normal"], y), f.index).reindex(day)
        g["umidas"] = pd.Series(now + yearly_ridge(f, target, [f"w{j}" for j in range(WEEKS)] + ["usual", "vs_normal"], y), f.index).reindex(day)
        if target in SPACE:
            g["city_ridge"] = pd.Series(now + yearly_ridge(f, target, [*S.FEATURES, *CITY], y), f.index).reindex(day)
        # 블록은 목표 달이다(계획 2절). 일 단위 대상은 목표일이 든 달을 쓴다
        g["goal"] = ((day.to_period("M") + MONTHS[target]) if target in MONTHS else (day + pd.Timedelta(days=SPAN[target])).to_period("M")).astype(str)
        g["refresh"] = M.refresh_days(day)
        names = [*(["oper"] if target in MONTHS else []), "last", "ridge", "lgbm", "season_half"]
        if target in MONTHS:
            g["mix50"] = (g.oper + g.blend) / 2
        g["equal"] = g[names].mean(axis=1, skipna=False)
        g["stack"], log = stack(g, names, target)
        weights += [{"item": item, "target": target, **w} for w in log]
        parts.append(g.reset_index(drop=True))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(weights)


def score(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    skip = {"item", "target", "date", "now", "actual", "goal", "refresh", "oper", "last"}
    for (item, target), g in d.groupby(["item", "target"], sort=False):
        monthly = target in MONTHS
        methods = [c for c in d if c not in skip and g[c].notna().any()]
        bases = ["oper", "last"] if monthly else ["last"]
        for scope, part in (("refresh", g[g.refresh]), ("every_day", g)):
            judged = scope == ("refresh" if monthly else "every_day") and target not in EXTRA
            rows.append(J.judge(part, methods, bases, "stack" if judged else None, SPAN[target]).assign(item=item, target=target, scope=scope, bundle="R4-SHORT"))
        if target in SPACE:
            rows.append(J.judge(g[g.refresh] if monthly else g, ["city_ridge"], ["last", "ridge"], "city_ridge", SPAN[target]
                                ).assign(item=item, target=target, scope="space", bundle="R4-SPACE"))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(run, [(args.data_dir, args.out, t) for t in SPAN]))
    d = pd.concat([p for p, _ in parts], ignore_index=True)
    d.to_parquet(args.out / "short.parquet", index=False)
    pd.concat([w for _, w in parts]).to_csv(args.out / "short_weights.csv", index=False)
    score(d).round(4).to_csv(args.out / "short_judge.csv", index=False)


if __name__ == "__main__":
    main()
