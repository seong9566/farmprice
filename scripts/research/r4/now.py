"""R4-NOW: 당월 평균과 아직 관측되지 않은 남은 날의 예측.

    python scripts/research/r4/now.py --data-dir data --out data/processed/research-r4   # 약 1분

정답은 공식 월평균(official.py)이다. 계획은 docs/research/round4/RESEARCH_PLAN_R4.md의 R4-NOW.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "r2"), str(Path(__file__).parents[1] / "r3")]
import judge4 as J  # noqa: E402
import official as O  # noqa: E402
import oper4  # noqa: E402
from monthly_mix import refresh_days  # noqa: E402
from short_term import ridge_fit  # noqa: E402

from farmprice.model.panel import load_raw  # noqa: E402

FIRST = 2013
REST = ("last", "ma3", "ma7", "ma14", "ewm", "dow", "trend", "season", "state", "ridge")
FEATURES = ["ma3", "ma7", "ma14", "trend", "usual", "chg7", "chg30", "vs_normal", "share_left"]
SWITCH = 18  # M5b: 이 날까지는 last, 뒤에는 mtd7
PARTS = {"1~10일": (1, 10), "11~18일": (11, 18), "19~25일": (19, 25), "26~31일": (26, 31)}


def smooth(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty(len(x))
    level = x[0]
    for i, v in enumerate(x):
        level += alpha * (v - level)
        out[i] = level
    return out


def moves(s: pd.Series) -> pd.DataFrame:
    """그날까지의 가격으로 만든, '남은 날 평균 ÷ 가장 최근 가격'(로그)의 여러 어림과 특징. s는 원/kg."""
    x, day = np.log(s), s.index
    out = pd.DataFrame(index=day)
    out["last"] = 0.0
    for n in (3, 7, 14):  # 3은 조사일 3번, 7·14는 날짜
        out[f"ma{n}"] = np.log(s.rolling(3).mean() if n == 3 else s.rolling(f"{n}D").mean()) - x
    out["ewm"] = x.ewm(halflife=3).mean() - x
    ago = lambda k: x.reindex(day - pd.Timedelta(days=k), method="ffill", tolerance=pd.Timedelta(days=7)).to_numpy()  # noqa: E731
    out["chg7"], out["chg30"] = x - ago(7), x - ago(30)
    left = np.array([O.days_left(d) for d in day])
    out["trend"] = 0.5 * (x - ago(14)) / 10 * (left + 1) / 2  # 조사일 하루의 기울기 × 남은 날의 가운데 × 0.5
    rest = O.month_state(s).rest
    done = np.log(rest) - x
    past = [done.reindex(day - pd.DateOffset(years=k), method="ffill", tolerance=pd.Timedelta(days=7)).to_numpy() for k in range(1, 6)]
    with np.errstate(invalid="ignore"):
        a = np.array(past)
        few = np.isfinite(a).sum(axis=0) < 3
        out["usual"] = np.where(few, 0.0, np.nansum(a, axis=0) / np.maximum(np.isfinite(a).sum(axis=0), 1))
        level = np.array([x.rolling("15D").mean().reindex(day - pd.DateOffset(years=k) + pd.Timedelta(days=7), method="ffill",
                                                          tolerance=pd.Timedelta(days=10)).to_numpy() for k in range(1, 6)])
        out["vs_normal"] = x - np.where(np.isfinite(level).sum(axis=0) < 3, np.nan,
                                        np.nansum(level, axis=0) / np.maximum(np.isfinite(level).sum(axis=0), 1))
    out["season"] = out.usual / 2
    out["share_left"] = left / 21
    # 요일 효과: 지난 2년 동안 요일마다 앞뒤 없이 '전 조사일보다 오른 정도'의 평균을 남은 요일에 쌓는다
    step = x.diff()
    effect = pd.DataFrame({w: step.where(day.dayofweek == w).rolling("730D", min_periods=30).mean() for w in range(5)}).ffill().fillna(0)
    effect = effect.sub(effect.mean(axis=1), axis=0)
    out["dow"] = [np.mean(np.cumsum([row[(d.dayofweek + 1 + j) % 5 if d.dayofweek < 5 else j % 5] for j in range(max(n, 1))])) if n else 0.0
                  for d, n, row in zip(day, left, effect.to_numpy())]
    out["rest"], out["y"] = rest, done
    return out.replace([np.inf, -np.inf], np.nan)


def learned(m: pd.DataFrame, x: np.ndarray, first: int = FIRST, last: int | None = None) -> pd.DataFrame:
    """해마다 1월 1일에 끝난 달까지로 배우는 두 방법: 릿지와, 과거 오차가 가장 작은 무게로 다듬은 국소 수준(state)."""
    year = m.index.year
    grid = {a: smooth(x, a) - x for a in (0.2, 0.35, 0.5, 0.7, 0.85, 1.0)}
    out = pd.DataFrame({"ridge": np.nan, "state": np.nan}, index=m.index)
    for y in range(first, (last or year.max()) + 1):
        know, now = (year < y) & m.y.notna().to_numpy(), year == y
        if know.sum() < 200 or not now.any():
            continue
        out.loc[now, "ridge"] = ridge_fit(m.loc[know, FEATURES].to_numpy(float), m.y[know].to_numpy())(m.loc[now, FEATURES].to_numpy(float))
        best = min(grid, key=lambda a: np.abs(grid[a][know] - m.y[know]).mean())
        out.loc[now, "state"] = grid[best][now]
    return out


class Month:
    """공식 집계 그대로의 당월 어림: 품종마다 (본 가격의 합 + 남은 날 × 최근 가격 × 움직임) ÷ 날 수, 그 뒤 품종 평균."""

    def __init__(self, data_dir: Path, item: str):
        raw = load_raw(data_dir, "region_price", item)
        self.item, self.kinds = item, {}
        for m in range(1, 13):
            group = O.group_of(item, m)
            if group not in self.kinds:
                table = {v: O.index_of(c) for v in O.varieties(item, m) if len(c := O.daily_by_city(raw, (v,))) and c.shape[1] == 5}
                self.kinds[group] = pd.DataFrame(table).sort_index()

    def estimate(self, day: pd.Timestamp, group: str, left: int, moves: np.ndarray) -> np.ndarray:
        """moves는 방법마다 '남은 날 평균 ÷ 최근 가격'(로그). 방법마다 로그 월평균을 돌려준다."""
        t = self.kinds[group]
        t = t.loc[day.to_period("M").start_time:day]
        if self.item == "garlic" and t.get("깐마늘(국산)", pd.Series(dtype=float)).notna().any():
            t = t[["깐마늘(국산)"]]
        recent = t.index[-3:]
        parts = []
        for v in t:
            p = t[v].dropna()
            if p.empty:
                continue
            rest = left if p.index[-1] in recent else 0  # 최근 세 조사일에 없으면 그달 조사가 끝난 품종으로 본다
            parts.append((p.sum() + rest * p.iloc[-1] * np.exp(moves)) / (len(p) + rest))
        return np.log(np.mean(parts, axis=0)) if parts else np.full(len(moves), np.nan)


def inverse_error(d: pd.DataFrame, names: list[str]) -> np.ndarray:
    """M5: 앞선 해들의 같은 관측 비율 구간에서 잰 절대 오차의 역수 제곱으로 무게를 준다."""
    bucket = np.minimum((d.ratio * 5).astype(int), 4)
    err = np.column_stack([J.ape(d[n], d.actual) for n in names])
    w = np.full(err.shape, 1 / len(names))
    year = d.date.dt.year.to_numpy()
    known = np.isfinite(err).all(axis=1)
    for y in np.unique(year):
        for b in range(5):
            past, now = known & (year < y) & (bucket == b), (year == y) & (bucket == b)
            if past.sum() >= 60 and now.any():
                inv = 1 / np.maximum(err[past].mean(axis=0), 1e-6) ** 2
                w[now] = inv / inv.sum()
    return (d[names].to_numpy() * w).sum(axis=1)


def build(data_dir: Path, table: pd.DataFrame) -> pd.DataFrame:
    truth, parts = O.official(data_dir), []
    for item in O.ITEMS:
        month_of, oper = Month(data_dir, item), []
        for group, s in O.series(data_dir, item).items():
            m = moves(s)
            m = m.join(learned(m, np.log(s).to_numpy()))
            state = O.month_state(s)
            use = np.array([O.group_of(item, d.month) == group for d in s.index]) & (s.index.year >= FIRST)
            rows = m[use].copy()
            est = np.array([month_of.estimate(d, group, int(n), r) for d, n, r in
                            zip(rows.index, state.left[use], rows[list(REST)].to_numpy(float))])
            for j, name in enumerate(REST):
                rows[f"m_{name}"] = est[:, j]
                rows[f"r_{name}"] = np.log(s[use]) + rows[name]
            rows["now"], rows["seen"], rows["left"], rows["after"] = np.log(s[use]), state.seen[use], state.left[use], state.after[use]
            parts.append(rows.assign(item=item, group=group, date=rows.index).drop(columns=[*REST, "y"], errors="ignore"))
    d = pd.concat(parts, ignore_index=True).sort_values(["item", "date"], ignore_index=True)
    out = []
    for item, g in d.groupby("item", sort=False):
        day = pd.DatetimeIndex(g.date)
        o = oper4.by_date(table, item, 0, day)
        g = g.assign(oper=o.oper.to_numpy(), on=o.on.to_numpy(), goal=day.to_period("M").astype(str), refresh=refresh_days(day),
                     actual=truth[item].reindex(day.to_period("M")).to_numpy(), actual_rest=np.log(g.rest))
        out.append(g)
    d = pd.concat(out, ignore_index=True)
    d["ratio"] = d.seen / (d.seen + d.left)
    d = d.rename(columns={"m_ma7": "mtd7", "m_ridge": "now_ridge"})
    d["linear"] = d.ratio * d.mtd7 + (1 - d.ratio) * d.now
    d["square"] = d.ratio**2 * d.mtd7 + (1 - d.ratio**2) * d.now
    d["switch18"] = np.where(d.date.dt.day <= SWITCH, d.now, d.mtd7)
    ok = d[["oper", "now", "mtd7", "m_last"]].notna().all(axis=1)
    d["inverse"] = np.nan
    for _, g in d[ok].groupby("item"):
        d.loc[g.index, "inverse"] = inverse_error(g, ["now", "mtd7", "m_last"])
    return d


METHODS = ["now_ridge", "mtd7", "m_last", "m_ma3", "m_ma14", "m_ewm", "m_dow", "m_trend", "m_season", "m_state", "linear", "square",
           "inverse", "switch18", "now"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "oper4.parquet"
    if not cache.exists():
        oper4.table(args.data_dir).to_parquet(cache)
    d = build(args.data_dir, pd.read_parquet(cache))
    d.to_parquet(args.out / "now.parquet", index=False)
    judged, rest, phase = [], [], []
    for item, g in d.groupby("item", sort=False):
        for scope, part in (("refresh", g[g.refresh]), ("every_day", g)):
            j = J.judge(part, METHODS, ["oper", "mtd7"], "now_ridge" if scope == "refresh" else None, 30)
            judged.append(j.assign(item=item, scope=scope))
            r = part[(part.after > 0) & (part.left > 0)].drop(columns=["actual"]).rename(columns={"actual_rest": "actual"})
            j = J.judge(r, [f"r_{m}" for m in REST if m != "last"], ["r_last"], None, 30)
            rest.append(j.assign(item=item, scope=scope))
        con = g[g.date.dt.year.between(*J.CONFIRM) & g.actual.notna() & g.oper.notna() & g.mtd7.notna()]
        for name, (a, b) in PARTS.items():
            q = con[con.date.dt.day.between(a, b)]
            left = q[(q.after > 0)]
            phase.append({"item": item, "part": name, "n": len(q), **{m: J.ape(q[m], q.actual).mean() for m in ("oper", *METHODS)},
                          **{f"rest_{m}": J.ape(left[f"r_{m}"], left.actual_rest).mean() for m in REST}})
    judged, rest, phase = pd.concat(judged), pd.concat(rest), pd.DataFrame(phase)
    judged.round(4).to_csv(args.out / "now_judge.csv", index=False)
    rest.round(4).to_csv(args.out / "now_rest_judge.csv", index=False)
    phase.round(3).to_csv(args.out / "now_phase.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    show = ["item", "method", "base", "n", "select_base", "select", "confirm_base", "confirm", "relative_gain", "better_years", "ci_high", "dm_p",
            "unseen_base", "unseen", "decision", "why"]
    print(judged[(judged.scope == "refresh")][show].round(3).to_string())
    print(rest[rest.scope == "refresh"][show].round(3).to_string())
    print(phase.round(2).T.to_string())


if __name__ == "__main__":
    main()
