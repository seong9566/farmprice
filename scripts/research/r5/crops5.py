"""R5-DYN·FRUIT·BULB: 양파·통마늘·깐마늘·사과·배의 당월 일별 가격으로 월 예측을 고친다.

    python scripts/research/r5/crops5.py --data-dir data --r4 <4차 결과> --out out/r5   # 약 1분

기준일은 8·15·22·28일까지 나온 마지막 조사일이다. oper0은 지난달까지의 월 가격으로 만든 예측, oper_live는 그 기준일에 화면에
나온 예측(양파·깐마늘·사과는 최근 7일 가격을 이미 반영, 통마늘·배는 oper0과 같음)이다. 보정은 oper0에 해 같은 충격을 두 번 넣지 않는다.
일부러 두 번 넣은 double_05도 함께 재 둔다. 품종이 바뀌는 달도 예측한다.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r4"), str(HERE.parent / "r3"), str(HERE.parent / "r2")]
import dyn_ls as L  # noqa: E402
import now as N  # noqa: E402
import official as O  # noqa: E402

from farmprice.model import forecast as fc  # noqa: E402
from farmprice.model import fruit as fr  # noqa: E402
from farmprice.model import weekly  # noqa: E402
from farmprice.model.panel import build_panel  # noqa: E402

NAME = {"onion": "onion", "garlic": "clove", "apple": "apple", "pear": "pear"}
FIRST = pd.Period("2012-12", freq="M")
AHEAD = 12


def origins(data_dir: Path, item: str) -> pd.DataFrame:
    month_of, rows = N.Month(data_dir, item), []
    series = O.series(data_dir, item)
    end = max(s.index[-1] for s in series.values())
    for month in pd.period_range(FIRST, end, freq="M"):
        group = O.group_of(item, month.month)
        s = series[group]
        for on in weekly.DAYS:
            day = month.to_timestamp() + pd.Timedelta(days=on - 1)
            g = s[(s.index >= month.to_timestamp()) & (s.index <= day)]
            if g.empty or day > end:
                continue
            left = O.days_left(day)
            past = s[s.index <= day]
            # 최근 일곱 날 안에 조사가 없으면 그달 조사가 끝난 것으로 보고 남은 날을 채우지 않는다(사과 10월 홍로)
            fill = left if (day - g.index[-1]).days < 7 else 0
            rows.append({"month": month, "on": on, "date": g.index[-1], "group": group, "seen": len(g), "share": len(g) / (len(g) + fill),
                         "last": np.log(g.iloc[-1]), "ma3": np.log(past.iloc[-3:].mean()),
                         "ma7": np.log(past[past.index > day - pd.Timedelta(days=7)].mean() if fill else g.iloc[-3:].mean()),
                         "ma14": np.log(past[past.index > day - pd.Timedelta(days=14)].mean() if len(past[past.index > day - pd.Timedelta(days=14)]) else g.mean()),
                         "mtd": np.log(g.mean()), "mtd_w": np.log(g.mean()),
                         "whole": float(month_of.estimate(g.index[-1], group, fill, np.zeros(1))[0])})
    return pd.DataFrame(rows)


def reanchor(data_dir: Path, item: str, o: pd.DataFrame) -> dict:
    """(기준 달, 기준일, 목표 달)마다 당월 어림(whole)을 마지막 확정 월로 넣고 운영 식을 다시 돌린 값."""
    out = {}
    if item in fr.ITEMS:
        f = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
        f.settled = True
        method = fr.METHOD[item]
    else:
        model = fc.CropModel(build_panel(data_dir, weather=False), item, "wholesale")
    for r in o.itertuples():
        cut = r.month - 1
        for year in {(r.month + 1).year, r.month.year}:
            try:
                if item in fr.ITEMS:
                    p = fr.restart(f, year, cut, r.whole, (method,))
                    v = p[method]
                else:
                    p = model.predict(year, cut)
                    v = fc.keep_near(p, fc.restart(p, item, cut, r.whole), r.whole)
            except (ValueError, KeyError, IndexError):
                continue
            out |= {(r.month, r.on, m, year): x for m, x in zip(p.month, v)}
    return out


def one(job: tuple) -> pd.DataFrame:
    data_dir, r4, item = job
    truth, o = O.official(data_dir)[item], origins(data_dir, item)
    o = L.pace(o, o.month.map(truth))
    base = pd.read_parquet(r4 / "base_monthly.parquet")
    base = base[base.series == NAME[item]]
    base = base.assign(cut=pd.PeriodIndex(base.cut, freq="M"), month=pd.PeriodIndex(base.month, freq="M")).set_index(["cut", "month"])
    live = pd.read_parquet(r4 / "oper4.parquet")
    live = live[live["item"] == item]
    live = live.assign(month=pd.PeriodIndex(live.month.astype(str), freq="M")).set_index(["month", "on", "k"]).oper
    short = pd.read_parquet(r4 / "short.parquet", columns=["item", "target", "date", "stack", "mix50", "ridge", "lgbm", "blend", "season_half"])
    short = {t: g.set_index("date") for t, g in short[short["item"] == item].groupby("target")}
    again, parts = reanchor(data_dir, item, o), []
    for k in range(1, AHEAD + 1):
        t = o.assign(k=k, goal=o.month + k)
        at = pd.MultiIndex.from_arrays([t.month - 1, t.goal])
        t["oper"], t["normal"] = base.oper.reindex(at).to_numpy(), base.normal.reindex(at).to_numpy()
        t["oper_now"] = base.oper.reindex(pd.MultiIndex.from_arrays([t.month - 1, t.month])).to_numpy()
        value = [live.get((m, on, k), np.nan) for m, on in zip(t.month, t.on)]
        t["oper_live"] = pd.Series(value, t.index).fillna(t.oper)
        t["month_last"] = t.month.map(lambda m: truth.get(m - 1, np.nan))
        t["actual"] = t.goal.map(truth)
        t["reanchor"] = [again.get((m, on, g, g.year), np.nan) for m, on, g in zip(t.month, t.on, t.goal)]
        name = {1: "next_calendar_month", 2: "month_2", 3: "month_3"}.get(k)
        for c in ("stack", "mix50", "ridge", "lgbm", "blend", "season_half"):
            t[c] = short[name][c].reindex(t.date).to_numpy() if name else np.nan
        t["same_kind"] = [O.group_of(item, m.month) == O.group_of(item, 1) == O.group_of(item, g.month) for m, g in zip(t.month, t.goal)]
        t["month_actual"] = t.month.map(truth)
        t = t.dropna(subset=["oper", "oper_now"])
        if t.empty:
            continue
        t = L.correct(t)
        t["double_05"] = t.oper_live + 0.5 * (t.mtd_w - t.oper_now)
        parts.append(t)
    return pd.concat(parts, ignore_index=True).assign(item=NAME[item])


def bulb(data_dir: Path, r4: Path, clove: pd.DataFrame) -> pd.DataFrame:
    """통마늘: 깐마늘의 이번 달 움직임(당월 어림 − 지난달)을 옮긴다. β는 끝난 달만으로 배우고 0.5 쪽으로 24달치 당긴다."""
    base = pd.read_parquet(r4 / "base_monthly.parquet")
    base = base[base.series == "bulb"].assign(cut=lambda d: pd.PeriodIndex(d.cut, freq="M"), month=lambda d: pd.PeriodIndex(d.month, freq="M"))
    price = base.drop_duplicates("month").set_index("month").actual
    move = clove[clove.k == 1][["month", "on", "date", "whole", "month_last", "share"]].copy()
    move["move"] = move.whole - move.month_last
    parts = []
    for k in (0, 1, 2, 3, 6, 9, 12):
        g = base[base.h == k + 1].assign(origin=lambda d: d.cut + 1)[["origin", "month", "oper", "last", "actual"]]
        t = move.merge(g.rename(columns={"origin": "month", "month": "goal"}), on="month").sort_values(["month", "on"], ignore_index=True)
        y, x = (t.actual - t.oper).to_numpy(), t.move.to_numpy()
        gap = (t["last"] - t.month_last).to_numpy()  # 통마늘/깐마늘 비율(로그). 오차수정은 평균 비율에서 벗어난 만큼을 되돌린다
        mean_gap = pd.Series(gap).expanding(48).mean().shift(4).to_numpy()
        month, goal, ok = t.month.astype("int64").to_numpy(), t.goal.astype("int64").to_numpy(), np.isfinite(y)
        beta, ecm = np.full(len(t), np.nan), np.full(len(t), np.nan)
        for m in np.unique(month):
            now, know = month == m, ok & (goal < m)
            beta[now] = L.slope(x[know], y[know]) if len(np.unique(month[know])) >= L.MIN_LEARN else 0.5
            both = know & np.isfinite(mean_gap)
            if len(np.unique(month[both])) >= L.MIN_LEARN:
                z = np.column_stack([x[both], (gap - mean_gap)[both]])
                b = np.linalg.solve(z.T @ z + 96 * np.diag(np.mean(z**2, axis=0) + 1e-9), z.T @ y[both] + 96 * np.mean(z[:, 0]**2) * np.array([0.5, 0]))
                ecm[now] = (np.column_stack([x[now], np.nan_to_num((gap - mean_gap)[now])]) @ b)
        parts.append(t.assign(k=k, bulb_clove=t.oper + beta * x, beta=beta, bulb_half=t.oper + 0.5 * x, bulb_full=t.oper + x, ecm=t.oper + np.where(np.isfinite(ecm), ecm, 0.5 * x)))
    return pd.concat(parts, ignore_index=True).assign(item="bulb", price=lambda d: d.month.map(price))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data-dir", "r4", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        d = pd.concat(list(pool.map(one, [(args.data_dir, args.r4, i) for i in O.ITEMS])), ignore_index=True)
    b = bulb(args.data_dir, args.r4, d[d["item"] == "clove"])
    text = lambda t: t.assign(month=t.month.astype(str), goal=t.goal.astype(str))  # noqa: E731
    text(d).to_parquet(args.out / "dyn_crops.parquet", index=False)
    text(b).to_parquet(args.out / "dyn_bulb.parquet", index=False)
    print(d.groupby(["item", "k"]).size().unstack())


if __name__ == "__main__":
    main()
