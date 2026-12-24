"""5차 후보를 모두 채점해 표로 남긴다. 기준은 judge5.py, 계획은 RESEARCH_PLAN_R5.md.

    python scripts/research/r5/score5.py --data-dir data --r4 <4차 결과> --new dl --kmta data/raw/kmta_daily --out out/r5   # 약 1분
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
import judge5 as J  # noqa: E402
import unc5 as U  # noqa: E402

LS_NAMES = {"H_0.5": "mtd_05"}
RECENT = {"main": ("2022-08", "2026-12"), "other": ("1900-01", "2022-07")}  # 참고용. 판정에 쓰지 않는다
SIDE = np.log(1.03)


def tag(t: pd.DataFrame, bundle: str, item: str, target: str) -> pd.DataFrame:
    return t.assign(bundle=bundle, item=item, target=target) if len(t) else t


def livestock(out: Path) -> pd.DataFrame:
    d = pd.read_parquet(out / "dyn_ls.parquet").drop(columns=["A_oper", "B_last"]).rename(columns=LS_NAMES)
    r = pd.read_parquet(out / "daily_ls.parquet")
    r = r[r.target == "next_month"].set_index(["item", "date"]).ridge_heads
    d["ridge_heads"] = np.where(d.k == 1, r.reindex(pd.MultiIndex.from_arrays([d["item"], d.date])).to_numpy() + d["shift"].to_numpy(), np.nan)
    d["mix4"] = d[["oper", "mtd_05", "reanchor", "ridge_heads"]].mean(axis=1, skipna=False)
    return d


def judged(out: Path, ls: pd.DataFrame, crops: pd.DataFrame) -> pd.DataFrame:
    rows, jobs = [], []
    skip = {"month", "on", "date", "era", "group", "seen", "share", "rest", "prev_all", "shift", "k", "goal", "actual", "item", "oper_now", "pace", "usual_pace", "mean_pace",
            "month_last", "normal", "month_actual", "alpha_I", "alpha_kalman", "same_kind", "ma3", "ma7", "ma14", "mtd", "mtd_w", "risky", "weight_stack"}
    methods = lambda g, bases: [c for c in g if c not in skip and c not in bases and g[c].notna().any() and g[c].dtype.kind == "f"]  # noqa: E731
    for item, d in ls[ls.on != 23].groupby("item"):
        for k in (0, 1, 2, 3, 6, 9, 12):
            g = d[d.k == k]
            jobs.append((g, methods(g, ("oper", "last")), ["oper", "last"], ("mtd_05", "reanchor", "ridge_heads") if k == 1 else (), J.LIVESTOCK, max(k, 1), "BACKTEST_PASSED", "DYN" if k != 1 else "DYN", item, f"m{k}"))
    for item, d in crops.groupby("item"):
        for k in (1, 2, 3, 6, 9, 12):
            g = d[(d.k == k) & d.same_kind]
            jobs.append((g, methods(g, ("oper", "last")), ["oper_live", "last"], ("mtd_05", "reanchor") if k == 1 else (), J.CROPS, k, "BACKTEST_PASSED", "DYN", item, f"m{k}"))
            g = d[(d.k == k) & ~d.same_kind]
            if item in ("apple", "pear") and k <= 3:
                jobs.append((g, ["mtd_05", "S_whole", "S_last", "reanchor"], ["oper_live", "last"], ("mtd_05",) if k == 1 else (), J.CROPS, k, "EXPERIMENTAL", "FRUIT", item, f"variety_m{k}"))
    b = pd.read_parquet(out / "dyn_bulb.parquet")
    for k in (0, 1, 2, 3, 6, 9, 12):
        jobs.append((b[b.k == k], ["bulb_clove", "bulb_half", "bulb_full", "ecm"], ["oper", "last"], ("bulb_clove",) if k <= 1 else (), J.CROPS, max(k, 1), "BACKTEST_PASSED", "BULB", "bulb", f"m{k}"))
    q = pd.read_parquet(out / "regime.parquet")
    for (item, k), g in q.groupby(["item", "k"]):
        jobs.append((g, ["dma", "dma_plain", "hard", "soft", "revert"], ["oper_live", "stack"], ("dma",) if k == 1 else (), J.CROPS, k, "BACKTEST_PASSED", "REGIME", item, f"m{k}"))
    s = pd.read_parquet(out / "supply.parquet")
    for item, g in s.groupby("series"):
        names = [c for c in g if c.startswith("struct") and "actual" not in c]
        jobs.append((g, names, ["oper", "last"], ("struct",) if item == "onion" else (), J.CROPS, 11, "BACKTEST_PASSED", "SUPPLY", item, "year_ahead"))
    f = pd.read_parquet(out / "lead.parquet")
    for item, g in f[f.h.between(1, 6)].groupby("series"):
        jobs.append((g, ["ls_supply", "ls_supply_half"], ["oper", "last"], ("ls_supply",), J.LIVESTOCK, 6, "BACKTEST_PASSED", "LEAD", item, "h1_6"))
    r = pd.read_parquet(out / "daily_ls.parquet")
    for (item, target), g in r[r.target != "next_month"].groupby(["item", "target"]):
        jobs.append((g, ["ridge_heads", "ridge", "season_half", "season", "ma7"], ["last"], ("ridge_heads",), J.LIVESTOCK, 1, "BACKTEST_PASSED", "LSD", item, target))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, jobs))
    t = pd.concat(rows, ignore_index=True)
    # 후보마다 가장 큰 p(두 기준을 모두 이겨야 하므로)를 대표로 삼아 여러 번 견준 만큼 고친다
    key = t["bundle"] + "|" + t["item"] + "|" + t["target"] + "|" + t["method"]
    top = t.assign(key=key).groupby("key").agg(p=("dm_p", "max"), primary=("primary", "first"))
    top["holm_p"] = pd.Series(J.holm(top.p[top.primary].to_dict()))
    top["bh_q"] = pd.Series(J.bh(top.p[~top.primary].to_dict()))
    return t.assign(p_worst=key.map(top.p), holm_p=key.map(top.holm_p), bh_q=key.map(top.bh_q))


def run(job: tuple) -> pd.DataFrame:
    g, methods, bases, primary, period, lag, cap, bundle, item, target = job
    return tag(J.judge(g, methods, bases, primary, period, lag, cap), bundle, item, target)


def persistence(ls: pd.DataFrame, crops: pd.DataFrame) -> pd.DataFrame:
    """이번 달 충격 e가 k달 뒤 운영 오차에 남는 비율(원점을 지나는 기울기). 설명용이라 모든 해를 쓴다."""
    rows = []
    d = pd.concat([ls[ls.on == 22], crops[(crops.on == 22) & crops.same_kind]], ignore_index=True)
    d["x"], d["y"] = d.mtd_w - d.oper_now, d.actual - d.oper
    d = d.dropna(subset=["x", "y"])
    half = pd.PeriodIndex(d.goal, freq="M").month
    for (item, k), g in d.groupby(["item", "k"]):
        size = g.x.abs().median()
        m = half[d.index.get_indexer(g.index)]
        groups = {"전체": g.x == g.x, "예상보다 비쌈": g.x > 0, "예상보다 쌈": g.x < 0, "충격이 큼": g.x.abs() > size, "충격이 작음": g.x.abs() <= size,
                  "목표 1~3월": m <= 3, "목표 4~6월": (m >= 4) & (m <= 6), "목표 7~9월": (m >= 7) & (m <= 9), "목표 10~12월": m >= 10}
        for name, use in groups.items():
            q = g[np.asarray(use)]
            if len(q) >= 8:
                rows.append({"item": item, "k": k, "group": name, "n": len(q), "slope": (q.x * q.y).sum() / (q.x**2).sum(), "mean_shock_pct": q.x.abs().mean() * 100})
    return pd.DataFrame(rows)


def alphas(ls: pd.DataFrame, crops: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grid = {a: (f"H_{a:.1f}" if a != 0.5 else "mtd_05") for a in L.ALPHAS}
    spans = {"livestock": {"~2022-07": ("1900-01", "2022-07"), "2022-08~2025-05": ("2022-08", "2025-05"), "탐색 구간": ("2025-06", "2026-11")},
             "crops": {"2017~2021": J.CROPS["other"], "2022~2026": J.CROPS["main"]}}
    for kind, d in (("livestock", ls), ("crops", crops[crops.same_kind])):
        for (item, k), g in d[d.k.isin([1, 2, 3, 6, 9, 12]) & (d.on != 23)].groupby(["item", "k"]):
            for name, span in spans[kind].items():
                q = g[g.goal.between(*span)].dropna(subset=["actual"])
                if len(q) >= 8:
                    rows.append({"item": item, "k": k, "period": name, "n": len(q), **{f"alpha_{a}": J.ape(q[c], q.actual).mean() for a, c in grid.items()}})
    return pd.DataFrame(rows)


def by_day(ls: pd.DataFrame, crops: pd.DataFrame) -> pd.DataFrame:
    """기준일이 늦을수록 나아지는가. 돼지 탐색 구간의 재현도 여기 있다."""
    rows = []
    names = {"pork": ["oper", "last", "D_ma7", "F_mtd", "G_mtd_w", "S_ma7", "S_mtd", "mtd_05", "reanchor"]}
    for item, d in (*ls[ls.k == 1].groupby("item"), *crops[(crops.k == 1) & crops.same_kind].groupby("item")):
        cols = [c for c in (*names["pork"], "oper_live", "stack", "mix_re") if c in d and d[c].notna().any()]
        for period, span in ({"~2022-07": ("1900-01", "2022-07"), "2022-08~2025-05": ("2022-08", "2025-05"), "탐색 구간 2025-06~2026-11": ("2025-06", "2026-11"), "2026": ("2026-01", "2026-12")}
                             if item in L.ITEMS else {"2017~2021": J.CROPS["other"], "2022~2026": J.CROPS["main"]}).items():
            for on, g in d[d.goal.between(*span)].dropna(subset=["actual"]).groupby("on"):
                rows.append({"item": item, "period": period, "on": on, "n": len(g), **{c: J.ape(g[c], g.actual)[g[c].notna()].mean() for c in cols}})
    return pd.DataFrame(rows)


def direction(ls: pd.DataFrame, r4: Path) -> pd.DataFrame:
    """다음 달 방향(마지막 확정 월 대비 ±3%는 보합). 가격 오차와 따로 적는다."""
    dev = pd.read_parquet(r4 / "deviation.parquet")
    dev = dev[dev.h == 2].set_index(["series", "month"])[["season", "gate"]]
    side = lambda m: np.where(np.abs(m) <= SIDE, 0, np.sign(m))  # noqa: E731
    rows = []
    for (item, on), g in ls[(ls.k == 1) & (ls.on != 23)].groupby(["item", "on"]):
        g = g.dropna(subset=["actual", "month_last"]).sort_values("goal")
        at = pd.MultiIndex.from_arrays([g["item"], g.goal])
        g["season"], g["gate"] = dev.season.reindex(at).to_numpy(), dev.gate.reindex(at).to_numpy()
        want = side(g.actual - g.month_last)
        past = pd.get_dummies(pd.Series(want, g.index)).reindex(columns=[-1, 0, 1], fill_value=0).cumsum().shift(2).fillna(0)
        often = np.array([-1, 0, 1])[past.to_numpy().argmax(axis=1)]
        for period, span in (("~2022-07", ("1900-01", "2022-07")), ("2022-08~", ("2022-08", "2026-12"))):
            u = g.goal.between(*span).to_numpy() & g.season.notna().to_numpy()
            if u.sum() < 8:
                continue
            hit = lambda c: (side(g[c] - g.month_last) == want)[u].mean() * 100  # noqa: E731, B023
            rows.append({"item": item, "on": on, "period": period, "n": int(u.sum()), "season": hit("season"), "oper": hit("oper"), "now": hit("last"), "mtd_05": hit("mtd_05"), "reanchor": hit("reanchor"),
                         "keep_last_month": (want == 0)[u].mean() * 100, "most_frequent": (often == want)[u].mean() * 100})
    return pd.DataFrame(rows)


def ranges(ls: pd.DataFrame, crops: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = []
    b = pd.read_parquet(out / "dyn_bulb.parquet")
    for frame, names in ((ls[ls.on != 23], ("oper", "mtd_05")), (crops[crops.same_kind], ("oper_live", "stack", "reanchor", "mix_re")), (b, ("oper", "bulb_clove"))):
        for (item, k), g in frame[frame.k.isin([1, 2, 3, 6, 12])].groupby(["item", "k"]):
            for m in names:
                if m in g and g[m].notna().sum() > 100:
                    t = U.intervals(g, m)
                    for name, span in (("2017~2021", ("2017-01", "2021-12")), ("2022~2026", ("2022-01", "2026-12"))):
                        c = U.coverage(t, *span)
                        if c:
                            rows.append({"item": item, "k": k, "method": m, "period": name, **c})
    return pd.DataFrame(rows)


def aggregation(args) -> pd.DataFrame:
    """일별을 월로 모은 두 방법과 공식 월 가격의 차이(%). 무게·금액 칸은 일별 자료에 없어 재지 못한다."""
    from farmprice.model import livestock as ls

    panel, rows = ls.build_panel(args.data_dir), []
    for item in L.ITEMS:
        official = np.exp(ls.log_prices(panel, item, "wholesale"))
        d = L.daily(args, item)
        month = d.index.to_period("M")
        t = pd.DataFrame({"era": d.groupby(month).era.first(), "days": d.groupby(month).size(), "simple": d.price.groupby(month).mean(),
                          "weighted": (d.price * d.heads).groupby(month).sum() / d.heads.groupby(month).sum()})
        t = t.join(official.rename("official")).dropna()
        for era, g in t[t.days >= 15].groupby("era"):
            for how in ("simple", "weighted"):
                gap = (g[how] / g.official - 1) * 100
                rows.append({"item": item, "era": era, "how": how, "months": len(g), "first": str(g.index[0]), "last": str(g.index[-1]), "mean_gap": gap.mean(), "sd": gap.std(), "max_abs": gap.abs().max()})
    return pd.DataFrame(rows)


def headline(ls: pd.DataFrame, crops: pd.DataFrame, out: Path) -> pd.DataFrame:
    """다음 달 평균, 품목마다 같은 표본. 축산 2022~2026은 일별이 없는 달이 빠진다."""
    rows = []
    b = pd.read_parquet(out / "dyn_bulb.parquet")
    b = b[b.k == 1].assign(item="bulb")
    sets = [(ls[(ls.k == 1) & (ls.on != 23)], ("oper", "last", "mtd_05", "reanchor", "ridge_heads", "mix4")), (crops[(crops.k == 1) & crops.same_kind], ("oper_live", "last", "mtd_05", "reanchor", "stack", "mix_re")),
            (b, ("oper", "last", "bulb_clove", "bulb_half"))]
    for frame, names in sets:
        for item, g in frame.groupby("item"):
            for period, span in (("~2016", ("1900-01", "2016-12")), ("2017~2021", ("2017-01", "2021-12")), ("2022~2026", ("2022-01", "2026-12"))):
                q = g[g.goal.between(*span)].dropna(subset=["actual", *(n for n in names if n not in ("ridge_heads", "mix4"))])
                for n in names:
                    p = q.dropna(subset=[n])
                    if len(p):
                        rows.append({"item": item, "period": period, "method": n, "goals": p.goal.nunique(), **J.metrics(p[n], p.actual, p.month_last if "month_last" in p else None)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data-dir", "r4", "new", "kmta", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    ls, crops = livestock(args.out), pd.read_parquet(args.out / "dyn_crops.parquet").drop(columns=["A_oper", "B_last"]).rename(columns={"H_0.5": "mtd_05"})
    crops["mix_re"] = (crops.reanchor + crops["stack"]) / 2  # 채점한 뒤에 떠올린 결합(계획 덧붙임). 통과해도 EXPERIMENTAL이다
    for name, t in (("judge", judged(args.out, ls, crops)), ("persistence", persistence(ls, crops)), ("alpha", alphas(ls, crops)), ("by_day", by_day(ls, crops)),
                    ("direction", direction(ls, args.r4)), ("ranges", ranges(ls, crops, args.out)), ("aggregation", aggregation(args)), ("headline", headline(ls, crops, args.out))):
        t.round(4).to_csv(args.out / f"{name}.csv", index=False)
    print("ok")


if __name__ == "__main__":
    main()
