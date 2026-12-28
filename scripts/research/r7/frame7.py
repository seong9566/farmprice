"""7차 채점 표의 뼈대: 기준일 × 대상 한 줄에 정답, 그날까지의 신호, 운영 예측, 1~6차 후보의 예측을 모은다.

    python scripts/research/r7/frame7.py --data-dir data --out out/r7      # 약 3분. day7.parquet, mon7.parquet, ann7.parquet

- day7: 거래·조사일 × (d7, d30, avg7, avg30). 농산물의 전문가(릿지·나무·4차 stack)는 4차 결과 short.parquet에서 날짜로 가져온다.
- mon7: 달력 날짜(1일~말일) × 목표 달(기준 달 + 1, 2, 3, 6). 통마늘은 일별 값이 없어 매달 한 줄(on=0)이다.
- ann7: 12월 초에 예측한 이듬해 열두 달(운영과 단순 기준).
값은 로그 가격이다. known은 정답이 모두 나오는 날이고, 배울 때는 known이 다시 배우는 날보다 앞선 줄만 쓴다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import data7 as X

AHEAD = (1, 2, 3, 5, 6)
DAY_TARGETS = ("d7", "d30", "avg7", "avg30")
R4_NAME = {1: "next_calendar_month", 2: "month_2", 3: "month_3"}
FIRST = "2013-01"
LIVE_FEATURES = ["chg1", "chg3", "chg7", "chg14", "chg30", "chg60", "chg90", "vs_ma7", "vs_ma30", "season_sin", "season_cos", "season_sin2", "season_cos2", "heads_week", "heads_month"]


def seasonal_move(official: pd.Series, day: pd.DatetimeIndex, goal: pd.PeriodIndex) -> np.ndarray:
    """지난달까지의 공식 월 가격으로 구한 달별 계절(운영 식과 같은 계산)에서, 기준 달에서 목표 달까지의 움직임."""
    from farmprice.model import livestock as ls

    month, cache, out = day.to_period("M"), {}, []
    for m, g in zip(month, goal):
        if m not in cache:
            known = official[official.index < m]
            cache[m] = ls.seasonal(known) if len(known) >= ls.MIN_MONTHS else None
        s = cache[m]
        out.append(np.nan if s is None else s[g.month] - s[m.month])
    return np.array(out)


def live_day(data_dir: Path, item: str, results: Path) -> pd.DataFrame:
    """한우·돼지의 일 단위 대상. 특징과 정답은 구간 안에서만 만든다."""
    import daily as D
    import livestock_r3 as L3

    d, off, parts = X.live_days(data_dir, item), X.official(data_dir)[item], []
    for era, g in d.groupby("era", sort=False):
        f = L3.features(g.assign(top_share=np.nan), None)[LIVE_FEATURES]
        goal = D.targets(g.x_raw)
        level = np.exp(g.x_raw)
        base = pd.DataFrame({"now": g.x_raw, "ma3": np.log(level.rolling(3).mean()), "ma7": np.log(level.rolling("7D").mean()), "ma30": np.log(level.rolling("30D").mean()),
                             "same": g.same, "era": era}, index=g.index).join(f)
        for target in DAY_TARGETS:
            span = int(target.lstrip("davg"))
            mid = g.index + pd.Timedelta(days=span if target.startswith("d") else span // 2)
            move = seasonal_move(off, g.index, mid.to_period("M"))
            parts.append(base.assign(item=item, target=target, date=g.index, actual=goal[target].to_numpy(), known=D.target_end(g.index, target),
                                     season_half=base.ma7 + 0.5 * np.nan_to_num(move)))
    t = pd.concat(parts, ignore_index=True)
    t = t[t.date >= "2011-01-01"]
    prior = {"beef": ("research-r2/livestock_formal.parquet", "r2_ridge_heads"), "pork": ("research-r3/livestock_daily_r3.parquet", "r3_ridge_heads")}[item]
    if (results / prior[0]).exists():
        p = pd.read_parquet(results / prior[0])
        p = p[(p["item"] == item) & p.target.isin(DAY_TARGETS)][["target", "date", "ridge_heads"]].rename(columns={"ridge_heads": prior[1]})
        t = t.merge(p, how="left", on=["target", "date"])
    return t


def crop_day(data_dir: Path, results: Path) -> pd.DataFrame:
    """농산물의 일 단위 대상. 전문가는 4차가 해마다 1월 1일에 다시 배워 만든 표본 밖 예측이다."""
    import daily as D

    s = pd.read_parquet(results / "research-r4/short.parquet")
    s = s[s.target.isin(DAY_TARGETS)]
    s = s.assign(item=s["item"].replace({"garlic": "clove"}))[["item", "target", "date", "now", "actual", "season_half", "ridge", "lgbm", "stack"]].rename(columns={"stack": "r4_stack"})
    parts = []
    for item, g in s.groupby("item", sort=False):
        level = np.exp(X.crop_days(data_dir, item).x)
        ma = pd.DataFrame({"ma3": np.log(level.rolling(3).mean()), "ma7": np.log(level.rolling("7D").mean()), "ma30": np.log(level.rolling("30D").mean())})
        g = g.join(ma, on="date")
        g["known"] = np.concatenate([D.target_end(pd.DatetimeIndex(q.date), t) for t, q in g.groupby("target", sort=False)]) if False else [D.target_end(pd.DatetimeIndex([d]), t)[0] for d, t in zip(g.date, g.target)]
        parts.append(g.assign(same=True, era="aT"))
    return pd.concat(parts, ignore_index=True)


def r6_prior(results: Path) -> pd.DataFrame:
    """6차 후보의 다음 달·두 달·석 달 예측을 (품목, 기준 달, 날짜, k)로. 빈 구간은 holdout 표, 한우 거세 2023~2025는 재확인 표를 쓴다."""
    cols = ["adapt_smooth", "fixed_share", "stacking"]
    a, h = (pd.read_parquet(results / f"research-r6/scored_{n}.parquet")[["item", "month", "on", "k", "era", *cols]] for n in ("main", "holdout"))
    t = pd.concat([a, h[h.era == "week"]]).drop_duplicates(["item", "month", "on", "k"], keep="last").drop(columns="era")
    b = pd.read_csv(results / "research-r6/beef_confirm_predictions.csv")
    b = b.assign(item="beef", k=1, adapt_fix=np.log(b.adapt_smooth))[["item", "month", "on", "k", "adapt_fix"]]
    t = t.merge(b, how="outer", on=["item", "month", "on", "k"])
    t["adapt_smooth"] = t.adapt_fix.fillna(t.adapt_smooth)
    t.loc[t.adapt_fix.notna(), ["fixed_share", "stacking"]] = np.nan  # 재확인은 두 후보만 다시 계산했다
    return t.drop(columns="adapt_fix").rename(columns={c: "r6_" + c for c in cols})


def base_path(data_dir: Path, results: Path, item: str) -> dict:
    """(기준 달, 날짜, k) → (운영 예측, 화면에 나오는가). 축산과 k=6은 지난달 기준 월 예측, 농산물 k≤3은 그날 화면의 값."""
    base = pd.read_parquet(results / "research-r4/base_monthly.parquet")
    base = base[base.series == item]
    monthly = {(pd.Period(c, "M"), pd.Period(m, "M")): v for c, m, v in zip(base.cut, base.month, base.oper)}
    return monthly


def month_frame(data_dir: Path, results: Path, item: str) -> pd.DataFrame:
    import frame6 as F6
    import official as O
    import oper4

    off, d = X.official(data_dir)[item], X.days(data_dir, item)
    monthly = base_path(data_dir, results, item)
    prices = F6.Prices(d.x, d.heads, d.era)
    table = pd.read_parquet(results / "research-r4/oper4.parquet") if item in X.CROPS else None
    rows = []
    for month in pd.period_range(FIRST, d.index[-1], freq="M"):
        cut = month - 1
        if cut not in off.index:
            continue
        known = off[off.index < month]
        usual = {k: X.normal(known, month + k) - X.normal(known, cut) for k in (0, *AHEAD)}
        last = min(month.days_in_month, (d.index[-1] - month.to_timestamp()).days + 1)
        cal = pd.DatetimeIndex([month.to_timestamp() + pd.Timedelta(days=i) for i in range(last)])
        shown = {k: oper4.by_date(table, X.RAW[item], k, cal) for k in (0, 1, 2, 3)} if table is not None else {}
        for i, day in enumerate(cal):
            sig = prices.at(day, F6.left_after(day)) if X.main_group(item, month.month) else None
            sig = sig or {}
            for k in (0, *AHEAD):
                goal = month + k
                if k in shown:
                    r = shown[k].iloc[i]
                    oper = r.oper if r.shown and np.isfinite(r.oper) else np.nan
                else:
                    oper = monthly.get((cut, goal), np.nan)
                seas = off[cut] + usual[k]
                rows.append({"item": item, "month": str(month), "on": day.day, "origin": day, "k": k, "goal": str(goal), "oper": oper, "seas": seas,
                             "month_last": off[cut], "actual": off.get(goal, np.nan), "comparable": bool(sig) and X.main_group(item, goal.month), **sig})
    t = pd.DataFrame(rows)
    t["has_oper"] = t.oper.notna()
    t["base"] = t.oper.fillna(t.seas)
    now = t[t.k == 0].set_index("origin")[["base", "has_oper", "seas"]]
    t["base_now"], t["now_has_oper"], t["seas_now"] = (now[c].reindex(t.origin).to_numpy() for c in ("base", "has_oper", "seas"))
    t["known"] = F6.known_at(pd.PeriodIndex(t.goal, freq="M"))
    t = t[t.k > 0]
    t.loc[~t.comparable, [c for c in ("last", "ma3", "ma7", "ma14", "ma30", "mtd", "mtd_w", "whole") if c in t]] = np.nan
    if item in X.LIVE:
        day, goal = pd.DatetimeIndex(t.origin), pd.PeriodIndex(t.goal, freq="M")
        t["season_half"] = t.ma7 + 0.5 * seasonal_move(off, day, goal)
        t["definition"] = np.where(t.era.isin(["a2", "new"]) | ((t.era == "k1") & (item == "pork")), "A", np.where(t.era.notna(), "B", ""))
    else:
        t["definition"] = "A"
        s = pd.read_parquet(results / "research-r4/short.parquet")
        s = s[s["item"] == X.RAW[item]]
        for k, name in R4_NAME.items():
            q = s[s.target == name][["date", "ridge", "lgbm", "E_oper_error", "season_half", "stack"]].rename(
                columns={"ridge": "r4_ridge", "lgbm": "r4_lgbm", "E_oper_error": "r4_e", "stack": "r4_stack", "season_half": "r4_season_half"})
            at = t.k == k
            j = t.loc[at, ["date"]].merge(q, how="left", on="date")
            for c in j.columns[1:]:
                t.loc[at, c] = j[c].to_numpy()
        t["season_half"] = t.pop("r4_season_half").fillna(t["last"] + 0.5 * (t.seas - t.seas_now))  # 4차 값이 없는 줄(여섯 달 뒤 등)은 평년 움직임의 절반
    return t


def bulb_frame(data_dir: Path, results: Path) -> pd.DataFrame:
    """통마늘은 달마다 한 줄. 지난달 가격까지 아는 달 초의 운영 예측이 그달 내내 그대로다."""
    import frame6 as F6

    off, skip, monthly = X.official(data_dir)["bulb"], X.carried(data_dir), base_path(data_dir, results, "bulb")
    rows = []
    for month in pd.period_range(FIRST, off.index[-1] + 1, freq="M"):
        cut = month - 1
        known = off[off.index < month]
        for k in AHEAD:
            goal = month + k
            oper, seas = monthly.get((cut, goal), np.nan), off[cut] + X.normal(known, goal) - X.normal(known, cut)
            rows.append({"item": "bulb", "month": str(month), "on": 0, "origin": month.to_timestamp(), "k": k, "goal": str(goal), "oper": oper, "seas": seas, "month_last": off[cut],
                         "actual": np.nan if goal in skip else off.get(goal, np.nan), "comparable": False, "definition": "A"})
    t = pd.DataFrame(rows)
    t["has_oper"], t["base"] = t.oper.notna(), t.oper.fillna(t.seas)
    t["known"] = F6.known_at(pd.PeriodIndex(t.goal, freq="M"))
    return t


def annual(data_dir: Path, results: Path) -> pd.DataFrame:
    """12월 초(11월 가격까지 앎)에 예측한 이듬해 열두 달. 4차가 다시 만든 운영 예측과 단순 기준."""
    b = pd.read_parquet(results / "research-r4/base_monthly.parquet")
    b = b[b.december & (b.month.str[:4].astype(int) == b.cut.str[:4].astype(int) + 1) & (b.month >= "2017")]
    return b[["series", "cut", "month", "h", "oper", "last", "normal", "last_year", "actual"]].rename(columns={"series": "item"}).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = args.data_dir / "processed"
    day = pd.concat([crop_day(args.data_dir, results), *(live_day(args.data_dir, i, results) for i in X.LIVE)], ignore_index=True)
    day.to_parquet(args.out / "day7.parquet", index=False)
    print(day.groupby(["item", "target"]).agg(n=("date", "size"), first=("date", "min"), last=("date", "max"), scored=("actual", "count")).to_string())
    mon = pd.concat([*(month_frame(args.data_dir, results, i) for i in X.DAILY), bulb_frame(args.data_dir, results)], ignore_index=True)
    mon = mon.merge(r6_prior(results), how="left", on=["item", "month", "on", "k"])
    mon.to_parquet(args.out / "mon7.parquet", index=False)
    print(mon.groupby(["item", "k"]).agg(n=("goal", "size"), goals=("goal", "nunique"), oper=("has_oper", "mean"), comparable=("comparable", "mean"), scored=("actual", "count")).round(2).to_string())
    annual(args.data_dir, results).to_parquet(args.out / "ann7.parquet", index=False)


if __name__ == "__main__":
    main()
