"""최종 판정표와 보고서용 표.

    python scripts/research/r6/extra6.py --out out/r6      # 약 30초

verdicts.csv     독립 감사를 반영한 최종 판정(주 후보 전체를 한 묶음으로 Holm)
versus.csv       적응형 대 단순한 '마지막 가격 절반 보정'(농산물에도 만든 것)
hypotheses.csv   가중치 가설 여섯 개의 조건별 오차, day8.csv 8일 표본 17달과 18달, alpha.csv 품목·시기별로 가장 좋았던 보정 비율(답을 보고 고른 탐색값)
latest_forecast.csv  2026-12-23 기준 사용자 화면용 표
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from judge6 import CROPS, J5, LIVESTOCK, ape, holm

LIVE = ("pork", "beef")
NAMES = {"pork": "돼지", "beef": "한우", "onion": "양파", "clove": "깐마늘", "bulb": "통마늘", "apple": "사과", "pear": "배"}
SEED = {"pork": ("2017-01", "2022-07"), "beef": ("2017-01", "2022-07")}


def compare(d: pd.DataFrame, a: str, b: str) -> dict:
    x, y = ape(d[a], d.actual), ape(d[b], d.actual)
    low, high = J5.block_ci(d.goal, x - y)
    g = pd.Series(x - y).groupby(d.goal.to_numpy()).mean()
    return {"n": len(d), "goals": len(g), "a": x.mean(), "b": y.mean(), "diff": (x - y).mean(), "ci_low": low, "ci_high": high, "p": J5.dm_pvalue(d.goal, x - y), "better_goals_pct": (g < 0).mean() * 100}


def verdicts(out: Path, vs: pd.DataFrame) -> pd.DataFrame:
    keep = ["bundle", "item", "target", "method", "n", "goals", "base_mape", "mape", "relative_gain", "better_years", "years", "ci_low", "ci_high", "dm_p", "other_base", "other", "best_simple", "best_simple_mape", "why", "decision"]
    parts = [pd.read_csv(out / f"judge_{n}.csv") for n in ("adapt", "rev", "E", "F", "G")]
    t = pd.concat([p[p.primary.astype(str) == "True"] for p in parts], ignore_index=True).reindex(columns=keep)
    ids = t.bundle.astype(str) + "|" + t["item"] + "|" + t.target.astype(str) + "|" + t.method
    t["holm_all"] = ids.map(holm(pd.Series(t.dm_p.to_numpy(), ids).fillna(1).to_dict())).to_numpy()
    t["final"], t["note"] = t.decision, ""
    beat = vs[(vs.period == "판정")].set_index(["item", "method"])
    for i, r in t.iterrows():
        if r.decision != "BACKTEST_PASSED":
            continue
        v = beat.loc[(r["item"], r.method)]
        if r.method == "shock2":
            t.loc[i, ["final", "note"]] = ["REJECTED", "감사 뒤 내림: 두 충격이 식별되지 않고(3.B 실패 조건) 단순한 마지막 가격 절반 보정에 짐"]
        elif v["diff"] >= 0:
            t.loc[i, ["final", "note"]] = ["EXPERIMENTAL", "감사 뒤 내림: 운영은 이기지만 단순한 마지막 가격 절반 보정과 같음(3.A 실패 조건)"]
        elif v.ci_high >= 0:
            t.loc[i, ["final", "note"]] = ["BACKTEST_PASSED", "운영은 이김. 적응 구조 덕인지는 불확실(단순 보정과의 차이 구간이 0을 넘음), 전체 묶음 Holm으로는 유의하지 않음"]
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    main_, gap = (pd.read_parquet(out / f"scored_{t}.parquet") for t in ("main", "holdout"))
    for d in (main_, gap):
        crop = ~d["item"].isin(LIVE)
        for n, c in (("S_last", "last"), ("S_mtd", "mtd"), ("S_ma7", "ma7")):
            d.loc[crop, n] = (d.oper + 0.5 * (d[c] - d.oper_now))[crop]
        d["full_last"] = d.oper + d["last"] - d.oper_now
    one = main_[(main_.k == 1) & main_.actual.notna() & (main_.seen.fillna(0) > 0)]
    rows = []
    for item, g in one.groupby("item"):
        P = LIVESTOCK if item in LIVE else CROPS
        for name, key in (("판정", "main"), ("다른 기간", "other")):
            q = g[g.goal.between(*P[key])].dropna(subset=["oper", "S_last", "adapt_smooth"])
            rows += [{"item": item, "period": name, "method": m, "against": "S_last", **compare(q, m, "S_last")} for m in ("adapt_smooth", "fixed_share", "shock2", "stacking", "full_last")]
    vs = pd.DataFrame(rows)
    vs.to_csv(out / "versus.csv", index=False)
    v = verdicts(out, vs)
    v.to_csv(out / "verdicts.csv", index=False)
    both = pd.concat([one[~one["item"].isin(LIVE)], gap[(gap.k == 1) & gap.actual.notna() & (gap.seen.fillna(0) > 0)]])
    both = both[both.goal >= "2017-01"]
    rows, cols = [], ["oper", "last", "ma7", "ma30", "mtd", "S_mtd", "S_ma7", "S_last", "season", "adapt_smooth"]
    for item, g in both.groupby("item"):
        up = (g.ma7 - g.ma30).abs()
        cut = {"1 월초(관측 1/3 아래)": g.s < 1 / 3, "2 월중": g.s.between(1 / 3, 2 / 3), "3 월말(2/3 위)": g.s > 2 / 3, "4 변동성 높음(위 1/3)": g.vol >= g.vol.quantile(2 / 3), "4 변동성 낮음(아래 1/3)": g.vol <= g.vol.quantile(1 / 3),
               "5 추세 큼(위 1/3)": up >= up.quantile(2 / 3), "5 추세 작음(아래 1/3)": up <= up.quantile(1 / 3), "6 명절 앞뒤": g.near_holiday.astype(bool), "6 명절 아님": ~g.near_holiday.astype(bool)}
        for name, m in cut.items():
            q = g[m]
            rows.append({"item": item, "condition": name, "n": len(q), "goals": q.goal.nunique(), **{c: ape(q[c], q.actual).mean() if q[c].notna().all() else np.nan for c in cols}})
    pd.DataFrame(rows).to_csv(out / "hypotheses.csv", index=False)
    q = main_[(main_["item"] == "pork") & (main_.k == 1) & main_.goal.between("2025-06", "2026-11") & (main_.on == 8)]
    keep = q[q.age <= 5] if "age" in q else q
    pd.DataFrame([{"sample": n, "goals": len(x), **{c: ape(x[c].fillna(x.oper), x.actual).mean() for c in ("oper", "S_mtd", "mtd_05", "ma7", "S_last")}} for n, x in (("5차 규칙(닷새 넘게 묵은 달 뺌)", keep), ("18달 모두(거래 없으면 운영)", q))]).to_csv(out / "day8.csv", index=False)
    rows, grid = [], np.arange(0, 1.51, 0.05)
    for item, g in both[both["item"].isin(LIVE)].groupby("item"):
        for name, m in {"월초": g.s < 1 / 3, "월중": g.s.between(1 / 3, 2 / 3), "월말": g.s > 2 / 3}.items():
            for era, (lo, hi) in {"2017-01~2022-07": ("2017-01", "2022-07"), "2022-08~2025-05": ("2022-08", "2025-05"), "2025-06~2026-11": ("2025-06", "2026-11")}.items():
                x = g[m & g.goal.between(lo, hi)]
                for sig in ("mtd_w", "ma7", "last"):
                    s = [ape(x.oper + a * (x[sig] - x.oper_now), x.actual).mean() for a in grid]
                    rows.append({"item": item, "part": name, "period": era, "signal": sig, "goals": x.goal.nunique(), "best_alpha": round(grid[int(np.argmin(s))], 2), "best_mape": min(s), "oper": s[0], "half": s[10]})
    pd.DataFrame(rows).to_csv(out / "alpha.csv", index=False)

    # 사용자 화면용: 2026-12-23
    band = pd.read_parquet(out / "interval_predictions.parquet").query("month == '2026-12' and on == 23 and level == 0.8 and method == 'rolling24' and center == 'oper'").set_index("item")
    prob = pd.read_parquet(out / "probabilities.parquet").query("month == '2026-12' and on == 23 and center == 'oper'").set_index("item")
    now = pd.concat([main_[~main_["item"].isin(LIVE)], gap])
    rows = []
    for item, g in now[(now.month == "2026-12") & (now.on == 23)].groupby("item"):
        r, won = g[g.k == 1].iloc[0], lambda x: round(float(np.exp(x)))
        old = {b: now[(now["item"] == item) & (now.month == "2026-12") & (now.on == b) & (now.k == 1)].iloc[0] for b in (22, 16)}
        past = now[(now["item"] == item) & (now.k == 1) & (now.on == 23) & now.actual.notna() & now.goal.between("2023-12", "2026-11")]
        whole = r.whole if np.isfinite(r.whole) else (r.s * r.mtd + (1 - r.s) * r["last"])
        same = past[past.goal.str[5:] == "01"]
        for name in ("oper", "S_last", "adapt_smooth"):
            err = ape(past[name], past.actual)
            rows.append({"item": item, "name": NAMES[item], "asof": "2026-12-23", "last_price_date": str(pd.Timestamp(r.date).date()), "last_price": won(r["last"]), "avg7": won(r.ma7), "this_month_expected": won(whole), "model": name,
                         "next_month_expected": won(r[name]), "change_vs_avg7_pct": (np.exp(r[name] - r.ma7) - 1) * 100, "change_vs_this_month_pct": (np.exp(r[name] - whole) - 1) * 100,
                         "low80": won(band.low[item]) if item in band.index and name == "oper" else np.nan, "high80": won(band.high[item]) if item in band.index and name == "oper" else np.nan,
                         "p_up": prob.p_up.get(item, np.nan) if name == "oper" else np.nan, "same_forecast_day_before": won(old[22][name]), "same_forecast_week_before": won(old[16][name]),
                         "past3y_day23_mape": err.mean(), "past3y_day23_n": len(past), "past3y_january_mape": ape(same[name], same.actual).mean(), "seasonal_part_pct": (np.exp(r.oper - r.oper_now) - 1) * 100,
                         "current_deviation_pct": (np.exp(r["last"] - r.oper_now) - 1) * 100})
    pd.DataFrame(rows).to_csv(out / "latest_forecast.csv", index=False)
    pd.set_option("display.width", 260)
    print(v[["bundle", "item", "target", "method", "goals", "base_mape", "mape", "dm_p", "holm_all", "decision", "final"]].round(3).to_string())
    for n in ("versus", "hypotheses", "day8", "latest_forecast"):
        print(pd.read_csv(out / f"{n}.csv").round(2).to_string())
    print(pd.read_csv(out / "alpha.csv").pivot_table(index=["item", "part", "period"], columns="signal", values=["best_alpha", "best_mape", "half", "oper"]).round(2).to_string())


if __name__ == "__main__":
    main()
