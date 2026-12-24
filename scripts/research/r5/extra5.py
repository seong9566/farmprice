"""R5 덧붙임 2: 지시문 전문을 받은 뒤에 더한 계산. 주 판정을 본 뒤에 한 것이라 모두 탐색으로만 적는다.

    python scripts/research/r5/extra5.py --data-dir data --new dl --kmta data/raw/kmta_daily --r4 <4차 결과> --out out/r5

만드는 표: days.csv(기준일 1·5·8·10·15·20·22·23·25·28·말일), alpha_ext.csv(계수 -0.5~1.25), metrics.csv(오차 지표 여럿),
years.csv(해마다), probabilities.csv·reliability.csv(오를 확률), risk.csv(큰 오차 미리 알기), purchase.csv(구매 모의), lagged.csv(공식 값이 한 달 늦게 나온다고 볼 때), latest.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import dyn_ls as D

EXT_DAYS = (1, 5, 8, 10, 15, 20, 22, 23, 25, 28, 31)
MAIN_DAYS = (8, 15, 22, 28)
ALPHAS = (-0.5, -0.25, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25)
COSTS = {"낙관": 0.005, "기준": 0.015, "비관": 0.03}  # 한 달 미리 사 둘 때 드는 보관·이자·감모(가정값, 실측 아님)


def ape(pred, actual) -> np.ndarray:
    return np.abs(np.exp(np.asarray(pred, float) - np.asarray(actual, float)) - 1) * 100


def era(goal: pd.Series, livestock: bool) -> pd.Series:
    g = pd.PeriodIndex(goal, freq="M")
    if livestock:
        return pd.Series(np.where(g <= pd.Period("2022-07"), "~2022-07", "2022-08~"), index=goal.index)
    return pd.Series(np.select([g.year <= 2016, g.year <= 2021], ["~2016", "2017~2021"], "2022~2026"), index=goal.index)


def frames(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    """축산은 기준일을 늘려 다시 만들고, 농산물은 이미 만든 표를 쓴다. 두 표의 칸 이름을 맞춘다."""
    D.DAYS = EXT_DAYS
    ls, _ = D.load(args)
    ls = ls.assign(month=ls.month.astype(str), goal=ls.goal.astype(str), base=ls.oper, x=ls.mtd_w - ls.oper_now, now=ls["last"], ref=ls.oper, livestock=True)
    ls["month_actual"] = ls.groupby(["item", "month"]).actual.transform(lambda s: np.nan)  # 아래에서 채운다
    truth = ls[ls.k == 1].drop_duplicates(["item", "goal"]).set_index(["item", "goal"]).actual
    ls["month_actual"] = [truth.get((i, m), np.nan) for i, m in zip(ls["item"], ls.month)]
    cr = pd.read_parquet(args.out / "dyn_crops.parquet")
    cr = cr[cr.same_kind]  # 품종이 바뀌는 달은 주 채점과 같이 뺀다(그 달의 4차 후보는 다른 품종 값이다)
    cr = cr.assign(base=cr["H_0.0"], x=cr["H_1.0"] - cr["H_0.0"], now=cr["last"], ref=cr.oper_live, livestock=False)
    return ls, cr


def days(ls: pd.DataFrame) -> pd.DataFrame:
    rows = []
    t = ls.dropna(subset=["actual"]).assign(period=lambda d: era(d.goal, True))
    age = (pd.to_datetime(t.month) + pd.to_timedelta(np.minimum(t.on, pd.to_datetime(t.month).dt.days_in_month) - 1, unit="D") - pd.to_datetime(t.date)).dt.days
    t = t.assign(age=age)
    for (item, k, on, period), g in t[t.k.isin([0, 1, 2, 3, 6, 12])].groupby(["item", "k", "on", "period"]):
        rows.append({"item": item, "k": k, "on": on, "period": period, "n": len(g), "data_age_days": round(g.age.mean(), 2), "oper": ape(g.base, g.actual).mean(),
                     "now_price": ape(g.now, g.actual).mean(), "ma7": ape(g.ma7, g.actual).mean(), "mtd_05": ape(g.base + 0.5 * g.x, g.actual).mean(),
                     "last_05": ape(g.base + 0.5 * (g["last"] - g.oper_now), g.actual).mean()})
    return pd.DataFrame(rows).round(3)


def alphas(both: pd.DataFrame) -> pd.DataFrame:
    rows = []
    t = both[both.on.isin(MAIN_DAYS) & both.k.isin([1, 2, 3, 6, 12])].dropna(subset=["actual", "base", "x"])
    for (item, k, period), g in t.groupby(["item", "k", "period"]):
        rows.append({"item": item, "k": k, "period": period, "n": len(g)} | {f"alpha_{a}": ape(g.base + a * g.x, g.actual).mean() for a in ALPHAS})
    return pd.DataFrame(rows).round(3)


def metrics(both: pd.DataFrame) -> pd.DataFrame:
    """같은 줄에서 방법끼리 견준다. 급등락은 목표 달 공식 값이 기준 달 공식 값보다 얼마나 달라졌는가(산술 변화율)로 나눈다."""
    rows = []
    t = both[both.on.isin(MAIN_DAYS) & both.k.isin([1, 3, 6, 12])].copy()
    for (item, k, period), g in t.groupby(["item", "k", "period"]):
        methods = {"oper": g.ref, "now_price": g.now, "mtd_05": g.base + 0.5 * g.x} | ({} if g.livestock.iloc[0] or k > 3 else {"stack": g["stack"]})
        g = g.assign(**{f"p_{m}": v for m, v in methods.items()}).dropna(subset=["actual", *[f"p_{m}" for m in methods]])
        if len(g) < 12:
            continue
        move = np.exp(g.actual - g.month_actual) - 1
        groups = {"all": np.ones(len(g), bool)}
        if k == 1:
            groups |= {"up": move > 0, "down": move < 0} | {f"rise_{c}": move >= c / 100 for c in (10, 20, 30)} | {f"fall_{c}": move <= -c / 100 for c in (10, 20, 30)}
        for name, use in groups.items():
            use = np.asarray(use)
            if use.sum() < 5:
                continue
            a = np.exp(g.actual[use])
            for m in methods:
                e, p = ape(g[f"p_{m}"][use], g.actual[use]), np.exp(g[f"p_{m}"][use])
                top = np.sort(e)[::-1]
                rows.append({"item": item, "k": k, "period": period, "group": name, "method": m, "n": int(use.sum()), "goals": g.goal[use].nunique(), "mape": e.mean(), "median_ape": np.median(e),
                             "mae_won": np.abs(p - a).mean(), "rmse_won": np.sqrt(((p - a) ** 2).mean()), "wape": np.abs(p - a).sum() / a.sum() * 100,
                             "rmsle": np.sqrt(((g[f"p_{m}"][use] - g.actual[use]) ** 2).mean()), "p75": np.quantile(e, 0.75), "p90": np.quantile(e, 0.9), "p95": np.quantile(e, 0.95),
                             "p99": np.quantile(e, 0.99), "max": e.max(), "worst10": top[: max(1, len(e) // 10)].mean(), "worst5": top[: max(1, len(e) // 20)].mean()})
    return pd.DataFrame(rows).round(4)


EVENTS = {"up": 0.01, "up5": 0.05, "up10": 0.10, "down": -0.01, "down5": -0.05, "down10": -0.10}


def probabilities(ls: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """오를 확률 = 앞선 달들의 예측 오차를 이번 예측에 얹었을 때 지금 가격보다 높아지는 비율. 기준은 앞선 달들에서 그 일이 일어난 비율."""
    out = []
    t = ls[ls.on.isin(MAIN_DAYS) & (ls.k == 1)].sort_values(["item", "month", "on"])
    for item, g in t.groupby("item"):
        g = g.reset_index(drop=True)
        month, goal = pd.PeriodIndex(g.month, freq="M").astype("int64"), pd.PeriodIndex(g.goal, freq="M").astype("int64")
        change = (g.actual - g.now).to_numpy()
        for method, pred in {"oper": g.base.to_numpy(), "mtd_05": (g.base + 0.5 * g.x).to_numpy()}.items():
            resid = g.actual.to_numpy() - pred
            for m in np.unique(month):
                know = (goal < m) & np.isfinite(resid)
                if len(np.unique(month[know])) < 36:
                    continue
                for i in np.flatnonzero((month == m) & np.isfinite(change)):
                    future = pred[i] + resid[know] - g.now[i]
                    for event, cut in EVENTS.items():
                        hit = (lambda v: v > np.log1p(cut)) if cut > 0 else (lambda v: v < np.log1p(cut))
                        out.append({"item": item, "method": method, "goal": g.goal[i], "on": g.on[i], "event": event, "p": hit(future).mean(), "base_rate": hit(change[know]).mean(), "happened": float(hit(change[i]))})
    p = pd.DataFrame(out)
    brier = lambda d: pd.Series({"n": len(d), "goals": d.goal.nunique(), "happened": d.happened.mean(), "brier": ((d.p - d.happened) ** 2).mean(), "brier_base_rate": ((d.base_rate - d.happened) ** 2).mean(),  # noqa: E731
                                 "brier_coin": ((0.5 - d.happened) ** 2).mean(), "right_side": ((d.p > 0.5) == (d.happened > 0.5)).mean()})
    score = p.groupby(["item", "event", "method"]).apply(brier, include_groups=False).reset_index()
    score["skill_vs_base_rate"] = 1 - score.brier / score.brier_base_rate
    bins = p.assign(bin=(p.p * 5).clip(upper=4.999).astype(int) / 5).groupby(["item", "event", "method", "bin"]).agg(n=("p", "size"), said=("p", "mean"), happened=("happened", "mean")).reset_index()
    return score.round(4), bins.round(4)


def risk(both: pd.DataFrame) -> pd.DataFrame:
    """운영 예측이 크게 틀릴 달(앞선 오차의 상위 20%를 넘는 달)을 기준일의 신호로 미리 가려낼 수 있는가."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows = []
    t = both[both.on.isin(MAIN_DAYS) & (both.k == 1)].dropna(subset=["actual", "ref", "x"]).sort_values(["item", "month", "on"])
    for item, g in t.groupby("item"):
        err = np.abs(g.actual - g.ref)
        bar = err.expanding(60).quantile(0.8).shift(4)
        ok = bar.notna()
        big = (err > bar)[ok]
        if big.nunique() < 2:
            continue
        signals = {"gap_from_forecast": (g.mtd_w - g.oper_now).abs() if g.livestock.iloc[0] else g.x.abs(), "recent_3_days_vs_month": (g.ma3 - g.mtd_w).abs(), "last_vs_14_days": (g["last"] - g.ma14).abs()}
        for name, s in signals.items():
            rows.append({"item": item, "signal": name, "n": int(ok.sum()), "share_big": big.mean(), "roc_auc": roc_auc_score(big, s[ok]), "pr_auc": average_precision_score(big, s[ok])})
    return pd.DataFrame(rows).round(3)


def purchase(both: pd.DataFrame) -> pd.DataFrame:
    """22일에 다음 달 쓸 양을 지금 살지, 다음 달에 살지 고른다. 지금 사면 오늘 가격에 보관 비용을 얹고, 기다리면 다음 달 평균 가격을 낸다."""
    rows = []
    t = both[(both.on == 22) & (both.k == 1)].sort_values(["item", "month"])
    for item, g in t.groupby("item"):
        livestock = bool(g.livestock.iloc[0])
        best = g.base + 0.5 * g.x if livestock else g["stack"]
        g = g.assign(best=best).dropna(subset=["actual", "now", "ref", "normal", "best"]).reset_index(drop=True)
        mae = {c: (g.actual - g[c]).abs().expanding(24).mean().shift(1) for c in ("ref", "best")}
        for scenario, cost in COSTS.items():
            bar = np.log1p(cost)
            wait, early = np.exp(g.actual), np.exp(g.now) * (1 + cost)
            picks = {"A_다음 달에 삼": np.zeros(len(g), bool), "D_늘 지금 삼": np.ones(len(g), bool), "E_계절 규칙": (g.normal - g.now > bar).to_numpy(), "F_운영 예측": (g.ref - g.now > bar).to_numpy(),
                     "G_새 예측": (g.best - g.now > bar).to_numpy(), "H_새 예측+여유": (g.best - g.now > bar + mae["best"].fillna(np.inf)).to_numpy(), "Z_답을 미리 앎": (early < wait).to_numpy()}
            for name, now in picks.items():
                paid = np.where(now, early, wait)
                rows.append({"item": item, "new_forecast": "mtd_05" if livestock else "stack(4차)", "scenario": scenario, "cost_per_month_pct": cost * 100, "strategy": name, "months": len(g), "avg_price": paid.mean(),
                             "saving_pct": (1 - paid.sum() / wait.sum()) * 100, "worst_month_loss_pct": ((paid / wait - 1) * 100).max(), "loss_months_pct": (paid > wait).mean() * 100, "bought_early_pct": now.mean() * 100})
    return pd.DataFrame(rows).round(3)


def years(both: pd.DataFrame) -> pd.DataFrame:
    """다음 달 예측의 해마다 오차. 품목마다 같은 줄에서 견준다."""
    t = both[both.on.isin(MAIN_DAYS) & (both.k == 1)].dropna(subset=["actual", "ref", "x", "now"])
    t = t.assign(year=t.goal.str[:4].astype(int), oper=ape(t.ref, t.actual), now_price=ape(t.now, t.actual), mtd_05=ape(t.base + 0.5 * t.x, t.actual), stack=ape(t["stack"], t.actual))
    return t.groupby(["item", "year"]).agg(n=("oper", "size"), goals=("goal", "nunique"), oper=("oper", "mean"), now_price=("now_price", "mean"), mtd_05=("mtd_05", "mean"), stack=("stack", "mean")).reset_index().round(3)


def lagged(ls: pd.DataFrame, r4: Path) -> pd.DataFrame:
    """공식 월 가격이 한 달 늦게 나온다고 볼 때: 두 달 전까지만 아는 운영 예측으로 같은 보정을 한다(돼지, 정의가 공식과 같은 구간)."""
    base = pd.read_parquet(r4 / "base_monthly.parquet")
    path = base[base.series == "pork"].assign(cut=lambda d: d.cut.astype(str), month=lambda d: d.month.astype(str)).set_index(["cut", "month"]).oper
    t = ls[(ls["item"] == "pork") & (ls.k == 1) & ls.on.isin(MAIN_DAYS) & (ls["shift"] == 0)].dropna(subset=["actual"]).copy()
    two = (pd.PeriodIndex(t.month, freq="M") - 2).astype(str)
    t["old"], t["old_now"] = path.reindex(pd.MultiIndex.from_arrays([two, t.goal])).to_numpy(), path.reindex(pd.MultiIndex.from_arrays([two, t.month])).to_numpy()
    t = t.dropna(subset=["old", "old_now"]).assign(period=lambda d: era(d.goal, True))
    f = lambda g: pd.Series({"n": len(g), "oper": ape(g.base, g.actual).mean(), "mtd_05": ape(g.base + 0.5 * g.x, g.actual).mean(), "oper_month_late": ape(g.old, g.actual).mean(),  # noqa: E731
                             "mtd_05_month_late": ape(g.old + 0.5 * (g.mtd_w - g.old_now), g.actual).mean()})
    return t.groupby("period").apply(f, include_groups=False).reset_index().round(3)


def latest(both: pd.DataFrame) -> pd.DataFrame:
    """가장 최근 기준일의 예측. 범위와 확률은 검증하지 못해 싣지 않는다."""
    rows = []
    for item, g in both[both.k.isin([0, 1, 3, 6, 12])].groupby("item"):
        g = g[g.month == g.month.max()]
        g = g[g.on == 22]
        for r in g.to_dict("records"):
            new = r["base"] + 0.5 * r["x"] if r["livestock"] else r.get("stack", np.nan)
            won = lambda v: round(float(np.exp(v)), 0) if np.isfinite(v) else None  # noqa: E731
            rows.append({"item": item, "origin_month": r["month"], "origin_day": r["on"], "last_price_date": str(pd.Timestamp(r["date"]).date()), "now_price": won(r["now"]), "target": r["goal"], "k": r["k"],
                         "oper": won(r["ref"]), "new": won(new), "new_name": "mtd_05" if r["livestock"] else "stack(4차)", "new_vs_now_pct": round((np.exp(new - r["now"]) - 1) * 100, 1) if np.isfinite(new) else None,
                         "status": ("BACKTEST_PASSED" if r["k"] == 1 else "EXPERIMENTAL") if r["livestock"] else "4차 후보"})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    for name in ("data-dir", "new", "kmta", "r4"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    ls, cr = frames(args)
    keep = ["item", "month", "on", "date", "k", "goal", "base", "x", "now", "ma3", "ma7", "ma14", "mtd_w", "last", "normal", "actual", "month_actual", "livestock", "ref", "stack", "oper_now", "shift"]
    both = pd.concat([ls.reindex(columns=keep), cr.reindex(columns=keep)], ignore_index=True)
    both["period"] = np.where(both.livestock, era(both.goal, True), era(both.goal, False))
    main_days = both[both.on != 23]
    save = lambda t, name: t.to_csv(args.out / name, index=False)  # noqa: E731
    save(days(ls), "days.csv")
    save(alphas(main_days), "alpha_ext.csv")
    save(metrics(main_days), "metrics.csv")
    score, bins = probabilities(ls)
    save(score, "probabilities.csv")
    save(bins, "reliability.csv")
    save(risk(main_days), "risk.csv")
    save(purchase(both), "purchase.csv")
    save(years(main_days), "years.csv")
    save(lagged(ls, args.r4), "lagged.csv")
    save(latest(both), "latest.csv")


if __name__ == "__main__":
    main()
