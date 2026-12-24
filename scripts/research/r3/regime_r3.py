"""R3-REGIME: 시장 상태(부족·보통·과잉, 급변, 햇작물 전환)에 따라 오차가 어떻게 다른지 보고, 상태마다 따로 배운 릿지를 채점한다.

    python scripts/research/r3/regime_r3.py --data-dir data --r2 data/processed/research-r2 --out data/processed/research-r3

상태는 그날까지의 자료로만 정한다. 마르코프 전환 모형은 걸러 낸 확률(filtered)만 쓰고, 뒤의 자료가 들어가는 평활 확률은 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r2"))
sys.path.insert(0, str(Path(__file__).parent))
import daily as D  # noqa: E402
import judge3 as J3  # noqa: E402
import short_term as S  # noqa: E402

TARGETS = ("d7", "d14", "d30", "next_month")
DAYS = {"d7": 7, "d14": 14, "d30": 30, "next_month": 30}
TRANSITION = {"onion": (3, 4, 5), "garlic": (5, 6, 7), "apple": (7, 8, 9), "pear": (7, 8, 9)}
MIN_STATE, FIRST, LAST = 300, 2017, 2026
STATES = {0: "과잉(가격 낮음)", 1: "보통", 2: "부족(가격 높음)"}


def states(x: pd.DataFrame, item: str) -> pd.DataFrame:
    """날짜마다의 상태. 문턱은 그 전날까지의 분포에서 구한다."""
    low, high = (x.vs_normal.expanding(250).quantile(q).shift(1) for q in (0.25, 0.75))
    wild = x.vol30 > x.vol30.expanding(250).quantile(0.75).shift(1)
    level = np.where(x.vs_normal > high, 2, np.where(x.vs_normal < low, 0, 1))
    level = np.where(low.isna() | x.vs_normal.isna(), 1, level)
    return pd.DataFrame({"level": level, "wild": wild.to_numpy(), "transition": x.index.month.isin(TRANSITION[item])}, index=x.index)


def filtered_probability(price: pd.Series) -> pd.Series:
    """두 상태(변동이 큰·작은) 마르코프 전환 모형에서 '변동이 큰 상태'일 걸러 낸 확률.

    해마다 1월 1일에 그 전날까지의 자료로 모수를 맞추고, 그해에는 그 모수로 걸러 내기만 한다.
    """
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    r = price.diff().dropna() * 100
    out = pd.Series(np.nan, index=price.index)
    for year in range(FIRST, LAST + 1):
        past, upto = r[r.index < pd.Timestamp(year, 1, 1)], r[r.index < pd.Timestamp(year + 1, 1, 1)]
        if len(past) < 500:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit = MarkovRegression(past.to_numpy(), k_regimes=2, trend="c", switching_variance=True).fit(disp=False, maxiter=200)
                run = MarkovRegression(upto.to_numpy(), k_regimes=2, trend="c", switching_variance=True).filter(fit.params)
            except (ValueError, np.linalg.LinAlgError, RuntimeError):
                continue
        sigma = fit.params[-2:]
        p = pd.Series(run.filtered_marginal_probabilities[:, int(np.argmax(sigma))], index=upto.index)
        this = p.index.year == year
        out[p.index[this]] = p[this]
        if year == FIRST:  # 첫 해의 학습 자료에도 같은 모수의 걸러 낸 확률을 준다
            out[p.index[~this]] = p[~this]
    return out


def run(frames: dict[str, pd.DataFrame], target: str) -> pd.DataFrame:
    out = []
    for item, f in frames.items():
        for year in range(FIRST, LAST + 1):
            when = pd.Timestamp(year, 1, 1)
            train, test = f[S.learnable(f.index, f.y.to_numpy(), target, when)], f[f.index.year == year]
            if test.empty or len(train) < MIN_STATE:
                continue
            fit = lambda rows, cols: S.ridge_fit(rows[cols].to_numpy(), rows.y.to_numpy())  # noqa: E731
            whole = fit(train, S.FEATURES)
            move = whole(test[S.FEATURES].to_numpy())
            by_state = move.copy()
            for k in STATES:
                part, now = train[train.level == k], (test.level == k).to_numpy()
                if len(part) >= MIN_STATE and now.any():
                    by_state[now] = fit(part, S.FEATURES)(test.loc[now, S.FEATURES].to_numpy())
            cols = [*S.FEATURES, "p_wild"]
            ms = fit(train, cols)(test[cols].to_numpy()) if train.p_wild.notna().sum() >= MIN_STATE else move
            out.append(pd.DataFrame({"item": item, "target": target, "date": test.index, "now": test.now.to_numpy(),
                                     "actual": (test.now + test.y).to_numpy(), "last": test.now.to_numpy(), "ridge": test.now.to_numpy() + move,
                                     "regime_ridge": test.now.to_numpy() + by_state, "ms_ridge": test.now.to_numpy() + ms,
                                     "level": test.level.to_numpy(), "wild": test.wild.to_numpy(), "transition": test.transition.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def after_spike(price: pd.Series, item: str) -> dict:
    """30일에 15% 넘게 오른 뒤, 오르기 전 값과 꼭대기의 가운데 아래로 내려올 때까지의 날 수(설명용)."""
    before = pd.Series(D.at_or_before(price, price.index - pd.Timedelta(days=30)), index=price.index)
    spike = (price - before) > np.log(1.15)
    starts = price.index[spike & ~spike.shift(1, fill_value=False)]
    days = []
    for t in starts:
        mid = (price[t] + before[t]) / 2
        later = price[t:]
        fell = later.index[later < mid]
        days.append((fell[0] - t).days if len(fell) else np.nan)
    d = pd.Series(days, dtype=float)
    return {"item": item, "spikes": len(d), "median_days_until_half_back": d.median(), "share_back_within_30d": (d <= 30).mean() * 100,
            "share_still_high_after_60d": ((d > 60) | d.isna()).mean() * 100}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--r2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    days = {i: D.load(args.data_dir, i) for i in D.SERIES}
    state = {i: states(D.price_features(d), i).assign(p_wild=filtered_probability(d.price)) for i, d in days.items()}
    parts, judged = [], []
    for target in TARGETS:
        frames = {i: S.frame(d, i, target).join(state[i]) for i, d in days.items()}
        p = run(frames, target)
        parts.append(p)
        for item, g in p.groupby("item", sort=False):
            g = g.assign(goal=(g.date + pd.Timedelta(days=DAYS[target])).dt.to_period("M").astype(str))
            for base in ("last", "ridge"):
                methods = [m for m in ("ridge", "regime_ridge", "ms_ridge") if m != base]
                judged.append(J3.evaluate(g, DAYS[target], methods, base, "regime_ridge").assign(item=item, target=target))
    p = pd.concat(parts, ignore_index=True)
    p.to_parquet(args.out / "regime_r3.parquet", index=False)
    j = pd.concat(judged, ignore_index=True)
    order = ["REJECTED", "INCONCLUSIVE", "BACKTEST_PASSED"]
    final = j[j.primary].pivot_table(index=["item", "target"], columns="base", values="decision", aggfunc="first") \
        .apply(lambda r: min(r, key=order.index), axis=1).rename("final").reset_index()  # 현재 가격과 하나짜리 릿지를 모두 이겨야 한다
    j.round(4).to_csv(args.out / "regime_r3_judge.csv", index=False)
    final.to_csv(args.out / "regime_r3_final.csv", index=False)
    # 상태별 오차(설명): 일별 blend와 현재 가격, 운영 다음 달 예측
    old = pd.read_parquet(args.r2 / "short_term.parquet")
    old = old[old.target.isin(TARGETS)]
    rows = []
    for (item, target), g in old.groupby(["item", "target"]):
        g = g.join(state[item], on="date").dropna(subset=["actual"])
        g = g[g.date.dt.year >= 2022]
        for name, mask in (("과잉(가격 낮음)", g.level == 0), ("보통", g.level == 1), ("부족(가격 높음)", g.level == 2), ("급변", g.wild),
                           ("급변 아님", ~g.wild), ("햇작물 전환 달", g.transition), ("그 밖의 달", ~g.transition)):
            s = g[mask]
            if len(s):
                rows.append({"item": item, "target": target, "state": name, "n": len(s), "last": J3.ape(s["last"], s.actual).mean(),
                             "blend": J3.ape(s.blend, s.actual).mean()})
    mix = args.out / "monthly_mix.parquet"
    if mix.exists():
        m = pd.read_parquet(mix)
        m = m[(m.target == "next_calendar_month") & m.refresh & m.shown & m.oper.notna() & m.actual.notna() & (m.date.dt.year >= 2022)]
        for item, g in m.groupby("item"):
            g = g.join(state[item], on="date")
            for name, mask in (("과잉(가격 낮음)", g.level == 0), ("보통", g.level == 1), ("부족(가격 높음)", g.level == 2), ("급변", g.wild),
                               ("급변 아님", ~g.wild), ("햇작물 전환 달", g.transition), ("그 밖의 달", ~g.transition)):
                s = g[mask.fillna(False).astype(bool)]
                if len(s):
                    rows.append({"item": item, "target": "next_calendar_month(운영)", "state": name, "n": len(s),
                                 "last": J3.ape(s["last"], s.actual).mean(), "oper": J3.ape(s.oper, s.actual).mean(),
                                 "mix50": J3.ape(s.mix50, s.actual).mean()})
    pd.DataFrame(rows).round(3).to_csv(args.out / "regime_errors.csv", index=False)
    pd.DataFrame([after_spike(d.price, i) for i, d in days.items()]).round(1).to_csv(args.out / "regime_after_spike.csv", index=False)
    pd.set_option("display.width", 250)
    print(j[["item", "target", "base", "method", "n", "confirm_base", "confirm", "relative_gain", "better_years", "ci_high", "decision"]].round(3).to_string())
    print(final.to_string())
    print(pd.DataFrame(rows).pivot_table(index=["item", "state"], columns="target", values="blend").round(1).to_string())


if __name__ == "__main__":
    main()
