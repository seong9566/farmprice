"""R5-DYN: 돼지·한우의 당월 일별 경락가로 운영 월 예측을 고친다.

    python scripts/research/r5/dyn_ls.py inputs --data-dir data --new dl --kmta data/raw/kmta_daily --r4 <4차 결과> --out out/r5
    (Chronos-2가 든 환경) python scripts/research/r5/dyn_ls.py ai --out out/r5
    python scripts/research/r5/dyn_ls.py build --data-dir data --new dl --kmta data/raw/kmta_daily --r4 <4차 결과> --out out/r5

목표 달 t+k(k=0은 이번 달 남은 기간)마다 기준일(8·15·22·28일, 재현용 23일)까지 나온 값만 쓴다. 배우는 계수는 목표 달이
기준 달보다 앞선 예측에서만 구한다. 계획은 docs/research/round5/RESEARCH_PLAN_R5.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r4"), str(HERE.parent / "r3"), str(HERE.parent / "r2")]

ITEMS, DAYS, AHEAD = ("pork", "beef"), (8, 15, 22, 23, 28), 12
ALPHAS = [round(0.1 * i, 1) for i in range(11)]
SMALL = 0.2  # 마릿수가 최근 60거래일 중앙값의 이 비율에 못 미치는 날은 뺀다(3차에서 정한 값)
STALE = 5  # 마지막 거래일이 기준일보다 이만큼 넘게 묵었으면 예측하지 않는다
MIN_LEARN, PRIOR_N = 24, 24
Q_SHARE = (0.35, 0.65, 0.9)


MID = {"pork": ("2015-02-01", "2019-06-30"), "beef": ("2015-03-01", "2022-12-31")}  # 축평원 '전체'(돼지는 박피, 소는 육우를 함께 셈)를 쓰는 구간


START = "2010-10-01"  # 운영 예측을 되살릴 수 있는 첫 달 바로 앞. 이보다 앞선 일별은 받아만 두고 이번 채점에는 쓰지 않는다


def daily(args, item: str) -> pd.DataFrame:
    """세 구간을 잇되 값은 섞지 않는다. old는 협회 화면(돼지 탕박, 한우 전체), mid는 축평원 '전체', new는 축평원 공식 정의(돼지 탕박, 한우 거세).

    구간마다 정의가 달라 수준이 다르다. 공식 정의와 같은 돼지 old·new만 수준 그대로 쓰고, 나머지는 prepare에서 지난달 비율로 맞춘다."""
    import fetch_kmta_daily as K
    import livestock_r3 as L3

    first, last = map(pd.Timestamp, MID[item])
    ekape = lambda folder, era: L3.series(L3.raw(folder / item), item)[["won", "heads"]].rename(columns={"won": "price"}).assign(era=era)  # noqa: E731
    old, mid = K.load(args.kmta, item).assign(era="old"), ekape(args.data_dir / "raw/ekape_auction", "mid")
    old = old[(old.index >= START) & ((old.index < first) | (old.index > last))]
    d = pd.concat([old, mid[(mid.index >= first) & (mid.index <= last)], ekape(args.new, "new")]).sort_index()
    usual = d.groupby("era").heads.transform(lambda h: h.rolling(60, min_periods=20).median().shift(1))
    return d[~(d.heads < SMALL * usual)]


def origins(d: pd.DataFrame) -> pd.DataFrame:
    """기준일마다 그날까지의 당월 어림과 신호(로그)."""
    import official as O

    rows = []
    for month in pd.period_range(d.index[0], d.index[-1], freq="M"):
        before = d[d.index < month.to_timestamp()]
        for on in DAYS:
            day = min(month.to_timestamp() + pd.Timedelta(days=on - 1), month.end_time.normalize())  # 31은 말일
            g = d[(d.index >= month.to_timestamp()) & (d.index <= day)]
            past = d[(d.index <= day) & (d.era == g.era.iloc[-1])] if len(g) else g
            if g.empty or len(past) < 20 or (day - g.index[-1]).days > STALE:
                continue
            left = O.days_left(day)
            w = lambda x: np.average(x.price, weights=x.heads)  # noqa: E731
            weighted, last = w(g), g.price.iloc[-1]
            mean_heads = g.heads.mean()
            whole = (g.price @ g.heads + left * mean_heads * w(g.iloc[-3:])) / (g.heads.sum() + left * mean_heads)
            prev = before[before.index >= (month - 1).to_timestamp()]
            rest = d[(d.index > day) & (d.index <= month.end_time)]
            rows.append({"month": month, "on": on, "date": g.index[-1], "era": g.era.iloc[-1], "seen": len(g), "share": len(g) / (len(g) + left), "last": last,
                         "ma3": past.price.iloc[-3:].mean(), "ma7": past.price[past.index > day - pd.Timedelta(days=7)].mean(),
                         "ma14": past.price[past.index > day - pd.Timedelta(days=14)].mean(), "mtd": g.price.mean(), "mtd_w": weighted, "whole": whole,
                         "prev_all": w(prev) if len(prev) >= 10 and (prev.era == g.era.iloc[-1]).all() else np.nan,
                         "rest": w(rest) if len(rest) >= 2 and month < d.index[-1].to_period("M") else np.nan})
    return pd.DataFrame(rows)


SIGNALS = ("last", "ma3", "ma7", "ma14", "mtd", "mtd_w", "whole")


def pace(o: pd.DataFrame, actual: pd.Series) -> pd.DataFrame:
    """계절을 감안한 기대 누적: 앞선 다섯 해 같은 달·같은 기준일에 누적 평균이 월평균보다 얼마나 높거나 낮았는가."""
    o = o.assign(pace=o.mtd_w - actual)
    look = o.set_index(["month", "on"]).pace
    past = [[look.get((m - 12 * k, on), np.nan) for k in range(1, 6)] for m, on in zip(o.month, o.on)]
    o["usual_pace"] = [np.nanmean(p) if np.isfinite(p).sum() >= 3 else 0.0 for p in past]
    o["mean_pace"] = o.groupby("on").pace.transform(lambda s: s.shift(1).expanding(6).mean()).fillna(0.0)
    return o


def prepare(args, item: str, official: pd.Series, oper: pd.DataFrame) -> pd.DataFrame:
    """기준일 × 목표 달 한 줄. 정의가 공식과 다른 구간은 지난달의 공식 월 가격과 일별 평균의 비율로 수준을 맞춘다. 그때 이미 아는 값이다."""
    o = origins(daily(args, item))
    before = o.month.map(lambda m: official.get(m - 1, np.nan))
    same = (o.era == "new") | ((o.era == "old") & (item == "pork"))
    shift = np.where(same, 0.0, before - np.log(o.prev_all))
    o["shift"] = shift
    for c in SIGNALS:
        o[c] = np.log(o[c]) + shift
    o["rest"] = np.log(o.rest) + shift
    o = pace(o, o.month.map(official))
    path = oper.set_index(["cut", "month"])[["oper", "last", "normal"]]
    parts = []
    for k in range(AHEAD + 1):
        t = o.assign(k=k, goal=o.month + k)
        at = pd.MultiIndex.from_arrays([t.month - 1, t.goal])
        t["oper"], t["month_last"], t["normal"] = (path[c].reindex(at).to_numpy() for c in ("oper", "last", "normal"))
        t["oper_now"] = path.oper.reindex(pd.MultiIndex.from_arrays([t.month - 1, t.month])).to_numpy()
        t["actual"] = t.rest if k == 0 else t.goal.map(official)
        parts.append(t)
    return pd.concat(parts, ignore_index=True).assign(item=item).dropna(subset=["oper", "oper_now", *SIGNALS])


def load(args) -> tuple[pd.DataFrame, dict]:
    from farmprice.model import livestock as ls

    base = pd.read_parquet(args.r4 / "base_monthly.parquet")
    base = base.assign(cut=pd.PeriodIndex(base.cut, freq="M"), month=pd.PeriodIndex(base.month, freq="M"))
    panel = ls.build_panel(args.data_dir)
    official = {i: ls.log_prices(panel, i, "wholesale") for i in ITEMS}
    return pd.concat([prepare(args, i, official[i], base[base.series == i]) for i in ITEMS], ignore_index=True), official


def slope(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, prior: float = 0.5) -> float:
    """원점을 지나는 기울기. 앞선 표본의 크기만큼 prior 쪽으로 당기고 0~1.2로 막는다."""
    w = np.ones(len(x)) if w is None else w
    lam = PRIOR_N * np.mean(x**2) if len(x) else 1.0
    return float(np.clip((np.sum(w * x * y) + lam * prior) / (np.sum(w * x * x) + lam), 0, 1.2)) if len(x) else prior


def correct(g: pd.DataFrame) -> pd.DataFrame:
    """한 품목·한 k의 표에 방법마다 로그 예측을 더한다. 줄은 달 순서다."""
    g = g.sort_values(["month", "on"]).reset_index(drop=True)
    e = {c: (g[c] - g.oper_now).to_numpy() for c in SIGNALS}
    e["pace"] = e["mtd_w"] - g.usual_pace.to_numpy()
    e["mean_pace"] = e["mtd_w"] - g.mean_pace.to_numpy()
    base, y = g.oper.to_numpy(), (g.actual - g.oper).to_numpy()
    out = {"A_oper": base, "B_last": g["last"], "C_ma3": g.ma3, "D_ma7": g.ma7, "E_ma14": g.ma14, "F_mtd": g.mtd, "G_mtd_w": g.mtd_w, "whole": g.whole}
    out |= {f"H_{a:.1f}": base + a * e["mtd_w"] for a in ALPHAS}
    out |= {f"S_{c}": base + 0.5 * e[c] for c in ("last", "ma3", "ma7", "ma14", "mtd", "whole", "pace", "mean_pace")}
    keys = ("I_item", "J_by_day", "K_vol", "L_share", "M_trend", "N_bayes", "O_kalman", "P_level", "asym")
    new = {k: np.full(len(g), np.nan) for k in keys}
    x = e["mtd_w"]
    trend = (g.ma3 - g.mtd_w).to_numpy()
    size = pd.Series(np.abs(x)).expanding(30).median().shift(1).fillna(np.inf).to_numpy()
    share = np.digitize(g.share, Q_SHARE)
    month, goal = g.month.astype("int64").to_numpy(), g.goal.astype("int64").to_numpy()
    ok = np.isfinite(y)
    alpha_log = np.full(len(g), np.nan)
    for m in np.unique(month):
        now, know = month == m, ok & (goal < m)
        n = len(np.unique(month[know]))
        fit = lambda use: slope(x[use], y[use]) if n >= MIN_LEARN and use.any() else 0.5  # noqa: E731
        a = fit(know)
        alpha_log[now] = a
        new["I_item"][now] = base[now] + a * x[now]
        for i in np.flatnonzero(now):
            new["J_by_day"][i] = base[i] + fit(know & (g.on.to_numpy() == g.on[i])) * x[i]
            new["L_share"][i] = base[i] + fit(know & (share == share[i])) * x[i]
            big = abs(x[i]) > size[i]
            new["K_vol"][i] = base[i] + fit(know & ((np.abs(x) > size) == big)) * x[i]
            new["asym"][i] = base[i] + fit(know & ((x > 0) == (x[i] > 0))) * x[i]
        # 추세: 최근 3일이 누적보다 높은 만큼을 더한 두 변수 회귀(당김은 1.0×추세의 0.5)
        if n >= MIN_LEARN:
            z = np.column_stack([x[know], trend[know]])
            lam = PRIOR_N * np.diag(np.mean(z**2, axis=0))
            b = np.linalg.solve(z.T @ z + lam, z.T @ y[know] + lam @ np.array([0.5, 0.25]))
        else:
            b = np.array([0.5, 0.25])
        new["M_trend"][now] = base[now] + b[0] * x[now] + b[1] * trend[now]
        # 동적 베이즈: 오래된 달의 무게를 달마다 0.97배로 줄인다
        w = 0.97 ** (m - goal[know])
        new["N_bayes"][now] = base[now] + (slope(x[know], y[know], w) if n >= MIN_LEARN else 0.5) * x[now]
    # 칼만: 운영 오차가 u_t = φ u_{t-1} + 잡음이고 당월 누적은 관측 잡음(남은 비율에 비례)이 섞인 u_t를 보여 준다고 본다
    out |= new
    out["O_kalman"], out["alpha_kalman"] = kalman(g, x, y)
    out["P_level"] = base + 0.5 * (0.5 * (e["ma3"] + e["ma14"]) - 0.5 * g.usual_pace.to_numpy())
    out["alpha_I"] = alpha_log
    return g.assign(**out)


def kalman(g: pd.DataFrame, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """기준일마다 거르기만 한다(뒤를 보고 고치지 않음). 분산은 앞선 달에서만 잰다."""
    out, gain_log = np.full(len(g), np.nan), np.full(len(g), np.nan)
    months, k = g.month.astype("int64").to_numpy(), int(g.k.iloc[0])
    goal = g.goal.astype("int64").to_numpy()
    truth = (g.assign(m=months).groupby("m").apply(lambda d: d.month_actual.iloc[0] - d.oper_now.iloc[0], include_groups=False)).to_dict()
    for m in np.unique(months):
        past = np.array([truth[q] for q in sorted(truth) if q < m and np.isfinite(truth[q])])
        var_u = np.var(past[-60:]) if len(past) >= 12 else 0.05**2
        for i in np.flatnonzero(months == m):
            seen = [j for j in np.flatnonzero((months < m) & (g.on.to_numpy() == g.on[i])) if np.isfinite(truth[months[j]])]
            noise = np.mean([(x[j] - truth[months[j]]) ** 2 for j in seen]) if len(seen) >= 12 else 0.03**2
            gain = var_u / (var_u + noise)
            know = np.isfinite(y) & (goal < m)
            u = np.array([truth.get(q, np.nan) for q in months[know]])
            good = np.isfinite(u)
            phi = slope(u[good], y[know][good]) if len(np.unique(months[know][good])) >= MIN_LEARN else 0.5
            gain_log[i] = gain * phi
            out[i] = g.oper.iloc[i] + gain * phi * x[i]
    return out, gain_log


def reanchored(d: pd.DataFrame, official: dict, ai: pd.DataFrame) -> pd.Series:
    """당월 어림(whole)을 마지막 확정 월로 넣어 운영 식을 다시 돌린 값."""
    from farmprice.model import livestock as ls

    ai = ai.set_index(["item", "month", "on"])
    out = pd.Series(np.nan, index=d.index)
    for (item, month, on), g in d[d.k >= 1].groupby(["item", "month", "on"]):
        s = official[item]
        s = pd.concat([s[s.index < month], pd.Series({month: g.whole.iloc[0]})])
        try:
            p = ls.predict(s, item, month, month + AHEAD).set_index("month").log_price
        except ValueError:
            continue
        v = g.goal.map(p)
        if item == "pork":
            v = (v + ai.loc[(item, str(month), on), [f"h{k}" for k in g.k]].to_numpy(float)) / 2
        out[g.index] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["inputs", "ai", "build"])
    parser.add_argument("--out", type=Path, required=True)
    for name in ("data-dir", "new", "kmta", "r4"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step == "ai":
        from fm import chronos2

        t = pd.read_parquet(args.out / "dyn_ai_inputs.parquet")
        q = chronos2([np.asarray(x, np.float32) for x in t.history])
        t.drop(columns="history").join(pd.DataFrame(np.log(q), columns=[f"h{h}" for h in range(1, q.shape[1] + 1)])).to_parquet(args.out / "dyn_ai.parquet", index=False)
        return
    d, official = load(args)
    if args.step == "inputs":
        rows = []
        for (item, month, on), g in d[(d["item"] == "pork") & (d.k == 1)].groupby(["item", "month", "on"]):
            s = official[item]
            s = s[s.index < month]
            if len(s) >= 35:
                rows.append({"item": item, "month": str(month), "on": on, "history": np.append(np.exp(s.to_numpy()), np.exp(g.whole.iloc[0])).astype(np.float32)})
        pd.DataFrame(rows).to_parquet(args.out / "dyn_ai_inputs.parquet", index=False)
        print(len(rows))
        return
    d["month_actual"] = [official[i].get(m, np.nan) for i, m in zip(d["item"], d.month)]
    d = pd.concat([correct(g) for _, g in d.groupby(["item", "k"], sort=False)], ignore_index=True)
    d["reanchor"] = reanchored(d, official, pd.read_parquet(args.out / "dyn_ai.parquet"))
    d.loc[d.k == 0, "reanchor"] = d.whole
    d.assign(month=d.month.astype(str), goal=d.goal.astype(str)).to_parquet(args.out / "dyn_ls.parquet", index=False)
    print(d.groupby(["item", "k"]).month.agg(["min", "max", "size"]).head(3))


if __name__ == "__main__":
    main()
