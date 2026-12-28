"""H3·H4: r7_stack의 지난 오차로 만든 범위·방향 확률·급등락 확률과, 오차 지표에 맞춰 낮춘 점 예측.

    python scripts/research/r7/unc7.py --out out/r7     # 약 2분. unc_day.parquet, unc_mon.parquet, coverage.csv, direction.csv, spike.csv, low.csv

달마다 1일에, 그날까지 정답이 나온 최근 36달의 로그 오차(정답 − 예측)만으로 분위수를 다시 잰다. 월 대상은 이번 달을 본 비율 세 구간마다 따로 잰다.
견주는 고정 폭은 같은 식이되 창을 두지 않은 전 기간 분위수다. 값은 로그 가격이다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import data7 as X
import score7 as S

WINDOW, LEAST = 36, 150
LEVELS = {50: (0.25, 0.75), 80: (0.10, 0.90), 90: (0.05, 0.95)}
BAND = {"clove": 0.015, "beef": 0.015}  # 보합의 폭. 나머지는 3%
SPIKE = {"onion": 0.10, "apple": 0.10, "pear": 0.10}  # 급등락의 문턱. 나머지는 5%


def cell(job: tuple) -> pd.DataFrame:
    """한 품목 × 대상. pred는 화면에 낼 값, ref는 '현재 가격'이다."""
    g, when = job
    g = g.sort_values(when).reset_index(drop=True)
    item = g["item"].iloc[0]
    LEAST = 24 if item == "bulb" else globals()["LEAST"]  # 통마늘은 한 달에 한 줄뿐이다
    band, spike = np.log1p(BAND.get(item, 0.03)), np.log1p(SPIKE.get(item, 0.05))
    e, origin, known, bucket = (g.actual - g.pred).to_numpy(float), g[when].to_numpy(), g.known.to_numpy(), g.bucket.to_numpy()
    move = (g.actual - g.ref).to_numpy(float)
    cls = np.where(move > band, 2, np.where(move < -band, 0, 1)).astype(float)
    cls[~np.isfinite(move)] = np.nan
    big = (np.abs(move) >= spike).astype(float)
    big[~np.isfinite(move)] = np.nan
    month, moy = pd.DatetimeIndex(origin).to_period("M"), pd.DatetimeIndex(origin).month
    out = {k: np.full(len(g), np.nan) for k in ("lo50", "hi50", "lo80", "hi80", "lo90", "hi90", "flo80", "fhi80", "p_up", "p_flat", "p_down", "p_spike", "p_spike_up", "p_spike_down",
                                                 "b_up", "b_flat", "b_down", "s_up", "s_flat", "s_down", "b_spike", "sigma")}
    for m in pd.period_range(month.min(), month.max(), freq="M"):
        start = m.to_timestamp().to_datetime64()
        seen = np.isfinite(e) & (known < start)
        recent = seen & (origin >= (m - WINDOW).to_timestamp().to_datetime64())
        for b in np.unique(bucket):
            test = (month == m) & (bucket == b) & np.isfinite(g.pred.to_numpy(float))
            if not test.any():
                continue
            hist, wide = e[recent & (bucket == b)], e[seen & (bucket == b)]
            if len(hist) < LEAST:  # 그 구간의 이력이 모자라면 구간을 나누지 않은 이력
                hist, wide = e[recent], e[seen]
            if len(hist) < LEAST:
                continue
            for level, (a, z) in LEVELS.items():
                out[f"lo{level}"][test], out[f"hi{level}"][test] = np.quantile(hist, a), np.quantile(hist, z)
            out["flo80"][test], out["fhi80"][test] = np.quantile(wide, 0.10), np.quantile(wide, 0.90)
            out["sigma"][test] = hist.std()
            gap = (g.pred.to_numpy(float) - g.ref.to_numpy(float))[test][:, None] + hist[None, :]  # 예측한 움직임 + 지난 오차
            out["p_up"][test], out["p_down"][test] = (gap > band).mean(axis=1), (gap < -band).mean(axis=1)
            out["p_spike_up"][test], out["p_spike_down"][test] = (gap >= spike).mean(axis=1), (gap <= -spike).mean(axis=1)
            past = seen & np.isfinite(cls)
            if past.sum() >= LEAST:  # 기준율: 지난 빈도. 계절 규칙: 지난 해들의 같은 달 빈도
                for j, name in enumerate(("down", "flat", "up")):
                    out[f"b_{name}"][test] = (cls[past] == j).mean()
                out["b_spike"][test] = big[past].mean()
                for mo in np.unique(moy[test]):
                    same, at = past & (moy == mo), test & (moy == mo)
                    use = same if same.sum() >= 40 else past
                    for j, name in enumerate(("down", "flat", "up")):
                        out[f"s_{name}"][at] = (cls[use] == j).mean()
    out["p_flat"] = 1 - out["p_up"] - out["p_down"]
    out["p_spike"] = out["p_spike_up"] + out["p_spike_down"]
    t = g.assign(**out, cls=cls, big=big)
    for level in LEVELS:
        t[f"lo{level}"], t[f"hi{level}"] = t.pred + t[f"lo{level}"], t.pred + t[f"hi{level}"]
    t["flo80"], t["fhi80"] = t.pred + t.flo80, t.pred + t.fhi80
    t["r7_low"] = t.pred - t.sigma**2
    return t


def interval_score(lo: pd.Series, hi: pd.Series, y: pd.Series, alpha: float) -> pd.Series:
    """범위 점수(낮을수록 좋음). 로그 단위에 100을 곱해 대략 %로 읽는다."""
    return 100 * ((hi - lo) + 2 / alpha * (lo - y).clip(lower=0) + 2 / alpha * (y - hi).clip(lower=0))


def auc(score: np.ndarray, hit: np.ndarray) -> float:
    ok = np.isfinite(score) & np.isfinite(hit)
    s, h = score[ok], hit[ok].astype(bool)
    if h.sum() < 5 or (~h).sum() < 5:
        return np.nan
    rank = pd.Series(s).rank().to_numpy()
    return float((rank[h].sum() - h.sum() * (h.sum() + 1) / 2) / (h.sum() * (~h).sum()))


def summarize(t: pd.DataFrame, name: str, view: str) -> dict[str, list[dict]]:
    out = {"coverage": [], "direction": [], "spike": [], "low": []}
    item = t["item"].iloc[0]
    for period, q in t.groupby("period"):
        if period not in ("head", "other"):
            continue
        tag = {"item": item, "target": name, "view": view, "period": period}
        c = q.dropna(subset=["lo80", "actual"])
        if len(c):
            r = {**tag, "n": len(c), "blocks": c.block.nunique()}
            for level in LEVELS:
                r[f"cover{level}"] = ((c.actual >= c[f"lo{level}"]) & (c.actual <= c[f"hi{level}"])).mean() * 100
                r[f"width{level}_pct"] = ((np.exp(c[f"hi{level}"] - c[f"lo{level}"]) - 1) * 100).mean()
            r["score80"], r["fixed_cover80"] = interval_score(c.lo80, c.hi80, c.actual, 0.2).mean(), ((c.actual >= c.flo80) & (c.actual <= c.fhi80)).mean() * 100
            r["fixed_score80"] = interval_score(c.flo80, c.fhi80, c.actual, 0.2).mean()
            cover = ((c.actual >= c.lo80) & (c.actual <= c.hi80)).groupby(c.block).mean()
            pick = np.random.default_rng(0).integers(0, len(cover), (2000, len(cover)))
            r["cover80_low"], r["cover80_high"] = (np.quantile(cover.to_numpy()[pick].mean(axis=1), p) * 100 for p in (0.05, 0.95))
            out["coverage"].append(r)
        d = q.dropna(subset=["p_up", "cls", "b_up", "s_up"])
        if len(d):
            hit = np.column_stack([(d.cls == j) for j in range(3)]).astype(float)
            brier = lambda cols: float(((d[cols].to_numpy() - hit) ** 2).sum(axis=1).mean())  # noqa: E731
            mine, base, season = brier(["p_down", "p_flat", "p_up"]), brier(["b_down", "b_flat", "b_up"]), brier(["s_down", "s_flat", "s_up"])
            top = lambda cols: float((d[cols].to_numpy().argmax(axis=1) == d.cls.to_numpy()).mean() * 100)  # noqa: E731
            out["direction"].append({**tag, "n": len(d), "blocks": d.block.nunique(), "brier": mine, "brier_base_rate": base, "brier_season": season, "skill_vs_base": 1 - mine / base,
                                     "skill_vs_season": 1 - mine / season, "hit": top(["p_down", "p_flat", "p_up"]), "hit_base_rate": top(["b_down", "b_flat", "b_up"]),
                                     "hit_season": top(["s_down", "s_flat", "s_up"]), "share_up": hit[:, 2].mean() * 100, "share_flat": hit[:, 1].mean() * 100, "share_down": hit[:, 0].mean() * 100})
        s = q.dropna(subset=["p_spike", "big", "b_spike"])
        if len(s):
            mine, base = float(((s.p_spike - s.big) ** 2).mean()), float(((s.b_spike - s.big) ** 2).mean())
            out["spike"].append({**tag, "n": len(s), "blocks": s.block.nunique(), "events_pct": s.big.mean() * 100, "event_blocks": s.block[s.big == 1].nunique(), "brier": mine, "brier_base_rate": base,
                                 "skill_vs_base": 1 - mine / base if base > 0 else np.nan, "auc": auc(s.p_spike.to_numpy(), s.big.to_numpy()),
                                 "mean_p_when_event": s.p_spike[s.big == 1].mean() * 100, "mean_p_when_calm": s.p_spike[s.big == 0].mean() * 100})
        w = q.dropna(subset=["r7_low", "actual"])
        if len(w):
            a, b = X.ape(w.pred, w.actual), X.ape(w.r7_low, w.actual)
            lo, hi = S.block_ci(w.block.to_numpy(), b - a)
            out["low"].append({**tag, "n": len(w), "blocks": w.block.nunique(), "mape": a.mean(), "mape_low": b.mean(), "change": b.mean() - a.mean(), "ci_low": lo, "ci_high": hi,
                               "mean_shift_pct": ((np.exp(-w.sigma**2) - 1) * 100).mean(), "bias_pct": (np.exp(w.pred - w.actual) - 1).mean() * 100,
                               "bias_low_pct": (np.exp(w.r7_low - w.actual) - 1).mean() * 100})
    return out


def annual_low(out: Path) -> list[dict]:
    """연간(12월 초) 운영 예측에 같은 식을 쓴다. σ는 그 전해 10월까지 정답이 나온 과거 12월 초 예측의 로그 오차."""
    a = pd.read_parquet(out / "ann7.parquet").dropna(subset=["actual"])
    a["year"], rows = a.month.str[:4].astype(int), []
    for item, g in a.groupby("item", sort=False):
        low = pd.Series(np.nan, g.index)
        for y in sorted(g.year.unique()):
            past = g[(g.year <= y - 2) | ((g.year == y - 1) & (g.month.str[5:].astype(int) <= 10))]
            if len(past) >= 24:
                low[g.year == y] = g.oper[g.year == y] - (past.actual - past.oper).std() ** 2
        w = g.assign(low=low).dropna(subset=["low"])
        if len(w):
            e0, e1 = X.ape(w.oper, w.actual), X.ape(w.low, w.actual)
            lo, hi = S.block_ci(w.year.to_numpy(), e1 - e0)
            rows.append({"item": item, "target": "ANN", "view": "12월 초", "period": f"{w.year.min()}-{w.year.max()}", "n": len(w), "blocks": w.year.nunique(), "mape": e0.mean(), "mape_low": e1.mean(),
                         "change": e1.mean() - e0.mean(), "ci_low": lo, "ci_high": hi, "mean_shift_pct": ((np.exp(w.low - w.oper) - 1) * 100).mean(),
                         "bias_pct": (np.exp(w.oper - w.actual) - 1).mean() * 100, "bias_low_pct": (np.exp(w.low - w.actual) - 1).mean() * 100})
    return rows


def frames(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_parquet(out / "day7_pred.parquet")
    span = d.target.str.lstrip("davg").astype(int)
    d["block"] = (d.date + pd.to_timedelta(span, unit="D")).dt.to_period("M").astype(str)
    d["period"] = pd.concat([S.period_of(i, g.block) for i, g in d.groupby("item")]).reindex(d.index)
    d.loc[~d.same.astype(bool), "period"] = ""
    d = d.assign(pred=d.r7_stack, ref=d.now, bucket=0)
    m = pd.read_parquet(out / "mon7_pred.parquet")
    m["block"] = m.goal
    m["period"] = pd.concat([S.period_of(i, g.block) for i, g in m.groupby("item")]).reindex(m.index)
    m.loc[m["item"].isin(X.LIVE) & (m.definition == "B"), "period"] = ""
    m.loc[(m["item"] == "beef") & (m.goal < "2023-04"), "period"] = ""
    s = m.s if "s" in m else pd.Series(np.nan, m.index)
    m = m.assign(pred=m.r7_served, ref=m["last"].fillna(m.base_now) if "last" in m else m.base_now, bucket=np.where(m.comparable.astype(bool) & s.notna(), np.minimum((s.fillna(0) * 3).astype(int), 2), -1))
    m.loc[m["item"] == "bulb", "ref"] = m.month_last
    return d, m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    d, m = frames(args.out)
    keep_d = ["item", "target", "date", "known", "actual", "now", "pred", "ref", "bucket", "block", "period"]
    keep_m = ["item", "k", "month", "on", "origin", "goal", "known", "actual", "base", "pred", "ref", "bucket", "block", "period", "comparable"]
    with ProcessPoolExecutor(4) as pool:
        day = list(pool.map(cell, [(g[keep_d], "date") for _, g in d.groupby(["item", "target"], sort=False)]))
        mon = list(pool.map(cell, [(g[keep_m], "origin") for _, g in m.groupby(["item", "k"], sort=False)]))
    tables = {"coverage": [], "direction": [], "spike": [], "low": []}
    for t in day:
        for k, v in summarize(t, S.DAY_NAME[t.target.iloc[0]], "all").items():
            tables[k] += v
    for t in mon:
        name = S.MON_NAME[int(t.k.iloc[0])]
        last = pd.PeriodIndex(t.month, freq="M").days_in_month
        for view, part in (("all", t), ("d23", t[t.on == 23]), ("eom", t[t.on.to_numpy() == np.asarray(last)])):
            if len(part) and (view == "all" or t["item"].iloc[0] != "bulb"):
                for k, v in summarize(part, name, view).items():
                    tables[k] += v
    tables["low"] += annual_low(args.out)
    pd.concat(day, ignore_index=True).to_parquet(args.out / "unc_day.parquet", index=False)
    pd.concat(mon, ignore_index=True).to_parquet(args.out / "unc_mon.parquet", index=False)
    for k, v in tables.items():
        pd.DataFrame(v).round(4).to_csv(args.out / f"{k}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300)
    c = pd.DataFrame(tables["coverage"])
    print(c[(c.period == "head") & c["view"].isin(["all"])][["item", "target", "n", "blocks", "cover50", "cover80", "cover90", "cover80_low", "cover80_high", "width80_pct", "score80", "fixed_cover80", "fixed_score80"]].round(1).to_string())


if __name__ == "__main__":
    main()
