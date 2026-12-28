"""8차: 기존 일곱 품목을 7차와 같은 줄·같은 정답·같은 규칙으로 채점한다.

    python scripts/research/r8/old8.py --out out/r8 --data-dir data
    → old_day.parquet, old_mon.parquet(개별 예측), old_scores.csv, old_verdicts.csv, old_table.csv, old_spike.csv, old_by_day.csv

- 7차 표(day7_pred, mon7_pred)에 8차 예측을 붙인다. prior = 7차 최종 선정(1~7차 최고 후보, final7.py의 규칙)을 서비스 값으로 채운 것.
- g8 = 전역 모델. 월 대상에서 목표 달의 조사 품종이 지금 거래되는 품종과 다르면 그 품종 줄의 g8, 거래되지 않으면 전환 모델 t8(사과·배), 그래도 없으면 운영 값.
- g8b = g8과 prior의 단순 평균.
- 판정은 7차 verdict와 같다: 공통 표본·대표 기간, 달 블록 부트스트랩 90% 구간, 해별 승패, Holm.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "r7"))
import data7 as X  # noqa: E402
import score7 as S  # noqa: E402

DAY = {"d7": "d7", "d30": "d30", "avg7": "a7", "avg30": "a30"}
VARIETY = {"apple": {8: "apple_tsugaru", 9: "apple_hongro", 10: "apple_hongro"}, "pear": {8: "pear_wonhwang"}}
REP = {"apple": "apple_rep", "pear": "pear_rep"}
KS = (1, 3, 6)
STALE = 7
SPIKE = {"onion": 0.10, "apple": 0.10, "pear": 0.10}
CANDS = ("g8", "g8b")


def choice_of(v: pd.DataFrame, item: str, name: str, mine: str) -> str:
    """7차 최종 선정의 열 이름."""
    v = v[v["view"] == "all"].set_index(["item", "target"])
    if (item, name) not in v.index:
        return "base"
    j = v.loc[(item, name)]
    return (mine if mine != "r7_served" else "r7_stack") if j.decision in ("CONFIRMED", "BETTER_NOT_SIG") else j.best_rival


def attach_day(d: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    q = p[p.key.isin(d["item"].unique()) & p.target.isin(DAY.values())][["key", "date", "target", "g8", "g8s", "p_up", "p_dn"]]
    q = q.assign(target=q.target.map({v: k for k, v in DAY.items()})).rename(columns={"key": "item", "g8": "c8", "g8s": "c8s"})
    d = d.merge(q, how="left", on=["item", "date", "target"])
    d["g8"], d["g8s"] = d.now + d.c8, d.now + d.c8s
    return d


def month_pred(m: pd.DataFrame, p: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """mon7의 줄마다 8차 예측(로그 가격)과 출처(src: g8 같은 품종, g8v 다른 품종 줄, t8 전환 모델)."""
    m = m.copy()
    m["g8"], m["src"] = np.nan, ""
    pm = p[p.target.isin(["m1", "m3", "m6"])].assign(k=lambda q: q.target.str[1:].astype(int), pred=lambda q: q.now + q.g8)
    origin, goal = pd.to_datetime(m.origin), pd.PeriodIndex(m.goal, freq="M")
    for item in m["item"].unique():
        if item == "bulb":
            continue
        rows = (m["item"] == item) & m.k.isin(KS)
        keys = np.array([VARIETY.get(item, {}).get(g.month, item) for g in goal[rows]])
        for key in np.unique(keys):
            idx = m.index[rows][keys == key]
            src = pm[pm.key == key].sort_values("date")
            days = pd.DatetimeIndex(np.sort(src.date.unique()))
            pos = days.searchsorted(origin[idx], side="right") - 1
            ok = pos >= 0
            last = days[np.maximum(pos, 0)]
            ok &= (origin[idx] - last).days.to_numpy() <= STALE
            kk = (goal[m.index.get_indexer(idx)].year - last.year) * 12 + goal[m.index.get_indexer(idx)].month - last.month
            look = src.set_index(["date", "k"]).pred
            val = look.reindex(pd.MultiIndex.from_arrays([last, kk])).to_numpy()
            val[~ok] = np.nan
            m.loc[idx, "g8"] = val
            m.loc[idx[np.isfinite(val)], "src"] = "g8" if key == item else "g8v"
        if item in REP:  # 목표 품종이 거래되지 않는 날: 전환 모델
            tt = t[t.rep == REP[item]]
            days = pd.DatetimeIndex(np.sort(tt.date.unique()))
            idx = m.index[rows & m.g8.isna()]
            if len(idx) == 0 or len(days) == 0:
                continue
            o, g = origin[m.index.get_indexer(idx)], goal[m.index.get_indexer(idx)]
            pos = days.searchsorted(o, side="right") - 1
            last = days[np.maximum(pos, 0)]
            ok = (pos >= 0) & ((o - last).days.to_numpy() <= STALE)
            keys = [VARIETY[item].get(x.month, item) for x in g]
            look = tt.set_index(["key", "date", "goal"]).t8
            val = look.reindex(pd.MultiIndex.from_arrays([keys, last, g.astype(str)])).to_numpy()
            val[~ok] = np.nan
            m.loc[idx, "g8"] = val
            m.loc[idx[np.isfinite(val)], "src"] = "t8"
    return m


def verdict(q: pd.DataFrame, cand: str, base: str, item: str, name: str, view: str, primary: bool) -> dict:
    c = q.dropna(subset=[cand + "_raw", "prior", base])
    head, other = c[c.period == "head"], c[c.period == "other"]
    if head.block.nunique() < 12:
        return {}
    e, ep, eb = (X.ape(head[k], head.actual) for k in (cand, "prior", base))
    lo, hi = S.block_ci(head.block.to_numpy(), e - ep)
    rel, rel_base = 1 - e.mean() / ep.mean(), 1 - e.mean() / eb.mean()
    won = pd.Series(e - ep, head.index).groupby(head.block.str[:4]).mean() < 0
    d = "TIE" if abs(rel) <= 0.01 else "CONFIRMED" if rel > 0 and hi < 0 and rel_base >= 0.05 else "BETTER_NOT_SIG" if rel > 0 else "WORSE"
    top = lambda v: np.sort(v)[-max(1, len(v) // 10):].mean()  # noqa: E731
    return {"item": item, "target": name, "view": view, "cand": cand, "primary": primary, "n": len(head), "blocks": head.block.nunique(), "base_mape": eb.mean(), "prior_mape": ep.mean(),
            "cand_mape": e.mean(), "gain_vs_prior_pct": rel * 100, "ci_low": lo, "ci_high": hi, "p": S.block_p(head.block.to_numpy(), e - ep), "years_won": int(won.sum()), "years": len(won),
            "top10_prior": top(ep), "top10_cand": top(e), "top10_gain_pct": (1 - top(e) / top(ep)) * 100,
            "other_prior": S.mape(other, "prior"), "other_cand": S.mape(other, cand), "other_blocks": other.block.nunique(), "decision": d}


def spikes(q: pd.DataFrame, item: str, name: str, ref: str) -> list[dict]:
    """정답을 본 뒤의 나눔: 기준일의 현재 가격에서 정답까지 문턱 넘게 움직인 줄."""
    cut = SPIKE.get(item, 0.05)
    h = q[(q.period == "head")].dropna(subset=["g8_raw", "prior", ref])
    move = np.expm1(h.actual - h[ref])
    out = []
    for side, seg in (("up", h[move > cut]), ("dn", h[move < -cut])):
        if seg.block.nunique() < 6:
            continue
        r = {"item": item, "target": name, "side": side, "share_pct": len(seg) / len(h) * 100, "blocks": seg.block.nunique(), "prior": S.mape(seg, "prior")}
        for c in ("g8", "g8b", "g8s"):
            if c in seg and seg[c].notna().all():
                r[c] = S.mape(seg, c)
                lo, hi = S.block_ci(seg.block.to_numpy(), X.ape(seg[c], seg.actual) - X.ape(seg.prior, seg.actual))
                r[c + "_ci_low"], r[c + "_ci_high"], r[c + "_gain_pct"] = lo, hi, (1 - r[c] / r["prior"]) * 100
        out.append(r)
    return out


def run(out: Path, data_dir: Path) -> dict[str, pd.DataFrame]:
    r7 = data_dir / "processed/research-r7"
    d, m, v7 = S.load_day(r7), S.load_mon(r7, data_dir), pd.read_csv(r7 / "verdicts.csv")
    p, t = pd.read_parquet(out / "pred8.parquet"), pd.read_parquet(out / "trans8.parquet")
    d = attach_day(d, p)
    m = month_pred(m, p, t)
    scores, verdicts, table, spike, days = [], [], [], [], []

    def cell(q, item, name, view, base, mine, primary, ref):
        choice = choice_of(v7, item, name, mine)
        ok = q.comparable.astype(bool) if "comparable" in q else pd.Series(True, q.index)
        q = q.assign(prior=(q[choice].where(ok).fillna(q[mine]) if choice in q else q[mine]).fillna(q[base]), g8_raw=q.g8)
        q = q.assign(g8b_raw=q.g8_raw, g8=q.g8.fillna(q.prior))  # 8차 값이 없는 줄은 기존 최고 값을 그대로 쓴다(서비스 표본)
        q = q.assign(g8b=np.where(q.g8_raw.notna(), (q.g8_raw + q.prior) / 2, q.prior))
        if "g8s" in q:
            q = q.assign(g8s=q.g8s.fillna(q.prior))
        for period in ("head", "other"):
            u = q[q.period == period]
            if u.block.nunique() >= 6:
                scores.extend(S.score_rows(u, [base, "prior", "g8", "g8b", "g8s"], item=item, target=name, view=view, sample="served", period=period, prior_method=choice))
                scores.extend(S.score_rows(u.dropna(subset=["g8_raw"]), [base, "prior", "g8", "g8b", "g8s"], item=item, target=name, view=view, sample="common", period=period, prior_method=choice))
        for cand in CANDS:
            r = verdict(q, cand, base, item, name, view, primary)
            if r:
                verdicts.append({**r, "prior_method": choice})
        if view == "all":
            spike.extend(spikes(q, item, name, ref))
        return q

    keep_d, keep_m = [], []
    for (item, target), g in d.groupby(["item", "target"], sort=False):
        name = S.DAY_NAME[target]
        keep_d.append(cell(g, item, name, "all", "now", "r7_stack", name in ("D7", "D30"), "now"))
    for (item, k), g in m.groupby(["item", "k"], sort=False):
        if item == "bulb" or k not in KS:
            continue
        name = S.MON_NAME[k]
        g = g.assign(ref=g["last"].fillna(g.month_last))
        month = pd.PeriodIndex(g.month, freq="M")
        first = g.on == g.groupby("month").on.transform(lambda s: s[g.loc[s.index, "date"].notna()].min() if g.loc[s.index, "date"].notna().any() else 1)
        view = {"all": g, "d23": g[g.on == 23], "eom": g[g.eom]}
        if k == 1:
            view |= {"first": g[first], **{f"d{x}": g[g.on == x] for x in (10, 15, 20, 25)}}
        for vname, part in view.items():
            q = cell(part, item, name, vname, "base", "r7_served", vname == "all", "ref")
            if vname == "all":
                keep_m.append(q)
                if k == 1:
                    h = q[q.period == "head"]
                    for on, u in h.groupby("on"):
                        days.append({"item": item, "on": on, "n": len(u), **{c: S.mape(u, c) for c in ("base", "prior", "g8", "g8b")}})
                    for src, u in h.groupby("src"):
                        scores.extend(S.score_rows(u, ["base", "prior", "g8", "g8b"], item=item, target=name, view="src:" + (src or "none"), sample="served", period="head", prior_method=""))
    v = pd.DataFrame(verdicts)
    key = v["item"] + "|" + v.target + "|" + v["view"] + "|" + v.cand
    v["holm_p"] = key.map(S.holm(dict(zip(key[v.primary], v.p[v.primary]))))
    s = pd.DataFrame(scores)
    # 첫 페이지 표의 재료: 서비스 표본·대표 기간
    h = s[(s["sample"] == "served") & (s.period == "head") & ~s["view"].str.startswith("src")]
    wide = h.pivot_table(index=["item", "target", "view", "prior_method"], columns="method", values="mape").reset_index()
    wide = wide.rename(columns={"now": "oper_now", "base": "oper"})
    return {"old_scores": s, "old_verdicts": v, "old_table": wide, "old_spike": pd.DataFrame(spike), "old_by_day": pd.DataFrame(days),
            "_day": pd.concat(keep_d, ignore_index=True), "_mon": pd.concat(keep_m, ignore_index=True)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    a = ap.parse_args()
    r = run(a.out, a.data_dir)
    cols_d = ["item", "target", "date", "block", "period", "now", "actual", "prior", "g8", "g8b", "g8s", "p_up", "p_dn"]
    cols_m = ["item", "month", "on", "origin", "k", "goal", "block", "period", "comparable", "src", "base", "actual", "prior", "g8", "g8b", "r7_served"]
    r.pop("_day")[cols_d].to_parquet(a.out / "old_day.parquet")
    r.pop("_mon")[cols_m].to_parquet(a.out / "old_mon.parquet")
    for name, table in r.items():
        table.round(4).to_csv(a.out / f"{name}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 40)
    v = r["old_verdicts"]
    print(v[v.primary][["item", "target", "cand", "blocks", "base_mape", "prior_method", "prior_mape", "cand_mape", "gain_vs_prior_pct", "ci_low", "ci_high", "years_won", "years", "top10_gain_pct", "other_prior", "other_cand", "holm_p", "decision"]].round(2).to_string())
