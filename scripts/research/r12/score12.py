"""기존 여섯 품목의 12차 채점표(H1~H4). 모든 방법을 같은 줄·같은 정답에서 견준다.

    python scripts/research/r12/score12.py --part table     # r12/main12.parquet
    python scripts/research/r12/score12.py --part dev       # choice12.csv(고르는 기간만 봄). 대표 기간 점수를 보기 전에 만든다
    python scripts/research/r12/score12.py --part band|goals   # band12.csv(80% 범위), goals12.csv(목표 달성)
    python scripts/research/r12/score12.py --part head      # head12_{models,hypo,metrics,year,ablation}.csv, series12.csv

A      10차 최종(choice10의 칸별 방법)
mix12  A와 그 칸에 있는 새 재료(path12, tab12, liv12, r2, C11)의 단순 평균     mix12_nob  C11만 뺀 평균(행동의 몫)
r12    고르는 기간에 mix12가 A보다 1% 넘게 나은 칸은 mix12, 아니면 A. 한우는 mix12
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from common12 import DEV, HEAD, HERE, OUT, SIX, W, ape, full, holm, judge

NEW = ("path12", "tab12", "liv12", "r2", "C11")
D2T = {"D1": "d1", "D3": "d3", "D7": "d7", "D14": "d14", "D30": "d30", "A7": "a7", "A30": "a30", "NM": "m1", "M3": "m3", "M6": "m6"}
R2T = {"D1": "d1", "D3": "d3", "D7": "d7", "D14": "d14", "D30": "d30", "A7": "avg7", "A30": "avg30", "NM": "next_month"}
LONG = {"M3": 3, "M6": 6}


def attach(d: pd.DataFrame, e: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """새 재료를 붙인다. 날 단위 기간은 같은 날짜끼리, 달 단위 기간은 그날까지의 마지막 거래일 값(기준일이 주말·휴일이면 앞 장날의 예측을 쓴다)."""
    e = e[["item", "date", "target", *cols]].drop_duplicates(["item", "date", "target"])
    mon = d.name.isin(["NM", "M3", "M6"])
    a = d[~mon].merge(e, on=["item", "date", "target"], how="left")
    b = pd.merge_asof(d[mon].sort_values("date"), e[e.target.isin(["m1", "m3", "m6"])].sort_values("date"), on="date", by=["item", "target"], tolerance=pd.Timedelta(days=6))
    return pd.concat([a, b], ignore_index=True)


def table() -> pd.DataFrame:
    o = pd.read_parquet(W / "r10/old10_pred.parquet")
    o["date"] = o.date.fillna(o.origin)
    ch = pd.read_csv(HERE.parent / "r10/choice10.csv")
    c1 = ch[ch.space == "old"].set_index(["key", "target"]).final
    o["src12"] = [c1.get((i, n), "g10" if i == "beef" else "c10") for i, n in zip(o["item"], o.name)]
    pool = ch[ch.space == "pool"].set_index(["key", "target"]).final
    for n in o.name.unique():                                            # 한우 등 old 칸에 없는 것은 10차가 실전에 쓰는 칸
        i = (o["item"] == "beef") & (o.name == n)
        o.loc[i, "src12"] = c1.get(("beef", n), pool.get(("beef", n), "g10"))
    o.loc[(o["item"] == "beef") & o.name.isin(["NM", "M3", "M6"]), "src12"] = "o10"      # 한우 달 단위는 10차가 실전에 내는 값(o10). 11·12차 원장의 A와 같다
    o["A"] = np.nan
    for s in o.src12.unique():
        i = o.src12 == s
        o.loc[i, "A"] = o.loc[i, s] if s in o else np.nan
    o["A"] = o.A.fillna(o.c10)
    o["now"] = o.now.fillna(o.base_now) if "base_now" in o else o.now
    p = pd.read_parquet(W / "r10/pred10.parquet", columns=["key", "date", "target", "now", "y", "g10", "c10", "ma7"])
    p = p[p.key.isin(SIX)]
    x = p[p.target.isin(["d1", "d3", "d14"])].rename(columns={"key": "item"})       # old10에 없던 기간은 frame10 줄에서
    x = x.assign(name=x.target.str.upper(), A=np.where(x["item"].isin(["beef", "pork"]), x.g10, x.c10) + x.now, base=x.now, ma7=x.ma7 + x.now, actual=x.y + x.now, on=x.date.dt.day, goal=(x.date + pd.to_timedelta(x.target.str[1:].astype(int), "D")).dt.strftime("%Y-%m"))
    x = x.assign(c10=x.c10 + x.now, g10=x.g10 + x.now)
    o["goal"] = o.goal.fillna(o.block).astype(str)
    use = ["item", "name", "date", "on", "goal", "now", "actual", "A", "base", "last", "prior", "g8", "r9", "c10", "g10", "o10", "ma7"]
    d = pd.concat([o[o["item"].isin(SIX)][use], x[[c for c in use if c in x]]], ignore_index=True)
    d["target"] = d.name.map(D2T)
    d = attach(d, p.rename(columns={"key": "item", "now": "f_now", "g10": "f_g10", "c10": "f_c10"}), ["f_now", "f_g10", "f_c10"])
    core = np.where(d["item"].isin(["beef", "pork"]), d.f_g10, d.f_c10) + d.f_now
    mine = np.where(d["item"].isin(["beef", "pork"]), d.g10, d.c10)
    day = d.name.str[0].isin(["D", "A"])
    d["shift"] = np.where(day, d.now - d.f_now, mine - core)                       # 제공 가격과 계열 값의 차이를 옮김
    d["now"] = d.now.fillna(d.f_now + d["shift"])
    q = pd.read_parquet(OUT / "path12.parquet", columns=["key", "date", "target", "now", "path12"]).rename(columns={"key": "item"})
    d = attach(d, q.assign(path12=q.path12 + q.now), ["path12"])
    t = pd.concat([pd.read_parquet(f) for f in OUT.glob("tab_*_*.parquet")]).rename(columns={"key": "item"})
    d = attach(d, t, ["tab12"])
    day = d.name.str[0].isin(["D", "A"])
    ok = d["shift"].abs() < 0.05                                                  # 줄이 다른 달(제철 밖, 이은 값)은 새 재료를 쓰지 않는다
    for c in ("path12", "tab12"):
        d[c] = (d[c] + d["shift"]).where(ok)
    for f, c in (("", "liv12"), ("_plain", "liv12_plain")):
        v = pd.concat([pd.read_parquet(OUT / f"liv_{i}{f}.parquet") for i in ("beef", "pork")])
        v = v.assign(item=v.key, v=v.liv12, t_now=v.now)[["item", "date", "target", "v", "t_now"]]
        d = attach(d, v, ["v", "t_now"])
        day = d.name.str[0].isin(["D", "A"])
        d[c] = d.v - d.t_now + d.now.where(day | d.name.isin(["D1", "D3", "D14"]), d.t_now)
        d = d.drop(columns=["v", "t_now"])
    r = pd.concat([pd.read_parquet(W / f"r2/livestock_formal{s}.parquet") for s in ("", "_pork")])
    r["target"] = r.target.map({v: D2T[k] for k, v in R2T.items()})
    r = r.dropna(subset=["target"])[["item", "date", "target", "now", "ridge_heads"]].rename(columns={"now": "r_now"})
    d = attach(d, r, ["r_now", "ridge_heads"])
    day = d.name.str[0].isin(["D", "A"])
    d["r2"] = d.ridge_heads - d.r_now + d.now.where(day, d.r_now)
    c = pd.concat([pd.read_parquet(W / f"r11/head_{i}.parquet") for i in ("onion", "pork", "others")])
    c["name"] = c.k.map({1: "NM", 3: "M3", 6: "M6"})
    c = c.rename(columns={"origin": "date", "A": "A11", "C": "C11", "F": "F11", "D": "D11"})
    d = d.merge(c[["item", "date", "name", "A11", "C11", "F11", "D11"]].drop_duplicates(["item", "date", "name"]), on=["item", "date", "name"], how="left")
    X = d[["A", *NEW]]
    d["mix12"], d["mix12_nob"], d["n_new"] = X.mean(axis=1), X.drop(columns="C11").mean(axis=1), X[list(NEW)].notna().sum(axis=1)
    d["period"] = np.select([d.goal.between(*DEV), d.goal.between(*HEAD)], ["dev", "head"], "other")
    return d.drop(columns=["ridge_heads", "r_now", "f_g10", "f_c10", "f_now"]).dropna(subset=["actual", "A"])


def last22(g: pd.DataFrame, day: bool) -> pd.DataFrame:
    z = g[(g.on <= 22) & (g.on >= 12)].assign(_m=lambda v: v.date.dt.to_period("M"))
    return z.sort_values("date").drop_duplicates(["item", "name", "_m"], keep="last").drop(columns="_m")


def lastday(g: pd.DataFrame) -> pd.DataFrame:
    z = g[g.on >= 25].assign(_m=lambda v: v.date.dt.to_period("M"))
    return z.sort_values("date").drop_duplicates(["item", "name", "_m"], keep="last").drop(columns="_m")


def views(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    day = d.name.str[0].isin(["D", "A"])
    return {"모든 거래일": d[day], "23일 9시": last22(d, False), "말일": lastday(d)}


def main_view(n: str) -> str:
    return "모든 거래일" if n[0] in "DA" else "23일 9시"


def dev() -> None:
    d = pd.read_parquet(OUT / "main12.parquet")
    d = d[d.period == "dev"]
    v, rows = views(d), []
    for i in SIX:
        for n in D2T:
            g = v[main_view(n)]
            g = g[(g["item"] == i) & (g.name == n) & (g.n_new > 0)]
            if i == "pork":
                g = g[g.goal >= "2019-10"]
            if i == "beef":
                rows.append({"item": i, "target": n, "n": 0, "final": "mix12", "reason": "고르는 기간의 자료가 없어 계획대로 고정"})
                continue
            a, m = (ape(g[c], g.actual).mean() for c in ("A", "mix12")) if len(g) else (np.nan, np.nan)
            rows.append({"item": i, "target": n, "n": len(g), "dev_A": a, "dev_mix12": m, "gain_pct": (1 - m / a) * 100, "final": "mix12" if m < 0.99 * a else "A", "reason": "고르는 기간 이득 1% 초과" if m < 0.99 * a else "이득 1% 이하"})
    r = pd.DataFrame(rows)
    r.to_csv(HERE / "choice12.csv", index=False)
    print(r.round(3).to_string())


def add_final(d: pd.DataFrame) -> pd.DataFrame:
    c = pd.read_csv(HERE / "choice12.csv").set_index(["item", "target"]).final
    f = pd.Series([c.get(k, "A") for k in zip(d["item"], d.name)], d.index)
    return d.assign(r12=np.where(f == "mix12", d.mix12, d.A), final12=f)


def head() -> None:
    d = add_final(pd.read_parquet(OUT / "main12.parquet"))
    d.to_parquet(OUT / "main12_final.parquet")
    h = d[d.period == "head"]
    v = views(h)
    M = ["now", "ma7", "base", "last", "prior", "g8", "r9", "A", "F11", *NEW, "liv12_plain", "mix12_nob", "mix12", "r12"]
    mod, met, yr, hyp, abl = [], [], [], [], []
    for w, q in v.items():
        for (i, n), g in q.groupby(["item", "name"]):
            k = LONG.get(n, 1)
            cols = [m for m in M if m in g and g[m].notna().sum() > 0.3 * len(g)]
            for m in cols:
                z = g.dropna(subset=[m])
                j = judge(z[m], z.A, z.actual, z.goal, k) if m != "A" else {}
                mod.append({"view": w, "item": i, "target": n, "model": m, "n": len(z), "covered_pct": len(z) / len(g) * 100, "mape": ape(z[m], z.actual).mean(), "A_same_rows": ape(z.A, z.actual).mean(), **{c: j.get(c) for c in ("gain_pct", "ci_low", "ci_high", "p", "years_won", "worst10_cand", "worst10_ref", "raw_decision")}})
                if m in ("now", "A", "mix12", "r12", "r2", "liv12"):
                    met.append({"view": w, "item": i, "target": n, "model": m, **full(z[m], z.actual, z.now, z.goal)})
                if m in ("now", "base", "A", "r12"):
                    yr += [{"view": w, "item": i, "target": n, "model": m, "year": y, "n": len(s), "mape": ape(s[m], s.actual).mean()} for y, s in z.groupby(z.goal.str[:4])]
    mv = lambda i, n: v[main_view(n)][lambda t: (t["item"] == i) & (t.name == n)]
    for i in SIX:
        g = mv(i, "NM")
        hyp.append({"hypo": "H1", "item": i, "target": "NM", "cand_name": "r12", "ref_name": "A", **judge(g.r12, g.A, g.actual, g.goal)})
    for i in ("beef", "pork"):
        for n in ("D14", "D30", "A30"):
            for ref in ("A", "r2"):
                g = mv(i, n).dropna(subset=["r2"])
                hyp.append({"hypo": "H2", "item": i, "target": n, "cand_name": "r12", "ref_name": ref, **judge(g.r12, g[ref], g.actual, g.goal)})
        for n in ("D7", "D14", "D30", "A30", "NM"):
            g = mv(i, n).dropna(subset=["liv12", "liv12_plain"])
            hyp.append({"hypo": "H3", "item": i, "target": n, "cand_name": "liv12", "ref_name": "liv12_plain", **judge(g.liv12, g.liv12_plain, g.actual, g.goal)})
    for i in SIX:
        for n in ("NM", "M3", "M6"):
            g = mv(i, n).dropna(subset=["C11"])
            abl.append({"item": i, "target": n, "cand_name": "mix12(행동 포함)", "ref_name": "mix12_nob(행동 뺌)", **judge(g.mix12, g.mix12_nob, g.actual, g.goal, LONG.get(n, 1))})
            abl.append({"item": i, "target": n, "cand_name": "C11 단독", "ref_name": "A", **judge(g.C11, g.A, g.actual, g.goal, LONG.get(n, 1))})
    p = pd.read_parquet(OUT / "path12.parquet")                                    # H4: 63개 줄. 줄마다 평균을 낸 뒤 줄끼리 단순 평균
    p = p[p.y.notna()].assign(goal=lambda t: (t.date + pd.to_timedelta(t.target.map({"d14": 14, "d30": 30, "m1": 30, "d7": 7, "a7": 7, "a30": 30}), "D")).dt.strftime("%Y-%m"))
    p.loc[p.target == "m1", "goal"] = (p.date[p.target == "m1"].dt.to_period("M") + 1).astype(str)
    p = p[p.goal.between(*HEAD)]
    ser = []
    for t in ("d7", "a7", "d14", "d30", "a30", "m1"):
        g = p[p.target == t]
        g = g.assign(ea=ape(g.a10, g.y), ep=ape(g.path12, g.y))
        b = g.groupby(["key", "goal"])[["ea", "ep"]].mean()
        s = g.groupby("key")[["ea", "ep"]].mean()
        ser.append(s.assign(target=t).reset_index())
        m = b.reset_index().groupby("goal")[["ea", "ep"]].mean()                   # 달마다 줄 평균
        from common12 import boot

        lo, hi, pv = boot(m.index, m.ep - m.ea)
        yy = (m.ep - m.ea).groupby(m.index.str[:4]).mean()
        r = {"hypo": "H4" if t in ("d14", "d30", "m1") else "H4 참고", "item": f"가격 줄 {len(s)}개", "target": t, "cand_name": "path12", "ref_name": "직접 예측", "n": len(g), "months": len(m), "cand": s.ep.mean(), "ref": s.ea.mean(), "gain_pct": (1 - s.ep.mean() / s.ea.mean()) * 100, "ci_low": lo, "ci_high": hi, "p": pv, "years_won": f"{(yy < 0).sum()}/{len(yy)}", "worst10_cand": np.sort(g.ep)[-len(g) // 10:].mean(), "worst10_ref": np.sort(g.ea)[-len(g) // 10:].mean(), "series_won": f"{(s.ep < s.ea).sum()}/{len(s)}"}
        r["raw_decision"] = ("채택 후보" if r["gain_pct"] >= 5 else "작은 개선") if hi < 0 and (yy < 0).sum() * 2 > len(yy) and r["worst10_cand"] <= 1.05 * r["worst10_ref"] else "보류" if r["gain_pct"] > 0 else "기각"
        hyp.append(r)
    H = pd.DataFrame(hyp)
    H["p_holm"] = np.nan
    for x in ("H1", "H2", "H3", "H4"):
        i = H.hypo == x
        H.loc[i, "p_holm"] = holm(H.p[i])
    H["decision"] = np.where(H.raw_decision.isin(["채택 후보", "작은 개선"]) & ~(H.p_holm < 0.1), "보류", H.raw_decision)
    H["note"] = np.where((H["item"] == "beef") & H.cand_name.eq("r12"), "결과를 본 뒤 정한 조합. 확인이 아니다", "")
    H.loc[(H["item"] == "beef") & H.cand_name.eq("r12") & H.decision.isin(["채택 후보", "작은 개선"]), "decision"] = "보류(사후 조합)"
    for i in ("beef", "pork"):                                                       # H2는 A와 r2를 모두 이겨야 한다
        for n in ("D14", "D30", "A30"):
            k = H.index[(H.hypo == "H2") & (H["item"] == i) & (H.target == n)]
            both = H.loc[k, "raw_decision"].isin(["채택 후보", "작은 개선"]).all() and (H.loc[k, "p_holm"] < 0.1).all()
            H.loc[k, "note"] += "" if both else " / 둘 다 이겨야 하는 조건을 못 채움"
            if not both:
                H.loc[k, "decision"] = "H2 불성립"
    for n, x in {"models": mod, "metrics": met, "year": yr, "ablation": abl}.items():
        pd.DataFrame(x).to_csv(OUT / f"head12_{n}.csv", index=False)
    H.to_csv(OUT / "head12_hypo.csv", index=False)
    pd.concat(ser).to_csv(OUT / "series12_path.csv", index=False)
    print(H.drop(columns=["worst10_cand", "worst10_ref"]).round(3).to_string())


GOAL = {("onion", "NM"): (6.0, 5.0), ("clove", "NM"): (1.7, 1.5), ("apple", "NM"): (6.5, 5.0), ("pear", "NM"): (7.0, 5.5), ("beef", "NM"): (2.3, 2.0), ("pork", "NM"): (3.5, 3.0), ("beef", "D14"): (2.7, None), ("beef", "D30"): (2.8, None), ("beef", "A30"): (1.9, None), ("pork", "D14"): (5.0, None), ("pork", "A30"): (3.7, None)}
LAG = {"D1": 5, "D3": 7, "D7": 11, "D14": 18, "D30": 34, "A7": 11, "A30": 34}


def band() -> None:
    """80% 범위: 그날까지 정답이 확정된 줄의 남은 오차(최근 3년)에서 10%·90% 자리를 잡는다. 뽑는 해의 정답은 쓰지 않는다."""
    d = pd.read_parquet(OUT / "main12_final.parquet")
    v, rows, out = views(d), [], []
    for i in SIX:
        for n in D2T:
            g = v[main_view(n)]
            g = g[(g["item"] == i) & (g.name == n)].sort_values("date").reset_index(drop=True)
            known = g.date + pd.to_timedelta(LAG[n], "D") if n in LAG else (pd.PeriodIndex(g.date, freq="M") + int({"NM": 1}.get(n, n[1]))).to_timestamp(how="end").normalize() + pd.Timedelta(days=5)
            r, lo, hi = (g.actual - g.r12).to_numpy(), np.full(len(g), np.nan), np.full(len(g), np.nan)
            kn, dt = known.to_numpy() if hasattr(known, "to_numpy") else np.asarray(known), g.date.to_numpy()
            for m, idx in g.groupby(g.date.dt.to_period("M")).groups.items():
                st = np.datetime64(m.start_time)
                past = r[(kn < st) & (dt > st - np.timedelta64(1096, "D"))]
                past = past[np.isfinite(past)]
                if len(past) >= 20:
                    k = len(past)
                    lo[idx], hi[idx] = np.quantile(past, max(0, 0.1 - 0.4 / np.sqrt(k) * 0.1)), np.quantile(past, min(1, 0.9 + 0.4 / np.sqrt(k) * 0.1))
            q = g.assign(lo=g.r12 + lo, hi=g.r12 + hi)
            out.append(q[["item", "name", "date", "goal", "actual", "r12", "lo", "hi", "now"]])
            h = q[(q.period == "head") & q.lo.notna()]
            if len(h):
                rows.append({"item": i, "target": n, "n": len(h), "months": h.goal.nunique(), "cover80_pct": h.actual.between(h.lo, h.hi).mean() * 100, "width_pct": (np.exp(h.hi - h.r12) - np.exp(h.lo - h.r12)).mean() * 100})
    pd.concat(out).to_parquet(OUT / "band12.parquet")
    r = pd.DataFrame(rows)
    r["ok"] = r.cover80_pct.between(75, 85)
    r.to_csv(OUT / "band12.csv", index=False)
    print(r.round(1).to_string(), "\n75~85% 안:", r.ok.sum(), "/", len(r))


def goals() -> None:
    m = pd.read_csv(OUT / "head12_models.csv")
    t = pd.read_csv(OUT / "head12_metrics.csv")
    z = pd.read_parquet(OUT / "main12_final.parquet")
    gv, rows = views(z[z.period == "head"]), []
    for i in SIX:
        for n in D2T:
            q = m[(m.view == main_view(n)) & (m["item"] == i) & (m.target == n)]
            f = q[q.model == "r12"]
            if f.empty:
                continue
            full_ = q[(q.covered_pct > 99) & ~q.model.isin(["r12", "mix12", "mix12_nob", "liv12_plain"]) & ~q.model.isin(NEW)]
            b = full_.loc[full_.mape.idxmin()]
            tgt, far = GOAL.get((i, n), (b.mape * 0.9 if n in ("D1", "D3", "D7", "D14", "D30", "A7", "A30") else None, None))
            x = t[(t.view == main_view(n)) & (t["item"] == i) & (t.target == n)].set_index("model")
            nw = gv[main_view(n)]
            nw = nw[(nw["item"] == i) & (nw.name == n)].dropna(subset=["now"])
            rows.append({"item": i, "target": n, "view": main_view(n), "now_n": len(nw), "now": ape(nw.now, nw.actual).mean(), "r12_on_now_rows": ape(nw.r12, nw.actual).mean(), "A": q[q.model == "A"].mape.iloc[0], "best_old": b.model, "best_old_mape": b.mape, "r12": f.mape.iloc[0], "goal": tgt, "far_goal": far, "hit": bool(tgt is not None and f.mape.iloc[0] <= tgt), "A_already_hit": bool(tgt is not None and q[q.model == "A"].mape.iloc[0] <= tgt), "vs_A_pct": (1 - f.mape.iloc[0] / q[q.model == "A"].mape.iloc[0]) * 100, "vs_best_pct": (1 - f.mape.iloc[0] / b.mape) * 100, "direction": x.direction["r12"], "worst10_change_pct": (x.worst10["r12"] / x.worst10["A"] - 1) * 100, "jump20_change_pct": (x.mape_jump20["r12"] / x.mape_jump20["A"] - 1) * 100, "n_jump20": x.n_jump20["r12"]})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "goals12.csv", index=False)
    print(r.round(2).to_string(), "\n목표 달성", r.hit.sum(), "/", r.goal.notna().sum())


def compare() -> None:
    """지시문 9절의 비교표. 같은 줄에서만 견준다(빈 방법은 빈칸). r12가 '지금 가격 그대로'와 단순 계절보다 나은지도 따로 판정한다."""
    d = pd.read_parquet(OUT / "main12_final.parquet")
    o = pd.read_parquet(W / "r10/old10_pred.parquet", columns=["item", "name", "date", "origin", "season_half"])
    o["date"] = o.date.fillna(o.origin)
    d = d.merge(o.drop(columns="origin").drop_duplicates(["item", "name", "date"]), on=["item", "name", "date"], how="left")
    mk = pd.read_parquet(OUT / "market12_fc.parquet")
    mk = mk.rename(columns={"origin": "date"}) if "origin" in mk else mk
    if "k" in mk:
        mk["name"] = mk.k.map({1: "NM", 3: "M3", 6: "M6"})
    c = next(x for x in ("mkt12", "pred") if x in mk)
    d = d.merge(mk[["item", "name", "date", c]].drop_duplicates(["item", "name", "date"]).rename(columns={c: "mkt12"}), on=["item", "name", "date"], how="left")
    v, rows, sim = views(d[d.period == "head"]), [], []
    M = {"now": "지금 가격 그대로", "season_half": "단순 계절", "base": "운영 모델", "prior": "1~8차 최고(사후)", "r9": "9차", "A": "10·11차 최종", "r2": "2차 후속 릿지", "C11": "11차 행동 모델 C", "liv12": "축산 전용 머신러닝(새 자료)", "tab12": "TabPFN", "path12": "경로 맞춤", "mkt12": "가상 거래소", "mix12_nob": "12차 결합(행동 뺌)", "mix12": "12차 결합", "r12": "12차 최종"}
    for i in SIX:
        for n in D2T:
            for w in {main_view(n), "말일" if n in ("NM", "M3", "M6") else main_view(n)}:
                g = v[w]
                g = g[(g["item"] == i) & (g.name == n)]
                if g.empty:
                    continue
                r = {"view": w, "item": i, "target": n, "n": len(g), "months": g.goal.nunique()}
                for m, ko in M.items():
                    z = g.dropna(subset=[m])
                    r[ko] = ape(z[m], z.actual).mean() if len(z) >= 0.95 * len(g) else np.nan
                    if 0.2 * len(g) < len(z) < 0.95 * len(g):
                        r[ko + "*"] = f"{ape(z[m], z.actual).mean():.2f} (같은 줄의 12차 {ape(z.r12, z.actual).mean():.2f}, {len(z)}줄)"
                rows.append(r)
                if w == main_view(n):
                    for ref in ("now", "season_half"):
                        z = g.dropna(subset=[ref])
                        if len(z) > 24:
                            sim.append({"item": i, "target": n, "ref_name": M[ref], **judge(z.r12, z[ref], z.actual, z.goal, LONG.get(n, 1))})
    pd.DataFrame(rows).to_csv(OUT / "compare12.csv", index=False)
    s = pd.DataFrame(sim)
    s.to_csv(OUT / "simple12.csv", index=False)
    print(pd.DataFrame(rows).query("target=='NM'").round(2).dropna(axis=1, how="all").T.to_string())
    print(s[s.target.isin(["NM", "M3", "M6"])][["item", "target", "ref_name", "n", "cand", "ref", "gain_pct", "ci_low", "ci_high", "p", "years_won", "raw_decision"]].round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("table", "dev", "head", "band", "goals", "compare"), required=True)
    a = ap.parse_args()
    if a.part == "table":
        t = table()
        t.to_parquet(OUT / "main12.parquet")
        print(t.groupby(["item", "name"])[["A", *NEW, "liv12_plain"]].count().to_string(), file=sys.stdout)
    else:
        {"dev": dev, "head": head, "band": band, "goals": goals, "compare": compare}[a.part]()
