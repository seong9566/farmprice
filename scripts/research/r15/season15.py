"""A. 부족·과잉을 몇 달 전에 알 수 있나, 그리고 한 해 농사(연산)의 생산량을 알면 그 연산의 평균 가격이 얼마나 맞나.
-> detect15.csv, onionprod15.csv, season15.csv, season15_rows.csv
"""

import sys

import numpy as np
import pandas as pd
from common15 import HEAD, KO, OUT, R, W, P, ape, log, origin

sys.path.insert(1, str(R / "r11"))


def detect() -> None:
    """작년 같은 달보다 10% 넘게 적거나 많은 달을 h달 앞에서 맞혔나. 전망이 -5%(+5%)를 넘으면 '부족(과잉)'이라고 부른 것으로 친다."""
    rows = []
    for f, gs in (("herd15_pred", {"돼지 도축": ["pork"], "한우 도축": ["beef"]}), ("crop15_pred", {"양파 반입": ["onion"], "사과 반입": ["apple"], "배 반입": ["pear"], "깐마늘 반입": ["clove"], "31개 품목 반입": None})):
        d = pd.read_parquet(OUT / f"{f}.parquet")
        d["item"], d["g"] = d["item"].astype(str), d.g.astype(str)
        d = d[d.g.between(*HEAD) & d.y.notna() & d.m.notna() & d.naive_ly.notna()]
        a, p = d.y - d.naive_ly, d.m - d.naive_ly
        d = d.assign(a=a, p=p)
        for n, L in gs.items():
            q0 = d if L is None else d[d["item"].isin(L)]
            for h in (1, 3, 6, 9, 11):
                q = q0[q0.h == h]
                for k, sg in (("부족", -1), ("과잉", 1)):
                    ev, al = sg * q.a > np.log(1.1), sg * q.p > np.log(1.05)
                    if len(q) == 0:
                        continue
                    rows.append({"대상": n, "h": h, "종류": k, "달x품목": len(q), "사건": int(ev.sum()), "부른 횟수": int(al.sum()), "맞은 비율(%)": (ev & al).sum() / max(al.sum(), 1) * 100, "미리 잡은 비율(%)": (ev & al).sum() / max(ev.sum(), 1) * 100, "평소 비율(%)": ev.mean() * 100})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "detect15.csv", index=False)
    print(r[r.h.isin([1, 6, 11])].round(0).to_string())


def onion_production() -> None:
    import onionfc11 as F
    q = np.log(F.stats().q)
    rows = []
    for c in range(2011, 2027):
        if c not in q.index:
            continue
        act = q[c] - np.log(F.stats().q.loc[c - 5 : c - 1].mean())
        for m in range(-3, 8):                                                   # 전해 10월 ~ 그해 7월
            o = P(f"{c - 1}-12") + m
            v, sd, src = F.supply(c, origin(o))
            if np.isfinite(v) and src != "통계청 생산량":
                rows.append({"연산": c, "기준 달": o.month, "lead": 7 - m, "전망(평년비)": v, "실제(평년비)": act, "근거": src, "작년 그대로": q[c - 1] - np.log(F.stats().q.loc[c - 5 : c - 1].mean())})
    d = pd.DataFrame(rows)
    d["e"], d["e0"], d["e1"] = (d["전망(평년비)"] - d["실제(평년비)"]).abs(), d["실제(평년비)"].abs(), (d["작년 그대로"] - d["실제(평년비)"]).abs()
    r = d.groupby(["lead", "기준 달"]).agg(해=("e", "size"), 전망오차=("e", "mean"), 평년오차=("e0", "mean"), 작년오차=("e1", "mean"), 전망근거있음=("근거", lambda s: (s != "평년").mean())).reset_index()
    r["방향 맞힘(%)"] = [((z["전망(평년비)"] * z["실제(평년비)"]) > 0)[z.근거 != "평년"].mean() * 100 for _, z in d.groupby(["lead", "기준 달"])]
    for c in ("전망오차", "평년오차", "작년오차"):
        r[c] *= 100
    r.sort_values("lead", ascending=False).to_csv(OUT / "onionprod15.csv", index=False)
    d.to_csv(OUT / "onionprod15_rows.csv", index=False)
    print(r.sort_values("lead", ascending=False).round(1).to_string())


SEAS = {"onion": (7, 9, "양파:생산량"), "clove": (7, 11, "마늘:생산량"), "apple": (9, 10, "사과:생산량"), "pear": (9, 10, "배:생산량")}


def season() -> None:
    """연산 평균 가격(로그)의 전년비 = a + b·생산량 전년비. 앞 해들로만 a, b를 맞춘다(사전값 b = -1.5). 기준일은 새 물건이 나오기 직전 달 23일."""
    import onionfc11 as F
    k = pd.read_csv(W / "raw/kosis_r9/kosis_crop_area_production.csv")
    s0 = pd.read_parquet(W / "r13/series13.parquet", columns=["key", "date", "x"])
    out = []
    for i, (m0, n, name) in SEAS.items():
        s = s0[s0.key.astype(str) == {"apple": "apple_rep", "pear": "pear_rep"}.get(i, i)].set_index("date").x
        x = np.log(np.exp(s).groupby(s.index.to_period("M")).mean()).asfreq("M")
        q = k[k["item"].str.replace(" ", "") == name].drop_duplicates("period").set_index("period").value
        q = np.log(pd.to_numeric(q, errors="coerce"))
        q.index = q.index.astype(int)
        v = {c: x[P(f"{c}-{m0:02d}") : P(f"{c}-{m0:02d}") + n - 1] for c in range(2008, 2026)}
        v = pd.Series({c: np.log(np.exp(z).mean()) for c, z in v.items() if z.notna().sum() == n})
        dq, dv = q.diff(), v.diff()
        rep = {"onion": "onion", "clove": "clove", "apple": "apple_rep", "pear": "pear_rep"}[i]
        o_ = [P(f"{c}-{m0:02d}") - 1 for c in v.index]
        L = {}
        for h in range(1, n + 1):
            l = pd.read_parquet(W / f"r14/long_{h}.parquet")
            l = l[l["item"].astype(str) == rep]
            L[h] = pd.Series((l.p + l["tree|함께"]).to_numpy(), pd.PeriodIndex.from_ordinals(l.t.to_numpy() // 4 - 1970 * 12, freq="M"))
        for c, o in zip(v.index, o_):
            tr = pd.DataFrame({"x": dq, "y": dv}).loc[: c - 1].dropna()
            if len(tr) < 4 or c - 1 not in v.index:
                continue
            Z = np.column_stack([np.ones(len(tr)), tr.x])
            A = np.diag([1.0, 0.05])
            a, b = np.linalg.solve(Z.T @ Z + A, Z.T @ tr.y + A @ [0, -1.5])
            z = {"item": i, "연산": c, "actual": v[c], "작년": v[c - 1], "평년 3해": v.loc[c - 3 : c - 1].mean(), "실제 생산량(정보의 값)": v[c - 1] + a + b * dq.get(c, np.nan), "기울기": b}
            if i == "onion":
                e, _, src = F.supply(c, origin(o))
                z["관측 월보 전망"] = v[c - 1] + a + b * (e + np.log(F.stats().q.loc[c - 5 : c - 1].mean()) - np.log(F.stats().q[c - 1]))
                e, _, src = F.supply(c, origin(P(f"{c}-03")))
                z["석 달 더 앞의 면적 전망"] = v[c - 1] + a + b * (e + np.log(F.stats().q.loc[c - 5 : c - 1].mean()) - np.log(F.stats().q[c - 1]))
            m = [L[h].get(o, np.nan) for h in range(1, n + 1)]
            z["14차 장기 모델"] = np.log(np.mean(np.exp(m))) if np.isfinite(m).all() else np.nan
            out.append(z)
    d = pd.DataFrame(out)
    use = "관측 월보 전망"
    d["생산량+14차"] = (d[use].fillna(np.nan) + d["14차 장기 모델"]) / 2
    d["실제 생산량+14차"] = (d["실제 생산량(정보의 값)"] + d["14차 장기 모델"]) / 2
    d.to_csv(OUT / "season15_rows.csv", index=False)
    M = ["작년", "평년 3해", "14차 장기 모델", "석 달 더 앞의 면적 전망", use, "생산량+14차", "실제 생산량(정보의 값)", "실제 생산량+14차"]
    rows = []
    for i, g in d.groupby("item"):
        for n, z in (("2016~2025", g[g.연산 >= 2016]), ("2022~2025", g[g.연산 >= 2022])):
            z = z.dropna(subset=["14차 장기 모델"])
            r = {"item": i, "기간": n, "연산 수": len(z), **{m: ape(z[m], z.actual).mean() if z[m].notna().all() else np.nan for m in M}}
            rows.append(r)
            for m in M:
                if np.isfinite(r[m]):
                    log("A 연산 평균 가격", f"{i} {m}", n, "MAPE", r[m])
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "season15.csv", index=False)
    print(r.round(1).to_string())
    print(d[d["item"] == "onion"].round(2).to_string())


if __name__ == "__main__":
    detect()
    onion_production()
    season()
