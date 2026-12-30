"""돼지 부위·통마늘·연간, 80% 범위, '언제부터 맞힐 수 있었나', 새 자료(온라인도매시장 호가) 시험.

    python scripts/research/r13/extra13.py cuts | bulb | annual | band | lead | online
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from common13 import B, KO, OUT, RAW, W, ape, full, holm, judge
from experts13 import stacker
from sklearn.linear_model import Ridge

D = pd.Timedelta(days=1)
FIVE = ["삼겹살", "목심", "앞다리", "뒷다리", "등심"]


def cuts() -> None:
    """부위 다섯: 10차의 낱개 방법들을 13차 '계속 배우는 결합'으로 섞는다. 벌점은 2023년까지로 고르고 2024년부터 한 번 채점."""
    c = pd.read_parquet(W / "r10/cut10_2026-11.parquet")
    cols = ["last", "mtd", "season", "passn", "pass", "mix", "ecm"]
    rows, keep = [], []
    for nm in ("월중(23일)", "월말"):
        v = c[c.target == "m1"].copy()
        v["om"] = v.date.dt.to_period("M")
        v = (v[v.date.dt.day <= 22] if nm.startswith("월중") else v).sort_values("date").drop_duplicates(["part", "om"], keep="last")
        v = v.dropna(subset=["c10"])
        v["ecm"] = v.ecm.fillna(v.mix)
        best = None
        for lam in (3.0, 10.0, 30.0, 100.0):
            p = pd.Series(np.nan, v.index)
            g = v.sort_values(["date", "part"]).rename(columns={"actual": "actual"})
            p[g.index] = stacker(g, cols, lam, None, 60)
            a = v.goal.between("2022-07", "2023-12") & v.part.isin(FIVE)
            s = ape(p[a], v.actual[a]).mean()
            if best is None or s < best[0]:
                best = (s, lam, p)
        v["r13"] = best[2]
        v["view"] = nm
        keep.append(v)
        for per, a, b in (("고르는 기간 2022-07~2023-12", "2022-07", "2023-12"), ("채점 2024-01~2026-11", "2024-01", "2026-11"), ("전체 2022-01~2026-11", *B)):
            z = v[v.goal.between(a, b) & v.actual.notna()]
            for part, g in [("다섯 부위", z[z.part.isin(FIVE)]), *[(p, z[z.part == p]) for p in FIVE]]:
                rows.append({"view": nm, "period": per, "part": part, "lam": best[1], **judge(g.r13, g.c10, g.actual, g.goal), "avg_half": ape((g.r13 + g.c10) / 2, g.actual).mean()})
    r = pd.DataFrame(rows)
    i = r.period.str.startswith("채점")
    r.loc[i, "p_holm"] = holm(r.p[i])
    r.to_csv(OUT / "cut13.csv", index=False)
    pd.concat(keep).drop(columns="om").to_parquet(OUT / "cut13_pred.parquet")
    print(r[r.part == "다섯 부위"].round(3).T.to_string(), "\n", r[i][["view", "part", "cand", "ref", "gain_pct", "p", "p_holm"]].round(2).to_string())


def bulb() -> None:
    """통마늘 다음 달: 현재 운영 예측이 남긴 오차를, 23일까지 아는 깐마늘 날마다의 값으로 줄일 수 있나."""
    a = pd.read_parquet(W / "r7/mon7_pred.parquet", columns=["item", "k", "month", "goal", "oper", "seas", "month_last", "actual", "known"])
    b = a[(a["item"] == "bulb") & (a.k == 1)].dropna(subset=["oper"]).sort_values("month").reset_index(drop=True)
    s = pd.read_parquet(OUT / "series13.parquet")
    x = s[s.key == "clove"].set_index("date").x.sort_index()
    m = x.groupby(x.index.to_period("M")).mean()
    f = []
    for r in b.itertuples():
        o = pd.Period(r.month, "M")
        day = o.start_time + 21 * D
        now, mtd = x[:day].iloc[-1], x[o.start_time:day].mean()
        f.append([now - mtd, now - m.get(o - 1, np.nan), now - m.get(o - 3, np.nan), r.seas - r.oper, r.month_last - r.oper])
    F = pd.DataFrame(f, b.index).fillna(0)
    b["date"] = [pd.Period(q, "M").start_time + 21 * D for q in b.month]
    b["known"] = pd.to_datetime(b.known)
    best = None
    for al in (0.01, 0.05, 0.2):
        p = b.oper.copy()
        for i in range(len(b)):
            h = b.index[(b.known < b.date[i]) & b.actual.notna()]
            if len(h) >= 30:
                e = (b.actual - b.oper)[h].clip(-0.2, 0.2)
                p[i] = b.oper[i] + Ridge(alpha=al, fit_intercept=False).fit(F.loc[h], e).predict(F.loc[[i]])[0]
        q = b.goal.between("2016-01", "2021-12")
        v = ape(p[q], b.actual[q]).mean()
        if best is None or v < best[0]:
            best = (v, al, p)
    b["r13"] = best[2]
    out = []
    for per, lo, hi in (("고르는 기간", "2016-01", "2021-12"), ("채점", *B)):
        z = b[b.goal.between(lo, hi) & b.actual.notna()]
        out.append({"period": per, "alpha": best[1], **judge(z.r13, z.oper, z.actual, z.goal), "last": ape(z.month_last, z.actual).mean()})
    r = pd.DataFrame(out)
    r.to_csv(OUT / "bulb13.csv", index=False)
    b.to_parquet(OUT / "bulb13_pred.parquet")
    print(r.round(3).T.to_string())


def annual() -> None:
    """연간: 네 가지 단순 예측과 현재 방식을, 정답이 나온 앞 해들의 성적(품목을 함께)으로 무게를 준다. 고른 값 없음(제곱 반비례)."""
    d = pd.read_parquet(W / "r12/annual12_pred.parquet").reset_index(drop=True)
    cols = ["oper", "last", "normal", "last_year", "avg4", "pool"]
    d["r13"] = np.nan
    for y in sorted(d.yr.unique()):
        a = d[(d.yr < y - 1) | ((d.yr == y - 1) & (d.mo <= 10))].dropna(subset=cols[:5])
        for i in d["item"].unique():
            z = d.index[(d.yr == y) & (d["item"] == i)]
            if a.yr.nunique() < 3 or not len(z):
                continue
            e = {c: 0.5 * ape(a[c].fillna(a.oper), a.actual).mean() + 0.5 * ape(a[c].fillna(a.oper), a.actual)[(a["item"] == i).to_numpy()].mean() for c in cols}
            w = pd.Series(e) ** -2.0
            P = d.loc[z, cols].apply(lambda c: c.fillna(d.loc[z, "oper"]))
            d.loc[z, "r13"] = (P * (w / w.sum())).sum(axis=1)
    g0 = d[d.r13.notna() & d["pool"].notna() & (d.yr >= 2017) & (d.month <= "2026-11")]
    rows = [{"item": KO.get(i, i), "period": per, **judge(g.r13, g.oper, g.actual, g.yr.astype(str) + "-01")} for i, q in g0.groupby("item") for per, g in (("2017~2026", q), ("2022~2026", q[q.yr >= 2022])) if len(g)]
    r = pd.DataFrame(rows)
    k = r.period == "2017~2026"
    r.loc[k, "p_holm"] = holm(r.p[k])
    r.to_csv(OUT / "annual13.csv", index=False)
    g0.to_parquet(OUT / "annual13_pred.parquet")
    print(r[["item", "period", "n", "cand", "ref", "gain_pct", "p", "p_holm", "years_won"]].round(2).to_string())


def band() -> None:
    """80% 범위: 그날까지 공개된 자기 오차의 10·90% 자리(최근 3년, 변동성으로 크기를 맞춤)."""
    rows, keep = [], []
    old = pd.read_parquet(W / "r12/band12.parquet")
    old["date"] = pd.to_datetime(old.date)
    fr = pd.read_parquet(OUT / "frame13.parquet", columns=["key", "date", "vol30"]).rename(columns={"key": "item"}).astype({"item": str}).sort_values("date")
    for t in ("D1", "D3", "D7", "D14", "D30", "A7", "A30", "NM", "M3", "M6"):
        d = pd.read_parquet(OUT / f"final_{t}.parquet", columns=["item", "date", "goal", "known", "now", "actual", "r13", "r12"])
        d["date"] = pd.to_datetime(d.date)
        d = pd.merge_asof(d.sort_values("date"), fr, on="date", by="item", tolerance=20 * D).sort_values(["item", "date"]).reset_index(drop=True)
        d["lo"], d["hi"] = np.nan, np.nan
        for i, g in d.groupby("item"):
            v = g.vol30.fillna(g.vol30.median()).clip(lower=1e-3).to_numpy() ** 0.5
            r, k, dt = ((g.actual - g.r13).to_numpy() / v), g.known.to_numpy(), g.date.to_numpy()
            lo, hi, last = np.full(len(g), np.nan), np.full(len(g), np.nan), None
            for j in range(len(g)):
                if t[0] in "DA" and j % 5 and last is not None:                         # 하루 단위 목표는 닷새마다 범위를 새로 잡는다
                    lo[j], hi[j] = last[0] * v[j], last[1] * v[j]
                    continue
                h = np.flatnonzero((k[:j] < dt[j]) & np.isfinite(r[:j]) & (dt[:j] > dt[j] - np.timedelta64(365 * (4 if t[0] in "NM" else 3), "D")))
                if len(h) >= 24:
                    n = len(h)
                    q = np.quantile(r[h], [max(0, 0.10 - 0.5 / n), min(1, 0.90 + 0.5 / n)])
                    last = q
                    lo[j], hi[j] = q[0] * v[j], q[1] * v[j]
            d.loc[g.index, "lo"], d.loc[g.index, "hi"] = g.r13.to_numpy() + lo, g.r13.to_numpy() + hi
        z = d[d.goal.between(*B) & d.actual.notna() & d.lo.notna()]
        keep.append(z.assign(target=t))
        o = old[(old.name == t)].merge(z[["item", "date"]], on=["item", "date"])
        for i, g in z.groupby("item"):
            q = o[o["item"] == i]
            c = ((g.actual >= g.lo) & (g.actual <= g.hi)).mean() * 100
            f = full(g.r13, g.actual, g.now)
            f12 = full(g.r12, g.actual, g.now)
            rows.append({"item": i, "target": t, "n": len(g), "cover80": c, "width_pct": (np.exp(g.hi) - np.exp(g.lo)).div(np.exp(g.r13)).mean() * 100, "cover80_r12": ((q.actual >= q.lo) & (q.actual <= q.hi)).mean() * 100 if len(q) else np.nan, "width_r12": (np.exp(q.hi) - np.exp(q.lo)).div(np.exp(q.r12)).mean() * 100 if len(q) else np.nan, "direction": f["direction"], "worst10": f["worst10"], "worst10_r12": f12["worst10"], "jump20": f["mape_jump20"], "jump20_r12": f12["mape_jump20"], "n_jump20": f["n_jump20"]})
    r = pd.DataFrame(rows)
    r["ok"] = r.cover80.between(75, 85)
    r["ok_r12"] = r.cover80_r12.between(75, 85)
    r.to_csv(OUT / "band13.csv", index=False)
    pd.concat(keep).to_parquet(OUT / "band13.parquet")
    print(r.pivot(index="item", columns="target", values="cover80").round(0).to_string(), "\n맞는 칸", r.ok.sum(), "/", len(r), "12차", r.ok_r12.sum(), "너비", r.width_pct.mean(), r.width_r12.mean(), "방향 75% 이상", (r.direction >= 75).sum())


def lead() -> None:
    """같은 목표일을 30·14·7·3·1일 전에 낸 예측을 나란히 놓고, 언제부터 5% 안으로 들어왔고 무엇이 달라졌나."""
    P = []
    for t, h in (("D30", 30), ("D14", 14), ("D7", 7), ("D3", 3), ("D1", 1)):
        d = pd.read_parquet(OUT / f"final_{t}.parquet", columns=["item", "date", "now", "actual", "r13"])
        d["date"] = pd.to_datetime(d.date)
        P.append(d.assign(goal=d.date + h * D, h=h))
    d = pd.concat(P).dropna(subset=["actual"])
    d["err"] = ape(d.r13, d.actual)
    n = d.groupby(["item", "goal"]).h.nunique()
    d = d.set_index(["item", "goal"]).loc[n[n == 5].index].reset_index()
    E = d.pivot_table(index=["item", "goal"], columns="h", values="err")[[30, 14, 7, 3, 1]]
    ok = E <= 5
    first = pd.Series(0, E.index)
    for h in (30, 14, 7, 3, 1):                                              # 그때부터 끝까지 5% 안에 머문 첫 시점
        rest = [k for k in (30, 14, 7, 3, 1) if k <= h]
        first = first.where(first > 0, np.where(ok[rest].all(axis=1), h, 0))
    q = E.assign(first=first).reset_index()
    q = q[(q.goal >= "2022-01-01")]
    q.to_parquet(OUT / "lead13.parquet")
    s = q.groupby("item")["first"].value_counts(normalize=True).unstack().fillna(0) * 100
    m = q.groupby("item")[[30, 14, 7, 3, 1]].mean().add_prefix("err_")
    # 예측을 고친 폭 가운데 '그 사이 값이 움직인 것'으로 설명되는 몫
    R, N = d.pivot_table(index=["item", "goal"], columns="h", values="r13"), d.pivot_table(index=["item", "goal"], columns="h", values="now")
    A = d.drop_duplicates(["item", "goal"]).set_index(["item", "goal"]).actual
    rows = []
    for a, b in ((30, 14), (14, 7), (7, 3), (3, 1)):
        for i in s.index:
            z = R.index.get_level_values(0) == i
            rv, mv = (R[b] - R[a])[z], (N[b] - N[a])[z]
            left = (A - R[a])[z]
            rows.append({"item": i, "from": a, "to": b, "err_from": E[a][z].mean(), "err_to": E[b][z].mean(), "revision_r2_price": float(np.corrcoef(rv, mv)[0, 1] ** 2), "revision_right_pct": float((np.sign(rv) == np.sign(left))[rv.abs() > 0.005].mean() * 100)})
    pd.DataFrame(rows).to_csv(OUT / "lead13_step.csv", index=False)
    s.columns = [f"first_{int(c)}" for c in s.columns]
    m.join(s).reset_index().to_csv(OUT / "lead13.csv", index=False)
    print(m.join(s).round(1).to_string(), "\n", pd.DataFrame(rows).groupby(["from", "to"])[["err_from", "err_to", "revision_r2_price", "revision_right_pct"]].mean().round(2).to_string())


def online() -> None:
    """온라인도매시장 상품정보(공공데이터포털 15151266, 이번에 새로 받음, 2025-07-31~2026-07-31): 등록 호가와 판매 가능 물량이 도매가를 앞서나."""
    from scipy.stats import spearmanr

    d = pd.read_csv(RAW / "online_market/online_items_20250731_20260731.csv.gz", low_memory=False)
    d = d.rename(columns={"판매단가": "won", "품목": "g", "품종": "v", "포장단위": "u", "판매가능수량": "q", "상품등록일자": "date"})
    kg = d.u.astype(str).str.replace(",", "").str.extract(r"([\d.]+)\s*(kg|g|톤|t)", expand=True)
    d["kg"] = kg[0].astype(float) * kg[1].map({"kg": 1, "g": 0.001, "톤": 1000, "t": 1000}).astype(float)
    d["p"] = d.won.astype(float) / d.kg
    d["date"] = pd.to_datetime(d.date)
    sel = {"onion": (d.g == "양파") & ~d.v.astype(str).str.contains("깐|자색"), "clove": (d.g == "마늘") & d.v.astype(str).str.contains("깐마늘 대서"), "apple": (d.g == "사과") & d.v.astype(str).str.contains("후지|부사|홍로|미얀마"), "pear": (d.g == "배") & d.v.astype(str).str.contains("신고")}
    s = pd.read_parquet(OUT / "series13.parquet")
    fc = pd.read_parquet(OUT / "final_D7.parquet", columns=["item", "date", "now", "actual", "r13"])
    fc["date"] = pd.to_datetime(fc.date)
    rows, rng = [], np.random.default_rng(13)
    for k, m in sel.items():
        z = d[m & d.p.between(100, 50000)]
        day = z.groupby("date").agg(ask=("p", "median"), q=("q", lambda v: pd.to_numeric(v, errors="coerce").clip(0, 1e4).sum()), n=("p", "size"))
        full_ = pd.date_range("2025-08-01", "2026-07-31")
        ask = np.log(z.assign(lp=np.log(z.p)).set_index("date").lp.sort_index().rolling("7D").median().groupby(level=0).last().pipe(np.exp)).reindex(full_).ffill(limit=5)
        qty = np.log1p(day.q.reindex(full_).fillna(0).rolling(7).sum())
        x = s[s.key == k].set_index("date").x.reindex(full_).ffill(limit=5)
        t = pd.DataFrame({"ask7": ask - ask.shift(7), "gap": (ask - x) - (ask - x).rolling(60, min_periods=20).mean(), "qty7": qty - qty.shift(7), "up7": x.shift(-7) - x})
        f = fc[fc["item"] == k].set_index("date")
        t["left7"] = (f.actual - f.r13).reindex(full_)
        for c in ("ask7", "gap", "qty7"):
            for y in ("up7", "left7"):
                q = t[[c, y]].shift(0).dropna()
                q = q.assign(**{c: t[c].shift(1).reindex(q.index)}).dropna()                 # 등록 다음 날부터 쓴다
                if len(q) < 60:
                    continue
                r0 = spearmanr(q[c], q[y])[0]
                pv = np.mean([abs(spearmanr(np.roll(q[c], rng.integers(20, len(q) - 20)), q[y])[0]) >= abs(r0) for _ in range(300)])
                rows.append({"item": k, "signal": {"ask7": "호가의 앞 7일 변화", "gap": "호가와 도매가의 벌어짐", "qty7": "판매 가능 물량의 앞 7일 변화"}[c], "goal": {"up7": "뒤 7일 가격 변화", "left7": "13차 7일 예측이 남긴 오차"}[y], "n": len(q), "listings": len(z), "spearman": r0, "p": max(pv, 1 / 300)})
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p)
    r.to_csv(OUT / "online13.csv", index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    {"cuts": cuts, "bulb": bulb, "annual": annual, "band": band, "lead": lead, "online": online}[sys.argv[1]]()
