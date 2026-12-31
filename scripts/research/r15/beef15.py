"""한우 코호트 모델(디지털 트윈의 한우 확장). 달마다 태어난 수송아지가 28~36달 뒤 거세우로 나오는 과정을 그대로 따라간다.

    python beef15.py       # beef15_pred.parquet, beef15.csv

자료: 월별 출생(성별, 2014~), 월별 도축(성별·월령별, 2014~), 모두 소 이력제. 공표는 도축 다음 달 20일, 출생 다음 달 20일로 본다.
거세 도축(g) = Σ_a 수송아지 출생(g-a) × 나이별 도축률 w_a × 달력 효과 × 최근 수준. w_a는 그날까지 끝난 도축으로만 맞춘다.
암소는 태어난 달로 정해지지 않으므로 herd15의 식(달력 + 작년비)을 쓴다.
"""

import numpy as np
import pandas as pd
from common15 import D, HEAD, OUT, RAW, P, ape, holm, judge, log, origin, state, without_top2
from herd15 import PRI, calx, ridge

N = RAW / "r15_newdata"
AGES = [*range(24, 37)]


def kills() -> pd.DataFrame:
    d = pd.read_csv(N / "cattle_slaughter_sex_age.csv", encoding="utf-8-sig")
    d = d[d.breed == "한우"].copy()
    d["m"] = pd.PeriodIndex(d.month.astype(str), freq="M")
    d["value"] = pd.to_numeric(d.value.astype(str).str.replace(",", ""), errors="coerce").fillna(0)
    return d


def calves(sex: str) -> pd.Series:
    z = {}
    for f in sorted((RAW / "herd_age/beef").glob("births_*.csv")):
        b = pd.read_csv(f, header=None, encoding="utf-8-sig", dtype=str)
        r = b[b[0] == "전국"].iloc[0]
        for j in range(1, b.shape[1]):
            if b.iloc[1, j] == "한우" and b.iloc[2, j] == sex:
                z[P(b.iloc[0, j].replace(". ", "-"))] = float(r[j].replace(",", ""))
    return pd.Series(z).sort_index().asfreq("M")


def run(start="2018-01", use_birth=True) -> pd.DataFrame:
    k = kills()
    B = calves("수")
    st = k[k.sex == "거세"]
    A = st[st.age != "전체"].assign(a=lambda x: x.age.str.extract(r"^(\d+)개월령$")[0]).dropna(subset=["a"])
    A = A.assign(a=A.a.astype(int)).pivot_table(index="m", columns="a", values="value")[AGES].asfreq("M")
    tot = st[st.age == "전체"].set_index("m").value.asfreq("M")
    if tot.isna().all() or tot.empty:
        tot = st[st.age != "전체"].groupby("m").value.sum().asfreq("M")
    S = np.log(tot)
    X = np.vstack([calx(m) for m in S.index])
    kn = pd.Series([(m + 1).start_time + 19 * D for m in S.index], S.index)
    ratio = pd.DataFrame({a: A[a] / B.shift(a).reindex(A.index) for a in AGES})         # 나이별 도축률
    out = []
    for o in pd.period_range(P(start), pd.Period("2026-12", "M"), freq="M"):
        day = origin(o)
        n = int((kn <= day).sum())
        l = S.index[n - 1]
        rt = ratio.loc[:l].iloc[-24:]
        w = rt.mean()
        full = w.notna()
        w = w.fillna(w[full].mean() * 0)                                    # 아직 끝난 코호트가 없는 나이는 0
        Bk = B[[(m + 1).start_time + 19 * D <= day for m in B.index]]
        def Q(g):
            v = [Bk.get(g - a, np.nan) for a in AGES]
            v = np.array(v, float)
            if use_birth:
                v = np.where(np.isfinite(v), v, np.nan)
                return float(np.log(np.nansum(v * w.to_numpy()))) if np.isfinite(v[w.to_numpy() > 0]).all() else np.nan
            return 0.0
        q = pd.Series([Q(m) for m in S.index[:n]], S.index[:n])
        r = S.iloc[:n] - q
        u = r.dropna().index
        if len(u) < 24:
            continue
        i = S.index.get_indexer(u)
        x = X[i]
        t = (np.arange(len(u)) - len(u) + 1) / 12
        m1 = np.column_stack([x - x.mean(0), t])
        ww = np.sqrt(0.5 ** (-t / 3))
        y = r[u].to_numpy()
        mu = np.average(y, weights=ww ** 2)
        b = ridge(m1 * ww[:, None], (y - mu) * ww, 0.05, np.r_[PRI["beef"], 0])
        res = y - mu - m1[:, :-1] @ b[:-1]
        lev = np.average(res[-6:], weights=[1, 1, 1, 2, 2, 3])
        mon = pd.Series(res - pd.Series(res).rolling(12, min_periods=6).mean().to_numpy()).groupby(u.month).mean() * 0.5   # 달마다의 버릇(반만)
        for h in range(0, 25):
            g = o + h
            qq = Q(g)
            if not np.isfinite(qq):
                continue
            out.append({"o": str(o), "h": h, "g": str(g), "y": S.get(g, np.nan), "m": qq + mu + (calx(g, day) - x.mean(0)) @ b[:-1] + lev + mon.get(g.month, 0), "q": qq, "naive_ly": S.iloc[:n].get(g - 12, np.nan), "naive_cal": S.iloc[:n].get(g - 12, np.nan) + np.log(np.exp(calx(g, day)[0] - calx(g - 12)[0]))})
    return pd.DataFrame(out)


if __name__ == "__main__":
    t = run()
    t.to_parquet(OUT / "beef15_pred.parquet")
    z = run(use_birth=False)
    t = t.merge(z[["o", "h", "m"]].rename(columns={"m": "no_birth"}), on=["o", "h"], how="left")
    for per in (("2019-07", "2021-12"), HEAD):
        v = t[t.g.between(*per) & t.y.notna()]
        r = v.groupby("h").apply(lambda q: pd.Series({"n": len(q), **{c: np.nanmean(ape(q[c], q.y)) for c in ("m", "no_birth", "naive_ly", "naive_cal")}}), include_groups=False)
        print(per, "\n", r.round(2).to_string())
    r.to_csv(OUT / "beef15.csv")
    for h, x in r.iterrows():
        log("한우 거세 코호트", f"h{h}", "HEAD", "MAPE", x.m)
