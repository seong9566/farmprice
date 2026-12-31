"""가격을 요소로 나눠 예측하기(부8)와 요소의 크기, 생산량 충격의 실제 반응(나라별), 환율·해외 가격의 전달.

    python struct14.py parts      # struct14.csv: 직접 예측 대 요소별 예측의 합
    python struct14.py share      # struct14_share.csv: 품목마다 추세·계절·공통·고유 움직임의 몫
    python struct14.py flex       # flex14.csv: FAOSTAT 생산량이 10% 줄면 가격이 얼마나 오르나(나라별, 품목별)
    python struct14.py passthru   # pass14.csv: 원/달러, 해외 돼지·소고기 가격이 국내 도매가로 옮겨 가는 몫
"""

import io
import sys
import zipfile

import lightgbm as lgb
import numpy as np
import pandas as pd
from common14 import C, KO, OUT, RAW14, SIX, W, ape, boot, holm, judge
from transfer14 import GROUP, data, gapfix, table, tree, truth, weights


def cats() -> pd.Series:
    f = pd.read_parquet(W / "r13/frame13.parquet", columns=["key", "cat"]).drop_duplicates()
    return f.set_index(f.key.astype(str)).cat.astype(str)


def parts(again: bool = False) -> None:
    if again:                                                                # 저장한 예측으로 표만 다시
        return grade(pd.read_parquet(OUT / "struct14.parquet"))
    f, X, _ = data(1)
    k = (f.country == "KR").to_numpy()
    f, X = f[k].reset_index(drop=True), X[k]
    f["cat"] = f["item"].map(cats())
    U = f.U1.fillna(0)
    f["r"] = (f.y - U).clip(-1.5, 1.5)                                       # 계절을 뺀 움직임
    g = f.groupby(["cat", "t"])
    n = g.r.transform("count")
    f["com"] = ((g.r.transform("sum")) / n).where(n >= 3)                    # 같은 부류의 공통 움직임
    f["own"] = f.r - f.com
    past = pd.DataFrame({c: g[c].transform("mean") for c in ("c1", "c4", "c12", "m13", "norm", "volr")}).fillna(0).to_numpy()
    XC = np.column_stack([past, f.cat.astype("category").cat.codes, g.U1.transform("mean").fillna(0)])
    XA = np.column_stack([X, past])
    y = np.clip((f.y / f.s).to_numpy(), -4, 4)
    res = []
    for yr in range(2014, 2027):
        a0 = (f.known < yr * 48).to_numpy()
        z = ((f.t // 48 == yr) & (f.t % 4 == 2)).to_numpy()
        o = f.loc[z, ["country", "item", "grp", "t", "p", "s", "y"]].copy()
        w = weights(f, a0 & np.isfinite(y), 1)
        m = lambda XX, t, v: np.mean([tree(XX, t, v, seed=s).predict(XX[z]) for s in (14, 15)], axis=0)
        o["st|직접"] = m(X, y, w) * o.s
        o["st|직접(공통 특징 더함)"] = m(XA, y, w) * o.s
        wc, wo = np.where(f.com.notna(), w, 0), np.where(f.own.notna(), w, 0)
        com = m(XC, f.com.fillna(0).to_numpy(), wc)
        own = m(X, np.clip((f.own / f.s).fillna(0).to_numpy(), -4, 4), wo) * o.s
        o["st|요소의 합"] = U[z] + com + own
        o["st|계절만"] = U[z]
        o["st|계절+공통"] = U[z] + com
        o["st|계절+고유"] = U[z] + own
        o["st|공통+고유(계절 뺌)"] = com + own
        o["st|직접과 합의 평균"] = (o["st|직접"] + o["st|요소의 합"]) / 2
        # 답을 안다면: 공통 움직임을 미리 알 때의 한계
        o["st|공통을 미리 안다면(참고)"] = U[z] + f.com[z].fillna(0) + own
        res.append(o)
    o = pd.concat(res, ignore_index=True)
    o = gapfix(truth(o, 1), [c for c in o if c.startswith("st|")])
    o.to_parquet(OUT / "struct14.parquet")
    grade(o)


def grade(o: pd.DataFrame) -> None:
    r = table(o, C, 1)
    v = o[o.goal.between(*C) & o.actual.notna()]
    v = v.dropna(subset=[f"P|{m}" for m in r.model if f"P|{m}" in v])          # 예측이 빈 4줄은 모두 같이 뺌
    js = {m: judge(v[f"P|{m}"], v["P|st|직접"], v.actual, v.goal) for m in r.model if m not in ("now", "st|직접")}
    r["준 몫(%)"] = r.model.map({m: j["gain_pct"] for m, j in js.items()})
    r["p"] = r.model.map({m: j["p"] for m, j in js.items()})
    i = r.p.notna()
    r.loc[i, "p_holm"] = holm(r.p[i])
    r.to_csv(OUT / "struct14.csv", index=False)
    print(r.round(3).to_string())


def share() -> None:
    """월 로그 가격의 달 사이 움직임을 넷으로: 계절(같은 달 평균), 같은 부류 공통, 온 품목 공통, 품목 고유. 추세는 수준의 분산에서."""
    s = pd.read_parquet(W / "r13/series13.parquet")
    s["key"] = s.key.astype(str)
    m = s.assign(m=s.date.dt.to_period("M")).groupby(["key", "m"]).x.mean().unstack(0).loc["2012":"2026-11"]
    d = m.diff()
    sea = d.groupby(d.index.month).transform("mean")
    r = d - sea
    c = cats()
    allc = r.sub(0).mean(axis=1)
    rows = []
    for k in d:
        x = d[k].dropna()
        if len(x) < 60:
            continue
        peers = [q for q in d if c.get(q) == c.get(k) and q != k and not (KO.get(q) == KO.get(k) and k in KO)]
        R = r.loc[x.index]
        a, b = allc[x.index], R[peers].mean(axis=1).fillna(0) if peers else 0 * allc[x.index]
        M = np.column_stack([a, b])
        w = np.linalg.lstsq(M, R[k], rcond=None)[0]
        com = M @ w
        lv = m[k].dropna()
        tr = lv.rolling(24, center=True, min_periods=12).mean()
        rows.append({"key": k, "부류": c.get(k), "달 수": len(x), "한 달 움직임(%)": x.std() * 100, "계절(%)": sea.loc[x.index, k].var() / x.var() * 100, "공통(%)": np.var(com) / x.var() * 100, "고유(%)": np.var(R[k] - com) / x.var() * 100, "수준에서 추세 몫(%)": tr.var() / lv.var() * 100})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "struct14_share.csv", index=False)
    print(t[t.key.isin([*SIX, "apple_rep", "pear_rep", "bulb_daeseo"])].round(1).to_string(), "\n", t.groupby("부류")[["한 달 움직임(%)", "계절(%)", "공통(%)", "고유(%)"]].mean().round(1).to_string())


def fao(name: str, cols=("Area", "Item", "Element", "Year", "Unit", "Value")) -> pd.DataFrame:
    with zipfile.ZipFile(RAW14 / f"faostat/{name}.zip") as z:
        n = max((i for i in z.infolist() if i.filename.endswith(".csv")), key=lambda i: i.file_size)
        return pd.read_csv(io.BytesIO(z.read(n)), encoding="utf-8", encoding_errors="replace", low_memory=False, usecols=lambda c: c in (*cols, "Months"))


ITEMS = {"onion": "Onions and shallots, dry (excluding dehydrated)", "garlic": "Green garlic", "apple": "Apples", "pear": "Pears", "potato": "Potatoes", "cabbage": "Cabbages", "tomato": "Tomatoes", "carrot": "Carrots and turnips", "pork": "Meat of pig with the bone, fresh or chilled", "beef": "Meat of cattle with the bone, fresh or chilled"}


def flex() -> None:
    p, q, cp = fao("Prices"), fao("Production_Crops_Livestock"), fao("ConsumerPriceIndices")
    p = p[p.Element.str.contains("Producer Price") & p.Unit.isin(["LCU", "SLC"]) & p["Item"].isin(ITEMS.values())]
    if "Months" in p:
        p = p[p.Months.eq("Annual value")]
    p = p.sort_values("Unit").drop_duplicates(["Area", "Item", "Year"], keep="last")
    q = q[(q.Element == "Production") & (q.Unit == "t") & q["Item"].isin(ITEMS.values())].drop_duplicates(["Area", "Item", "Year"])
    cp = cp[cp["Item"].str.contains("Consumer Prices, Food")]
    if "Months" in cp:
        cp = cp.groupby(["Area", "Year"], as_index=False).Value.mean()
    d = p.merge(q, on=["Area", "Item", "Year"], suffixes=("_p", "_q")).merge(cp[["Area", "Year", "Value"]].rename(columns={"Value": "cpi"}), on=["Area", "Year"])
    d = d[(d.Value_p > 0) & (d.Value_q > 1000) & (d.cpi > 0)].sort_values(["Area", "Item", "Year"])
    d["lp"], d["lq"] = np.log(d.Value_p / d.cpi), np.log(d.Value_q)
    g = d.groupby(["Area", "Item"])
    ok = g.Year.diff() == 1
    d["dp"], d["dq"] = g.lp.diff().where(ok), g.lq.diff().where(ok)
    d["dq1"] = d.groupby(["Area", "Item"]).dq.shift(1)
    d = d[d.dp.abs().lt(1) & d.dq.abs().lt(0.7) & d.dq.notna() & (d.dp.abs() > 1e-6)]
    big = q.merge(d[["Area", "Item", "Year"]], on=["Area", "Item", "Year"]).groupby(["Area", "Item"]).Value.mean()
    ko = {v: k for k, v in ITEMS.items()}
    rows = []
    for it, x in d.groupby("Item"):
        x = x.assign(c=x.Area + x.Item)
        x["dpm"] = x.dp - x.groupby("Year").dp.transform("mean")
        x["dqm"] = x.dq - x.groupby("Year").dq.transform("mean")
        def est(z, a="dp", b="dq"):
            u, v = z[b] - z[b].mean(), z[a] - z[a].mean()
            return (u * v).sum() / (u * u).sum()
        rng = np.random.default_rng(14)
        yrs = x.Year.unique()
        by = {y: z for y, z in x.groupby("Year")}
        bs = [est(pd.concat([by[y] for y in rng.choice(yrs, len(yrs))])) for _ in range(300)]
        e = {"품목": ko[it], "나라 수": x.Area.nunique(), "나라x해": len(x), "해": len(yrs), "반응(생산 1% 늘 때 가격 %)": est(x), "낮음": np.quantile(bs, 0.05), "높음": np.quantile(bs, 0.95), "세계 공통 해 뺀 뒤": est(x, "dpm", "dqm")}
        cut, glut = x[x.dq < -0.1], x[x.dq > 0.1]
        e |= {"10% 넘게 준 해의 가격(중앙 %)": (np.exp(cut.dp.median()) - 1) * 100, "준 폭(중앙 %)": (np.exp(cut.dq.median()) - 1) * 100, "그런 해 수": len(cut), "10% 넘게 는 해의 가격(중앙 %)": (np.exp(glut.dp.median()) - 1) * 100, "는 폭(중앙 %)": (np.exp(glut.dq.median()) - 1) * 100, "뒤 해 되돌림": est(x.assign(n=x.groupby("c").dp.shift(-1)).dropna(subset=["n"]), "n", "dq")}
        kr = x[x.Area == "Republic of Korea"]
        e |= {"한국 해": len(kr), "한국 반응": est(kr) if len(kr) >= 10 else np.nan}
        rows.append(e)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "flex14.csv", index=False)
    d.assign(품목=d["Item"].map(ko))[["Area", "품목", "Year", "dp", "dq"]].to_parquet(OUT / "flex14_rows.parquet")
    print(r.round(2).to_string())


def passthru() -> None:
    """월 단위 분포 시차 회귀: 국내 도매가 변화 = 앞 0~6달의 원/달러와 해외 가격(달러·유로) 변화의 합. 계절 뺌. 표본 밖 개선도 함께."""
    s = pd.read_parquet(W / "r13/series13.parquet")
    s["key"] = s.key.astype(str)
    m = s.assign(m=s.date.dt.to_period("M")).groupby(["key", "m"]).x.mean().unstack(0)
    fx = pd.read_csv(W.parent / "d/raw/fred/EXKOUS.csv")
    fx.columns = ["d", "v"]
    fx = np.log(pd.to_numeric(fx.v, errors="coerce")).set_axis(pd.PeriodIndex(fx.d, freq="M"))
    ix = pd.read_parquet(OUT / "index14.parquet")
    def world(c, i):
        z = ix[(ix.country == c) & (ix["item"] == i)]
        return z.assign(m=pd.PeriodIndex.from_ordinals(z.t // 4 - 1970 * 12, freq="M")).groupby("m").p.mean()
    src = {("pork", "유럽 돼지(독일)"): world("DE", "pork"), ("pork", "유럽 돼지(스페인)"): world("ES", "pork"), ("beef", "유럽 소(아일랜드)"): world("IE", "beef"), ("onion", "인도 양파"): world("IN", "onion"), ("onion", "네덜란드 양파"): world("NL", "onion"), ("clove", "인도 마늘"): world("IN", "garlic"), ("clove", "스페인 마늘"): world("ES", "garlic")}
    try:
        w = pd.read_csv(W.parent / "d/raw/world_pork_price/us_month.csv")
        num = w.select_dtypes("number").columns[-1]
        src[("pork", "미국 돼지")] = np.log(w[num]).set_axis(pd.PeriodIndex(w.iloc[:, 0].astype(str).str[:7], freq="M"))
    except Exception as e:                                                   # 자료 꼴이 다르면 건너뛰고 적는다
        print("미국 돼지 자료 건너뜀", e)
    for k in SIX:
        src[(k, "원/달러")] = fx
    rows = []
    for (k, n), x in src.items():
        y = m[k].diff()
        y = y - y.groupby(y.index.month).transform("mean")
        dx = x[~x.index.duplicated()].sort_index().diff()
        L = pd.concat([dx.shift(j).rename(j) for j in range(7)], axis=1).reindex(y.index)
        q = pd.concat([y.rename("y"), y.shift(1).rename("y1"), L], axis=1).loc["2011":"2026-11"].dropna()
        if len(q) < 60:
            continue
        def fit(z):
            M = np.column_stack([np.ones(len(z)), z.y1, z[list(range(7))]])
            P = 1e-3 * np.eye(9)
            P[0, 0] = 0
            return np.linalg.solve(M.T @ M + P, M.T @ z.y)
        b = fit(q)
        rng = np.random.default_rng(14)
        blk = np.arange(len(q)) // 6
        bs = [fit(q.iloc[np.concatenate([np.flatnonzero(blk == j) for j in rng.integers(0, blk.max() + 1, blk.max() + 1)])])[2:].sum() for _ in range(500)]
        e0, e1 = [], []                                                      # 표본 밖: 다음 달을 어제까지의 값만으로
        lag = pd.concat([q.y, q.y1, *(q[j].shift(1).rename(f"x{j}") for j in range(6))], axis=1).dropna()
        for i in range(60, len(lag)):
            a = lag.iloc[:i]
            for cs, o in ((["y1"], e0), (["y1", *[f"x{j}" for j in range(6)]], e1)):
                M = a[cs].to_numpy()
                w_ = np.linalg.solve(M.T @ M + 0.01 * np.eye(len(cs)), M.T @ a.y)
                o.append(abs(lag.y.iloc[i] - lag[cs].iloc[i].to_numpy() @ w_))
        rows.append({"품목": KO.get(k, k), "바깥 값": n, "달": len(q), "반년 안에 옮겨 가는 몫(10% 오르면 몇 %)": b[2:].sum() * 10, "낮음": np.quantile(bs, 0.05) * 10, "높음": np.quantile(bs, 0.95) * 10, "다음 달 예측 개선(%)": (1 - np.mean(e1) / np.mean(e0)) * 100})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "pass14.csv", index=False)
    print(r.round(2).to_string())


if __name__ == "__main__":
    {"parts": parts, "grade": lambda: parts(True), "share": share, "flex": flex, "passthru": passthru}[sys.argv[1]]()
