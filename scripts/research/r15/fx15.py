"""국제 공급망: 환율·해외 가격 → 수입 단가 → 국내 도매 → 소비자 가격의 옮겨 가는 크기와 시차. -> fx15.csv(누적 전가율), fx15_best.csv(요약), fx15_pred.csv(예측 기여)

월 로그 변화로 y를 x의 지난 0~6달에 회귀한다(계절 더미, y의 지난 두 달 포함하지 않음). 누적 전가율 = 계수의 합. 95% 범위는 열두 달 덩어리 부트스트랩.
수입 단가는 관세청 값(원/kg = 달러 단가 × 월평균 환율)이라 환율이 같은 달에 기계적으로 들어간다. 그래서 달러 단가의 반응도 따로 본다.
"""

import glob
import json

import numpy as np
import pandas as pd
from common15 import KO, OUT, RAW, W, P, ape, holm, judge, log
from twin15 import factor, price

K = 6


def retail(i, item, vr=None) -> pd.Series:
    r = [json.loads(x) for f in sorted(glob.glob(str(RAW / f"retail_price/{i}/*.jsonl"))) for x in open(f, encoding="utf8") if item in x]
    d = pd.DataFrame(r)
    d = d[(d.item_nm == item) & (True if vr is None else d.vrty_nm.eq(vr[0]) & (d.grd_nm.eq(vr[1]) if vr[1] else True))]
    d["v"] = pd.to_numeric(d.exmn_dd_prc, errors="coerce") / pd.to_numeric(d.unit_sz, errors="coerce") * 100     # 환산가 칸(exmn_dd_cnvs_prc)은 품목이 달라도 같은 값이 석 달씩 되풀이돼 못 씀
    g = d[d.v > 0].groupby(d.exmn_ymd.str[:6]).v.median()
    return pd.Series(np.log(g.to_numpy()), pd.PeriodIndex([f"{m[:4]}-{m[4:]}" for m in g.index], freq="M")).asfreq("M")


def world(n) -> pd.Series:
    d = pd.read_csv(RAW / f"world_pork_price/{n}_month.csv")
    return pd.Series(np.log(d.iloc[:, 1].astype(float).to_numpy()), pd.PeriodIndex(d.iloc[:, 0].astype(str), freq="M")).asfreq("M")


def irf(y, x, start="2010-01", B=1000):
    d = pd.DataFrame({"y": y.diff(), **{f"x{k}": x.diff().shift(k) for k in range(K + 1)}})[start:].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 45:
        return None
    M = pd.get_dummies(d.index.month).to_numpy(float)
    X, Y = np.column_stack([d.drop(columns="y").to_numpy(), M]), d.y.clip(d.y.quantile(0.01), d.y.quantile(0.99)).to_numpy()
    pen = np.diag([1e-4] * (K + 1) + [1e-4] * 12)
    f = lambda j: np.cumsum(np.linalg.solve(X[j].T @ X[j] + pen, X[j].T @ Y[j])[: K + 1])
    n, rng = len(d), np.random.default_rng(15)
    b0 = f(np.arange(n))
    bs = np.array([f(np.concatenate([(np.arange(12) + s) % n for s in rng.integers(0, n, n // 12 + 1)])[:n]) for _ in range(B)])
    return b0, np.quantile(bs, 0.025, axis=0), np.quantile(bs, 0.975, axis=0), n


def main():
    fx = np.log(factor("원/달러 환율(월평균)"))
    cny = np.log(factor("원/위안 환율(월평균)", "onion"))
    S = {}
    for i in ("pork", "beef"):
        for k in ("냉장", "냉동", "전체"):
            S[(i, k)] = np.log(factor(f"수입단가({k})", i))
    for i in ("onion", "garlic"):
        S[(i, "신선")] = np.log(factor("수입단가(신선)", i))
    won = {k: v + fx for k, v in S.items()}
    ho = {"pork": "돼지고기", "beef": "소고기", "onion": "양파", "garlic": "마늘"}
    imp_belly = retail("pork", "수입 돼지고기", ("삼겹살", ""))
    us_rib, au_rib = retail("beef", "수입 소고기", ("갈비", "미국산")), retail("beef", "수입 소고기", ("갈비", "호주산"))
    cb = np.log(factor("소비자물가 수입쇠고기", "beef"))
    links = []
    for (i, k), v in S.items():
        c = cny if i in ("onion", "garlic") else fx
        links += [(ho[i], k, "환율 → 수입 단가(원)", won[(i, k)], c), (ho[i], k, "환율 → 수입 단가(달러)", v, c)]
        dom = {"onion": "onion", "garlic": "clove"}.get(i, i)
        links.append((ho[i], k, "수입 단가(원) → 국내 도매가", price(dom) if dom in ("pork", "onion") else dprice(dom), won[(i, k)]))
    for n, w in (("미국 돼지", world("us")), ("유럽 돼지", world("eu"))):
        for k in ("냉장", "냉동"):
            links.append(("돼지고기", k, f"{n} 산지값 → 수입 단가(달러)", S[("pork", k)], w))
    links += [("소고기", k, "국제 소고기 값 → 수입 단가(달러)", S[("beef", k)], np.log(factor("국제 소고기 가격", "beef"))) for k in ("냉장", "냉동")]
    links += [("돼지고기", "냉동", "수입 단가(원) → 수입 삼겹살 소매가", imp_belly, won[("pork", "냉동")]), ("소고기", "냉동", "수입 단가(원) → 미국산 갈비 소매가", us_rib, won[("beef", "냉동")]), ("소고기", "냉동", "수입 단가(원) → 호주산 갈비 소매가", au_rib, won[("beef", "냉동")]),
              ("소고기", "전체", "수입 단가(원) → 소비자물가 수입쇠고기", cb, won[("beef", "전체")]), ("소고기", "전체", "환율 → 소비자물가 수입쇠고기", cb, fx), ("돼지고기", "전체", "환율 → 국내 도매가", price("pork"), fx), ("소고기", "전체", "환율 → 국내 도매가", dprice("beef"), fx), ("돼지고기", "냉동", "환율 → 수입 삼겹살 소매가", imp_belly, fx)]
    rows, best = [], []
    for it, k, n, y, x in links:
        r = irf(y, x)
        if r is None:
            continue
        b, lo, hi, m = r
        rows += [{"품목": it, "구분": k, "고리": n, "달 뒤": h, "누적 전가율": b[h], "아래95": lo[h], "위95": hi[h], "달 수": m} for h in range(K + 1)]
        sig = [h for h in range(K + 1) if lo[h] > 0 or hi[h] < 0]
        best.append({"품목": it, "구분": k, "고리": n, "달 수": m, "그달": b[0], "한 달": b[1], "석 달": b[3], "여섯 달": b[6], "여섯 달 범위": f"{lo[6]:.2f}~{hi[6]:.2f}", "0이 아니라고 할 수 있는 달": ",".join(map(str, sig)) or "없음"})
    b = pd.DataFrame(best)
    b.to_csv(OUT / "fx15_best.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "fx15.csv", index=False)
    print(b.round(2).to_string())


def dprice(i):
    s = pd.read_parquet(W / "r13/series13.parquet", columns=["key", "date", "x"])
    s = s[s.key.astype(str) == i].set_index("date").x
    return np.log(np.exp(s).groupby(s.index.to_period("M")).mean()).asfreq("M")


if __name__ == "__main__":
    main()
