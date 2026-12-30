"""새 자료가 가격을 앞서는가(6개 품목). 10차 최종 예측 A가 남긴 오차를 새 자료로 줄일 수 있는지 잰다.

    python scripts/research/r12/newdata12.py     # r12/newdata12.csv

자료: 유럽연합 주간 돼지 도체 가격(EC agri-food API, 이번에 새로 받은 2014~2026-12), FRED 환율(원·위안)·유가·천연가스·VIX·국제 육류·사료.
공표 지연: 주간 EC 가격은 주말 + 10일, FRED 일별 + 7일, 월별은 그달 끝 + 45일. 기준일은 23일 오전 9시(22일까지).
시험 1(선행): 새 자료의 앞 13주 변화와, 기준일 뒤 가격 변화 및 A의 남은 오차의 순위 상관. 블록 치환으로 p값.
시험 2(쓸모): 남은 오차를 릿지로 배워 더함. 해마다 1월 1일 다시 배움. A 그대로와 견준다.
"""

from __future__ import annotations

import glob
import json
import re

import numpy as np
import pandas as pd
from common12 import HEAD, KO, OUT, RAW, W, judge, view22
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

D = RAW / "r12_newdata"


def ec() -> dict[str, pd.Series]:
    d = pd.DataFrame(json.load(open(sorted(glob.glob(str(D / "ec_pig_*.json")))[-1])))
    d["p"] = d.price.str.replace("[^0-9.]", "", regex=True).astype(float)
    d["end"] = pd.to_datetime(d.endDate, format="%d/%m/%Y")
    out = {}
    for c, k, n in (("EU", "Average S + E", "EU 돼지 도체"), ("ES", "Average S + E", "스페인 돼지 도체"), ("DE", "Average S + E", "독일 돼지 도체"), ("EU", "Piglet", "EU 새끼 돼지")):
        s = d[(d.memberStateCode == c) & (d.pigClass == k)].groupby("end").p.mean()
        if len(s) > 200:
            s.index = s.index + pd.Timedelta(days=10)
            out[n] = np.log(s)
    return out


def fred() -> dict[str, pd.Series]:
    out = {}
    for c, n, lag in (("DEXKOUS", "원/달러", 7), ("DEXCHUS", "위안/달러", 7), ("DCOILWTICO", "유가(WTI)", 7), ("DHHNGSP", "천연가스", 7), ("VIXCLS", "VIX", 7), ("PPORKUSDM", "국제 돼지고기", 45), ("PBEEFUSDM", "국제 소고기", 45), ("PMAIZMTUSDM", "국제 옥수수", 45), ("PSMEAUSDM", "국제 대두박", 45)):
        t = (D / f"fred_{c}.csv").read_text()
        if re.match(r"\s*<", t):
            t = (RAW / "intl6/fred" / f"{c}.csv").read_text()
        r = [x.split(",") for x in t.strip().splitlines()[1:]]
        s = pd.Series([float(v) if v not in ("", ".") else np.nan for _, v in r], pd.to_datetime([a for a, _ in r])).dropna()
        s = s[s > 0]
        s.index = s.index + pd.offsets.MonthEnd(1) + pd.Timedelta(days=lag) if lag == 45 else s.index + pd.Timedelta(days=lag)
        out[n] = np.log(s)
    return out


def perm(x, y, n=500, block=6) -> float:
    r0, rng, k = abs(spearmanr(x, y)[0]), np.random.default_rng(12), len(x)
    c = 0
    for _ in range(n):                                     # 순환 이동: 두 줄 각각의 자기상관은 남기고 짝만 어긋나게
        c += abs(spearmanr(np.roll(x, rng.integers(block, k - block)), y)[0]) >= r0
    return (c + 1) / (n + 1)


def main() -> None:
    m = pd.read_parquet(OUT / "main12.parquet", columns=["item", "name", "date", "goal", "now", "actual", "A"])
    m = m[m.name.isin(["NM", "M3"])]
    src, rows = {**ec(), **fred()}, []
    for (i, n), g in m.groupby(["item", "name"]):
        g = view22(g, keys=("item",)).sort_values("date").reset_index(drop=True)
        for c, s in src.items():
            at = lambda k: s.reindex(s.index.union(g.date - pd.Timedelta(days=k))).ffill().reindex(g.date - pd.Timedelta(days=k)).to_numpy()
            x = np.column_stack([at(0) - at(28), at(0) - at(91), at(0) - at(182)])
            ok = np.isfinite(x).all(axis=1) & g.actual.notna().to_numpy()
            z, X = g[ok].reset_index(drop=True), x[ok]
            if len(z) < 80:
                continue
            res = (z.actual - z.A).to_numpy()
            h = z.goal.between(*HEAD).to_numpy()
            p = np.full(len(z), np.nan)
            for y in range(2018, 2027):
                te = (z.date.dt.year == y).to_numpy()
                tr = pd.PeriodIndex(z.goal, freq="M").to_timestamp(how="end") < pd.Timestamp(y, 1, 1)
                if tr.sum() >= 24 and te.any():
                    sd = X[tr].std(axis=0) + 1e-9
                    p[te] = np.clip(Ridge(alpha=20).fit(X[tr] / sd, res[tr]).predict(X[te] / sd), -0.3, 0.3)
            q = z[h & np.isfinite(p)]
            j = judge(q.A + p[q.index], q.A, q.actual, q.goal, 3 if n == "M3" else 1)
            rows.append({"item": KO[i], "target": n, "data": c, "n_all": len(z), "corr_price_13w": spearmanr(X[:, 1], z.actual - z.now, nan_policy="omit")[0], "corr_error_13w": spearmanr(X[:, 1], res)[0], "p_error": perm(X[:, 1], res), **j})
    r = pd.DataFrame(rows)
    o = r.p.fillna(1).sort_values()
    r["q_bh"] = (o * len(o) / np.arange(1, len(o) + 1))[::-1].cummin().reindex(r.index)      # 여러 번 견준 몫(BH)
    r.to_csv(OUT / "newdata12.csv", index=False)
    print(r[["item", "target", "data", "n_all", "corr_price_13w", "corr_error_13w", "p_error", "ref", "gain_pct", "p", "q_bh", "raw_decision"]].sort_values("gain_pct", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
