"""위험 예측의 나머지(H9): 물량 부족·과잉 위험, 경보를 따랐을 때의 손익.

    python scripts/research/r13/risk13.py     # risk13_supply.csv, risk13_value.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from common13 import B, OUT, SIX, W
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

D = pd.Timedelta(days=1)


def supply() -> pd.DataFrame:
    """앞으로 7·30일 출하량이 평소 계절보다 15% 넘게 적거나(부족) 많을(과잉) 확률. 재료는 12차 행동 모델의 출하 예측과 지금까지의 물량."""
    b = pd.read_parquet(W / "r12/behav_ship.parquet")
    rows = []
    for h, g in b.groupby("h"):
        nm = g.norm.fillna(g.avg)
        d = g.assign(dev=g.y - nm, f=g.beh12 - nm, now=g["last"] - g.avg, lyd=g.ly - nm).dropna(subset=["dev", "f"]).copy()
        d[["now", "lyd"]] = d[["now", "lyd"]].fillna(0).clip(-1.5, 1.5)
        d["known"] = d.date + (h + 4) * D
        for ev, t in (("부족(15% 넘게 적음)", d.dev < np.log(0.85)), ("과잉(15% 넘게 많음)", d.dev > np.log(1.15))):
            d["t"], d["p"], d["base"] = t.astype(int), np.nan, np.nan
            for s in pd.date_range("2022-01-01", d.date.max(), freq="YS"):
                a, z = d[d.known < s], (d.date >= s) & (d.date < s + pd.offsets.YearBegin(1))
                if len(a) < 1500 or not z.any():
                    continue
                X = ["f", "now", "lyd"]
                d.loc[z, "p"] = LogisticRegression(C=0.5).fit(a[X], a.t).predict_proba(d.loc[z, X])[:, 1]
                r = a.groupby("key").t.mean()
                d.loc[z, "base"] = d.loc[z, "key"].map(r).fillna(a.t.mean())
                d.loc[z, "cut"] = np.quantile(LogisticRegression(C=0.5).fit(a[X], a.t).predict_proba(a[X])[:, 1], 0.9)
            for grp, v in (("30여 품목", d), ("기존 품목", d[d.key.isin(SIX)])):
                v = v[v.p.notna() & v.date.between(B[0] + "-01", B[1] + "-30")]
                if v.t.nunique() < 2:
                    continue
                al = v.p >= v["cut"]
                rows.append({"h": h, "event": ev, "group": grp, "n": len(v), "rate_pct": v.t.mean() * 100, "auc": roc_auc_score(v.t, v.p), "auc_item_rate": roc_auc_score(v.t, v.base), "pr_auc": average_precision_score(v.t, v.p), "brier": brier_score_loss(v.t, v.p), "brier_item_rate": brier_score_loss(v.t, v.base), "precision": v.t[al].mean() * 100, "recall": (v.t & al).sum() / v.t.sum() * 100})
    return pd.DataFrame(rows)


def value() -> pd.DataFrame:
    """경보가 처음 켜진 날 바로 사 두거나(오름) 팔았다면(내림). 보관비·감모·이자를 뺀다. 가상 계산."""
    KEEP = {"onion": 0.030, "clove": 0.022, "apple": 0.030, "pear": 0.030, "beef": 0.050, "pork": 0.060}   # 30일 보관·감모·이자(값 대비). 고기는 냉동 전환 손실 포함
    rows = []
    for h in (7, 14, 30):
        d = pd.read_parquet(OUT / f"spike_{h}.parquet")
        d = d[d.key.isin(SIX) & d.goal.between(*B) & d.y.notna()]
        for e, s in (("in_up", 1), ("in_dn", -1)):
            for aim in (50, 70):
                out, rest = [], []
                for k, g in d.groupby("key"):
                    g = g.sort_values("date")
                    on = g[g[f"a{aim}_{e}"] == 1]
                    first = on[on.date.diff().dt.days.fillna(99) > h]                       # 이어진 경보는 처음 하루만
                    cost = KEEP[k] * h / 30 if s > 0 else 0.0                                # 파는 쪽은 보관비가 오히려 준다. 0으로 둔다
                    out += [(k, s * np.expm1(v) * 100 - cost * 100) for v in first.y]
                    rest += [(k, s * np.expm1(v) * 100 - cost * 100) for v in g[g[f"a{aim}_{e}"] == 0].y]
                v = np.array([q for _, q in out])
                if len(v) < 5:
                    continue
                rng = np.random.default_rng(0)
                bs = v[rng.integers(0, len(v), (5000, len(v)))].mean(1)
                rows.append({"h": h, "event": "급등 경보에 미리 사기" if s > 0 else "급락 경보에 미리 팔기", "aim": aim, "actions": len(v), "items": len({k for k, _ in out}), "gain_pct": v.mean(), "low": np.quantile(bs, 0.05), "high": np.quantile(bs, 0.95), "win_pct": (v > 0).mean() * 100, "no_alert_pct": np.mean([q for _, q in rest]), "worst_pct": v.min()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    a, b = supply(), value()
    a.to_csv(OUT / "risk13_supply.csv", index=False)
    b.to_csv(OUT / "risk13_value.csv", index=False)
    print(a.round(3).to_string())
    print(b.round(2).to_string())
