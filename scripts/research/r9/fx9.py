"""9차 축산 가격의 전달: 환율 → 수입 통관 원가 → 수입산 소매가, 경락가 → 부위 가격의 오름·내림 차이, 부위 가격이 경락가를 앞서는가, 수입 물량과 국내 부위.

    python scripts/research/r9/fx9.py --data-dir data --work out/r9    # fx9.csv, asym9.csv, lead9.csv

8차는 환율 → 소매가를 한 번에(57달) 추정하려다 실패했다. 여기서는 두 토막으로 나눈다: 환율 → 원화 통관 단가는 2010년부터 200달 가까이 있고, 짧은 것은 뒤 토막뿐이다.
첫 토막은 원화 단가 = 달러 단가 + 환율이므로 달러 단가가 환율에 반응하지 않으면 계수가 저절로 1이다. 0이 아니라 1과 견줘 읽는다(1이면 환율이 그대로 원가가 된다는 뜻).
구간은 6달 블록 부트스트랩 90%. 인과가 아니라 시차 관계다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8")]
import cuts8 as C

BOOT = 1000


def cumulative(dy: pd.Series, dx: pd.Series, lags: int, extra: pd.DataFrame | None = None, split: bool = False) -> dict:
    """Δy = Σ b_k Δx(-k). split이면 오른 달과 내린 달의 계수를 따로 둔다."""
    parts = {"u": dx.clip(lower=0), "d": dx.clip(upper=0)} if split else {"x": dx}
    d = pd.DataFrame({"y": dy, **{f"{n}{k}": s.shift(k) for n, s in parts.items() for k in range(lags + 1)}})
    if extra is not None:
        d = d.join(extra)
    d = d.dropna()
    x, y = d.drop(columns="y").to_numpy(), d.y.to_numpy()
    cols = list(d.columns[1:])
    pick = {n: [i for i, c in enumerate(cols) if c[0] == n and c[1:].isdigit()] for n in parts}

    def est(i):
        b = C.ols(x[i], y[i])[1:]
        return {n: b[p].sum() for n, p in pick.items()} | {f"{n}_same": b[p[0]] for n, p in pick.items()}

    full = est(np.arange(len(y)))
    draws = pd.DataFrame([est(C.blocks(len(y), 6)) for _ in range(BOOT)])
    out = {"n": len(d), "from": str(d.index[0]), "to": str(d.index[-1])}
    if split:
        draws["gap"], full["gap"] = draws.u - draws.d, full["u"] - full["d"]
    for c, v in full.items():
        out |= {c: v, f"{c}_lo": draws[c].quantile(0.05), f"{c}_hi": draws[c].quantile(0.95)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    fx, _ = C.load_fx(a.data_dir)
    auction, chain, cost = C.load_auction(a.data_dir), [], {}
    lines = {"돼지고기 냉동(기타 부위)": ("pork", ["020329"], None), "돼지고기 냉장(기타 부위)": ("pork", ["020319"], None), "쇠고기 뼈 있는 것": ("beef", ["020120", "020220"], None), "쇠고기 뼈 없는 것": ("beef", ["020130", "020230"], None),
             "쇠고기 뼈 없는 것(미국)": ("beef", ["020130", "020230"], "미국"), "쇠고기 뼈 없는 것(호주)": ("beef", ["020130", "020230"], "호주"), "쇠고기 뼈 있는 것(미국)": ("beef", ["020120", "020220"], "미국")}
    customs = {i: C.load_customs(a.data_dir, i) for i in ("pork", "beef")}
    volume = {}
    for name, (item, codes, nation) in lines.items():
        usd, kg = C.unit_value(customs[item], codes, nation)
        cost[name], volume[name] = usd + fx.reindex(usd.index), kg
        r = cumulative(cost[name].diff(), fx.reindex(usd.index).diff(), 5)
        chain.append({"step": "환율 → 원화 통관 단가", "item": name, "lags": 5, **r})
    link = {("pork", "4402"): "돼지고기 냉동(기타 부위)", ("beef", "4401"): "쇠고기 뼈 있는 것(미국)"}
    for item in ("pork", "beef"):
        d = C.load_retail(a.data_dir, item)
        for (cd, part, grade), _ in d.groupby(["item_cd", "part", "grade"]):
            if (item, cd) not in link:
                continue
            m, _ = C.retail_series(d, cd, part, grade)
            if m.notna().sum() < 40:
                continue
            c = cost["쇠고기 뼈 없는 것(호주)"] if "호주" in f"{part}{grade}" else cost[link[(item, cd)]]
            chain.append({"step": "원화 통관 단가 → 수입산 소매가", "item": f"수입 {'돼지' if item == 'pork' else '소'} {part} {grade}", "lags": 5, **cumulative(m.diff(), c.reindex(m.index).diff(), 5)})
    t = pd.DataFrame(chain)
    for s in (1, 5, 10):
        for c in ("x", "x_lo", "x_hi"):
            t[f"effect_{s}pct{c[1:]}"] = (np.exp(t[c] * np.log1p(s / 100)) - 1) * 100
    t.round(3).to_csv(a.work / "fx9.csv", index=False)

    cuts = {("pork", "도매(부분육)", p): s for p, s in C.load_pork_wholesale(a.data_dir).items()}
    for item in ("pork", "beef"):
        d = C.load_consumer(a.data_dir, item)
        for k, g in d.groupby(["itemNm", "grdNm"]):
            s = g.groupby("month").price.mean()
            if len(s) >= 90:
                cuts[(item, "소비자가격", " ".join(k).removesuffix(" 00"))] = C.full(np.log(s))[: C.LAST]
    asym, lead = [], []
    for (item, stage, part), p in cuts.items():
        au = auction[item].reindex(p.index)
        if p.notna().sum() < 60:
            continue
        asym.append({"species": item, "stage": stage, "part": part, **cumulative(p.diff(), au.diff(), 3, split=True)})
        for cause, x, y in (("부위 → 경락가", p, au), ("경락가 → 부위", au, p)):
            lead.append({"species": item, "stage": stage, "part": part, "direction": cause, **C.granger(y, x, 2, season=True)})
        for name in ("돼지고기 냉동(기타 부위)", "돼지고기 냉장(기타 부위)") if item == "pork" else ("쇠고기 뼈 없는 것", "쇠고기 뼈 있는 것"):
            lead.append({"species": item, "stage": stage, "part": part, "direction": f"수입 물량({name}) → 부위", **C.granger(p, volume[name].reindex(p.index), 2, control=au, season=True)})
    pd.DataFrame(asym).round(3).to_csv(a.work / "asym9.csv", index=False)
    q = pd.DataFrame(lead).dropna(subset=["p"])
    q["p_holm"] = C.holm(q.p)
    q.round(4).to_csv(a.work / "lead9.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
    print(t[["step", "item", "n", "x_same", "x", "x_lo", "x_hi", "effect_10pct"]].round(2).to_string())
    print(pd.DataFrame(asym)[["species", "stage", "part", "n", "u", "d", "gap", "gap_lo", "gap_hi"]].round(2).to_string())
    print(q.sort_values("p").head(25).round(4).to_string())
