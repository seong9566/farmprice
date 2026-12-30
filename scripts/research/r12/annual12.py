"""연간(전년 11월에 내는 다음 해 달마다)의 묶음 보정(H8). 여섯(통마늘까지 일곱) 품목을 함께 써서 현재 방식이 해마다 되풀이하는 쏠림을 배운다.

    python scripts/research/r12/annual12.py      # annual12_pred.parquet, annual12.csv, annual12_year.csv

재료: 현재 방식(oper)과 최근 가격·평년·작년의 벌어짐, 몇 달 뒤인지. 정답이 나온 앞 해들로만 배운다(벌점 고정, 고르지 않음).
"""

import numpy as np
import pandas as pd
from common12 import KO, OUT, W, ape, holm, judge


def feats(d: pd.DataFrame) -> np.ndarray:
    a, b, c = d["last"] - d.oper, d.normal - d.oper, d.last_year - d.oper
    h = (d.h - 7.5) / 5
    x = np.column_stack([a, b, c, a * h, b * h, c * h, np.sin(2 * np.pi * d.mo / 12), np.cos(2 * np.pi * d.mo / 12), h])
    return np.nan_to_num(x)


def main() -> None:
    d = pd.read_parquet(W / "r11/ann7.parquet").dropna(subset=["oper", "actual"]).copy()
    d["yr"], d["mo"] = d.month.str[:4].astype(int), d.month.str[5:].astype(int)
    d["pool"] = np.nan
    for y in sorted(d.yr.unique()):
        a, z = d[(d.yr < y - 1) | ((d.yr == y - 1) & (d.mo <= 10))], d.yr == y                # 전년 11월에 내므로 전년 11·12월 정답은 아직 모른다(1차 독립 검증에서 고침)
        if a.yr.nunique() < 3:
            continue
        X, t = feats(a), np.clip((a.actual - a.oper).to_numpy(), -0.6, 0.6)
        t = t / a.groupby("item").actual.transform(lambda s: 1.0).to_numpy()
        sd = X.std(0) + 1e-9
        w = np.linalg.solve((X / sd).T @ (X / sd) + len(X) * np.eye(X.shape[1]), (X / sd).T @ t)
        d.loc[z, "pool"] = d.oper[z] + (feats(d[z]) / sd) @ w
    d["avg4"] = (d.oper + d["last"] + d.normal + d.last_year.fillna(d.normal)) / 4
    d.to_parquet(OUT / "annual12_pred.parquet")
    g0, rows = d[d.pool.notna() & (d.yr >= 2017) & (d.month <= "2026-11")], []
    for i, g in g0.groupby("item"):
        j = judge(g["pool"], g.oper, g.actual, g.yr.astype(str) + "-01", 1)
        rows.append({"hypo": "H8", "item": KO.get(i, i), "years": g.yr.nunique(), **j, "last": ape(g["last"], g.actual).mean(), "normal": ape(g.normal, g.actual).mean(), "last_year": ape(g.last_year, g.actual).mean(), "avg4": ape(g.avg4, g.actual).mean(), "head_cand": ape(g["pool"], g.actual)[g.yr >= 2022].mean(), "head_ref": ape(g.oper, g.actual)[g.yr >= 2022].mean()})
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p)
    r["decision"] = np.where(r.raw_decision.isin(["채택 후보", "작은 개선"]) & ~(r.p_holm < 0.1), "보류", r.raw_decision)
    r.to_csv(OUT / "annual12.csv", index=False)
    g0.assign(e=ape(g0["pool"], g0.actual), eo=ape(g0.oper, g0.actual)).groupby(["item", "yr"])[["e", "eo"]].mean().reset_index().to_csv(OUT / "annual12_year.csv", index=False)
    print(r.round(2).to_string())


main()
