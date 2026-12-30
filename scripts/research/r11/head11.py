"""대표 기간(정답 2022-01~2026-11) 채점: 계획의 H1~H3. 같은 줄, 같은 정답.

    python scripts/research/r11/head11.py --part table    # 모델 A~F 예측(onion, pork)과 다른 품목
    python scripts/research/r11/head11.py --part score    # head_models.csv, head_hypo.csv, head_final.csv, head_d23.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r10"), str(HERE.parent / "r9"), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
import data11 as D
import resid11 as R
from score7 import block_ci, block_p
from score9 import long_ci

LO, HI = "2022-01", "2026-11"
PORK = {"B": ["kill_rec", "coh3", "coh6", "imp_rec", "stock_dev"], "C": ["b_ship", "b_mem", "b_import"], "D": ["sim_move"], "E": ["sim_move", "x_early", "x_delay", "x_imp", "x_dem"], "B_shuf": ["kill_rec", "coh3", "coh6", "imp_rec", "stock_dev"]}


def pork_table() -> pd.DataFrame:
    import onionfc11 as F
    import pork11 as P

    d = P.run(F.origins("2012-08", "2026-10"), 7, 200)
    _, b = D.pork_text()
    n = lambda o, t: float((b.type.isin(t) & (b.known <= o) & (b.known > o - pd.Timedelta(days=95))).sum())
    x = {o: {"x_early": n(o, ["ship_early"]), "x_delay": n(o, ["ship_delay"]), "x_imp": n(o, ["import_expand"]) - n(o, ["import_cut"]), "x_dem": n(o, ["demand_up"]) - n(o, ["demand_down"])} for o in d.origin.unique()}
    d = d.join(pd.DataFrame(list(d.origin.map(x))))
    o = D.old_pred()
    o = o[(o["item"] == "pork") & o.k.isin([1, 3, 6])][["origin", "k", "goal", "on", "actual", "base", "last", "c10", "g10", "o10", "p10"]]
    z = o.merge(d, on=["origin", "k"])
    z["A"] = np.select([z.k == 1, z.k == 3], [z.o10, z["last"]], z.p10)
    z["sim_move"] = z.sim - z.A
    return z.sort_values(["k", "origin"]).reset_index(drop=True)


def judge(e: np.ndarray, b: np.ndarray, block: pd.Series, k: int = 1) -> dict:
    d = e - b
    lo, hi = block_ci(block.to_numpy(), d)
    yr = pd.Series(d, block.index).groupby(block.str[:4])
    won = yr.mean() < 0
    rel = 1 - e.mean() / b.mean()
    out = {"n": len(e), "months": block.nunique(), "cand": e.mean(), "ref": b.mean(), "gain_pct": rel * 100, "ci_low": lo, "ci_high": hi, "p": block_p(block.to_numpy(), d), "years_won": f"{int(won.sum())}/{len(won)}"}
    if k > 1:
        out["ci6_low"], out["ci6_high"] = long_ci(block, d)
    tot = pd.Series(d, block.index)
    out["loyo_same_sign"] = bool(all(np.sign(tot[block.str[:4] != y].mean()) == np.sign(tot.mean()) for y in won.index))
    top = lambda v: np.sort(v)[-max(1, len(v) // 10):].mean()
    out["top10_cand"], out["top10_ref"] = top(e), top(b)
    out["decision"] = "확인" if rel > 0.01 and hi < 0 and won.sum() * 2 > len(won) else "같음" if abs(rel) <= 0.01 else "나음(불확실)" if rel > 0 else "나쁨"
    return out


def holm(p: pd.Series) -> pd.Series:
    o = p.sort_values()
    v = np.maximum.accumulate([min(1, x * (len(o) - i)) for i, x in enumerate(o)])
    return pd.Series(v, o.index).reindex(p.index)


ape = lambda p, y: (np.abs(np.expm1(np.asarray(p, float) - np.asarray(y, float))) * 100)
TN = {1: "NM", 3: "M3", 6: "M6"}


def tables() -> None:
    z = R.table(last="2026-10")
    R.walk(z, 1.0).assign(item="onion").to_parquet(D.W / "r11/head_onion.parquet")
    p = R.walk(pork_table(), 1.0, sets=PORK)
    p.assign(item="pork").to_parquet(D.W / "r11/head_pork.parquet")
    from concurrent.futures import ProcessPoolExecutor

    import others11 as X

    with ProcessPoolExecutor(4) as ex:
        pd.concat(ex.map(X.run, ["clove", "apple", "pear", "beef"], [HI] * 4)).to_parquet(D.W / "r11/head_others.parquet")


def score() -> None:
    a = {i: pd.read_parquet(D.W / f"r11/head_{i}.parquet") for i in ("onion", "pork")}
    rows, hyp = [], []
    for i, z in a.items():
        z = z[(z.goal >= LO) & (z.goal <= HI)]
        for k, g in z.groupby("k"):
            c = [x for x in ("base", "A", "sim", "B", "C", "D", "E", "F", "B_shuf") if x in g]
            for v, q in {"전체": g, "22일": g[g.on == 22], "말일": g[g.on > 25]}.items():
                rows.append({"item": i, "target": TN[int(k)], "view": v, "n": len(q), "months": q.goal.nunique(), **{x: ape(q[x], q.actual).mean() for x in c}})
            for cand in ("D", "F"):
                for ref in ("A", "B"):
                    hyp.append({"hypo": "H1", "item": i, "target": TN[int(k)], "cand": cand, "against": ref, **{("mape_" + n if n in ("cand", "ref") else n): v for n, v in judge(ape(g[cand], g.actual), ape(g[ref], g.actual), g.goal.astype(str), int(k)).items()}})
    o = pd.read_parquet(D.W / "r11/head_others.parquet")
    o = o[(o.goal >= LO) & (o.goal <= HI)]
    for (i, k), g in o.groupby(["item", "k"], sort=False):
        c = [x for x in ("base", "A", "B", "C", "S", "BC", "F") if x in g and g[x].notna().mean() > 0.9]
        rows.append({"item": i, "target": TN[int(k)], "view": "전체", "n": len(g), "months": g.goal.nunique(), **{x: ape(g[x], g.actual)[g[x].notna()].mean() for x in c}})
    ch = pd.read_csv(HERE / "choice11.csv")
    for r in ch[(ch.final == "F")].itertuples():
        k = {v: k for k, v in TN.items()}[r.target]
        g = a[r.item] if r.item in a else o[o["item"] == r.item]
        g = g[(g.goal >= LO) & (g.goal <= HI) & (g.k == k)].dropna(subset=["F", "A"])
        hyp.append({"hypo": "H2", "item": r.item, "target": r.target, "cand": "F", "against": "A", **{("mape_" + n if n in ("cand", "ref") else n): v for n, v in judge(ape(g.F, g.actual), ape(g.A, g.actual), g.goal.astype(str), k).items()}})
    p = D.W / "r11/cut_head_pred.parquet"
    if p.exists():
        import cut10 as K

        v = pd.read_parquet(p).dropna(subset=["actual", "ecm", "st_stock"])
        v["cut11"] = (v.ecm + v.st_stock) / 2
        for lo, tag in (("2024-01", "2024-01~"), ("2022-04", "2022-04~(고른 기간 포함)")):
            for vn in ("23일 9시", "23일", "말일"):
                for pn, ps in [("5부위", K.FIVE), ("10부위", list(v.part.unique())), *[(x, [x]) for x in v.part.unique()]]:
                    g = v[(v.goal >= lo) & (v.goal <= HI) & (v["view"] == vn) & v.part.isin(ps)]
                    for ref in ("c10", "ecm"):
                        hyp.append({"hypo": "H3" if lo == "2024-01" and pn == "5부위" and vn != "23일" else "H3 참고", "item": pn, "target": f"다음 달 {vn} {tag}", "cand": "cut11", "against": ref, **{("mape_" + n if n in ("cand", "ref") else n): w for n, w in judge(ape(g.cut11, g.actual), ape(g[ref], g.actual), g.goal.astype(str)).items()}})
    h = pd.DataFrame(hyp)
    h["p_holm"] = np.nan
    for q in ("H1", "H2", "H3"):
        i = h.hypo == q
        if i.any():
            h.loc[i, "p_holm"] = holm(h.p[i])
    pd.DataFrame(rows).to_csv(D.W / "r11/head_models.csv", index=False)
    h.to_csv(D.W / "r11/head_hypo.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string())
    print(h[~h.hypo.str.contains("참고")].round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("table", "score"), required=True)
    {"table": tables, "score": score}[ap.parse_args().part]()
