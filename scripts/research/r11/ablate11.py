"""가상 시장에서 요소를 하나씩 빼 보기. 가격 오차가 얼마나 달라지나(같은 줄, 같은 난수).

    python scripts/research/r11/ablate11.py --lo 2017-01 --hi 2021-12 --out ablate_dev

양파: 기억(g_loss), 행동 특성 전부(g_*, 업체 차이), 업체 사이 모방(g_herd를 0.3으로 켠 것), 재고 상태(평년 재고로 둠), 심리(가격 기대 g_exp 0.5로 켠 것), 수입 반응, 되먹임(가격이 행동에 안 돌아감)
돼지: 기억(g_mem), 행동 특성(g_exp·농가 차이), 모방(g_herd), 재고(stk_e), 수입·환율(imp_e, 상대가격), 되먹임
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D
import onion11 as O
import onionfc11 as F
import pork11 as P

ONION = {"전체": {}, "기억 제거": {"g_loss": 0.0}, "행동 특성 제거": {"g_margin": 0.0, "g_loss": 0.0, "g_stock": 0.0, "spread": 0.0}, "업체 모방 추가": {"g_herd": 0.5}, "가격 기대 추가": {"g_exp": 0.5}, "재고 상태 제거": {"_stock": True}, "수입 반응 제거": {"imp_e": 0.0, "_imp": True}, "면적 반응 제거": {"area_e": 0.0}, "생산 전망 제거": {"_q": True}, "되먹임 제거": {"beta_m": 0.0, "imp_e": 0.0, "area_e": 0.0}}
PORK = {"전체": {}, "기억 제거": {"g_mem": 0.0}, "행동 특성 제거": {"g_exp": 0.0, "g_mem": 0.0, "g_herd": 0.0}, "농가 모방 제거": {"g_herd": 0.0}, "재고 상태 제거": {"stk_e": 0.0, "_stock": True}, "수입·환율 반응 제거": {"imp_e": 0.0, "_imp": True}, "가축동향 제거": {"_coh": True}, "되먹임 제거": {"g_exp": 0.0, "g_mem": 0.0, "g_herd": 0.0, "stk_e": 0.0, "imp_e": 0.0}}


def onion(a) -> pd.DataFrame:
    name, kw, os_ = a
    rows = []
    for o in os_:
        s, p = F.state_at(o), F.params_at(o, rho=0.8, kappa=0.3)
        p = replace(p, **{k: v for k, v in kw.items() if k[0] != "_"})
        if "_stock" in kw:
            s = replace(s, intake=s.norm_intake, stock=s.norm_intake * max(1 - s.released, 0) * 0.93, released=O.planned(s.cal, o.month)[0] if o.month not in (4, 5, 6) else 1.0)
        if "_imp" in kw:
            s = replace(s, imp_dev=0.0)
        if "_q" in kw:
            s = replace(s, q_new=0.0, q_old=0.0)
        r = O.simulate(s, p, 6, paths=60, firms=10)
        q = np.median(r["price"], axis=0)
        rows += [{"item": "onion", "name": name, "origin": o, "k": k, "sim": q[k - 1]} for k in (1, 3, 6)]
    return pd.DataFrame(rows)


def pork(a) -> pd.DataFrame:
    name, kw, os_ = a
    rows = []
    for o in os_:
        s, p = P.state_at(o, 6), P.params_at(o)
        p = replace(p, **{k: v for k, v in kw.items() if k[0] != "_"})
        if "_stock" in kw:
            s = replace(s, stock=s.norm_stock)
        if "_imp" in kw:
            s = replace(s, rel=0.0, pipe=0 * s.pipe)
        if "_coh" in kw:
            s = replace(s, coh=0 * s.coh)
        r = P.simulate(s, p, 6, paths=150)
        q = np.median(r["price"], axis=0)
        rows += [{"item": "pork", "name": name, "origin": o, "k": k, "sim": q[k - 1]} for k in (1, 3, 6)]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", default="2017-01")
    ap.add_argument("--hi", default="2021-12")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os_ = F.origins(str(pd.Period(a.lo, "M") - 6), str(pd.Period(a.hi, "M") - 1))
    with ProcessPoolExecutor(4) as ex:
        d = pd.concat([*ex.map(onion, [(n, k, os_) for n, k in ONION.items()]), *ex.map(pork, [(n, k, os_) for n, k in PORK.items()])])
    o = D.old_pred()
    o = o[o.k.isin([1, 3, 6])]
    d = d.merge(o[["item", "origin", "k", "goal", "actual"]], on=["item", "origin", "k"])
    d = d[(d.goal >= a.lo) & (d.goal <= a.hi)]
    d["ape"] = np.abs(np.expm1(d.sim - d.actual)) * 100
    t = d.pivot_table(index=["item", "name"], columns="k", values="ape", sort=False)[[1, 3, 6]]
    t.columns = ["다음 달", "3개월", "6개월"]
    f = t.xs("전체", level=1)
    out = pd.concat([t, (t - f.reindex(t.index.get_level_values(0)).to_numpy()).add_suffix(" 변화")], axis=1)
    out.to_csv(D.W / f"r11/{a.out}.csv")
    print(out.round(2).to_string())
