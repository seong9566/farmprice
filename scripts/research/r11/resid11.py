"""양파: 같은 줄에서 모델 A~F를 견준다. 10차 예측을 출발점으로 두고, 새 자료나 행동이 '10차가 놓친 몫'을 설명하는지 본다.

  A  10차 최종(o10 또는 last)
  B  A + 새 자료를 그대로 넣은 릿지(재고·생산량·면적·수입·출고의 평년 대비)
  C  A + 행동 모델이 예측한 값만 넣은 릿지(저장업체 조기 출고, 재배 반응, 수입 반응, 가격 기대)
  D  A + 가상 시장이 계산한 가격 움직임(릿지로 몫을 정함)
  E  D + 월보 문장에서 뽑은 행동 신호
  F  B~E의 평균과 A의 평균(미리 정한 결합)
배우는 줄: 예측하는 해의 1월 1일까지 정답이 나온 줄만. 계수는 0 쪽으로 세게 당긴다.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D
import onion11 as O
import onionfc11 as F

REF = {1: "o10", 3: "last", 6: "last"}
B = ["q_old", "q_new", "stock_dev", "intake_dev", "imp_dev", "rel_dev"]
C = ["b_release", "b_area", "b_import", "b_gap"]
T = ["t_up", "t_down", "t_early", "t_hold", "t_plant"]


def features(o: pd.Timestamp) -> dict:
    s, p = F.state_at(o), F.params_at(o)
    cal = O.planned(s.cal, o.month)[0] if o.month not in (4, 5, 6) else 1.0
    store = o.month in (8, 9, 10, 11, 12, 1, 2, 3)
    want = s.norm_intake * (1 - cal) * 0.9
    f = {"q_old": s.q_old, "q_new": s.q_new, "intake_dev": np.log(s.intake / s.norm_intake), "imp_dev": s.imp_dev, "stock_dev": np.log((s.stock + 20) / (want + 20)) if store else 0.0, "rel_dev": O.logit(s.released) - O.logit(cal) if store else 0.0}
    m = s.price - s.cost if store else 0.0
    f["b_release"] = p.g_margin * m - p.g_loss * s.last_margin - p.g_stock * f["intake_dev"] if store else 0.0       # 앞으로 낼 몫의 앞당김(로짓)
    f["b_area"] = p.area_e * (s.price - s.normal[o.month - 1])                                                     # 다음 작기 면적 반응
    f["b_import"] = p.imp_e * (s.price - s.normal[o.month - 1])
    f["b_gap"] = s.price - float(O.fair(s, p, o.month, s.q_old, s.q_new)[0])                                      # 수급으로 설명 안 되는 가격
    b = D.onion_behav()
    e = b[(b.known <= o) & (b.known > o - pd.Timedelta(days=32))]
    n = lambda t: float((e.type == t).sum())
    f |= {"t_up": n("price_expect_up"), "t_down": n("price_expect_down"), "t_early": n("early_release"), "t_hold": n("hold_back") + n("release_delay")}
    pl = b[(b.known <= o) & b.type.isin(["plant_intent", "plant_actual"]) & b.value.notna() & b.unit.fillna("").str.contains("%")].sort_values("known")
    f["t_plant"] = float(pl.value.iloc[-1]) / 10 if len(pl) and (o - pl.known.iloc[-1]).days < 100 else 0.0
    return f


def ridge(X, y, Z, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    a, z = (X - mu) / sd, (Z - mu) / sd
    w = np.linalg.solve(a.T @ a + alpha * len(a) * np.eye(a.shape[1]), a.T @ np.clip(y, *np.quantile(y, [0.03, 0.97])))
    return np.clip(z, -3, 3) @ w  # 상수항 없음(평균 치우침은 고치지 않는다)


SETS = {"B": B, "C": C, "D": ["sim_move"], "E": ["sim_move", *T], "T": T, "BC": B + C, "B_shuf": B}


def _part(os_, paths):
    return F.run(os_, 7, paths=paths, firms=20, rho=0.8, kappa=0.3), pd.DataFrame([{"origin": o, **features(o)} for o in os_])


def table(first="2012-08", last="2026-10", paths=200) -> pd.DataFrame:
    os_ = F.origins(first, last)
    with ProcessPoolExecutor(4) as ex:
        got = list(ex.map(_part, [os_[i::4] for i in range(4)], [paths] * 4))
    sim, f = pd.concat([a for a, _ in got]), pd.concat([b for _, b in got])
    o = D.old_pred()
    o = o[(o["item"] == "onion") & o.k.isin([1, 3, 6])][["origin", "k", "goal", "on", "actual", "base", "last", "c10", "o10"]]
    z = o.merge(sim[["origin", "k", "sim", "lo", "hi", "now"]], on=["origin", "k"]).merge(f, on="origin")
    z["A"] = [r[REF[int(r["k"])]] for r in z.to_dict("records")]
    z["sim_move"] = z.sim - z.A
    return z.sort_values(["k", "origin"]).reset_index(drop=True)


def walk(z: pd.DataFrame, alpha: float = 1.0, first: int = 2016, sets=SETS) -> pd.DataFrame:
    z = z.copy()
    z["known"] = pd.PeriodIndex(z.goal, freq="M").end_time + pd.Timedelta(days=3)
    rng = np.random.default_rng(5)
    for n, cols in sets.items():
        z[n] = np.nan
        for (k, y), i in z.groupby(["k", z.origin.dt.year]).groups.items():
            a = z[(z.k == k) & (z.known < pd.Timestamp(y, 1, 1)) & z.A.notna()]
            if y < first or len(a) < 40:
                continue
            X, T_ = a[cols].to_numpy(float), z.loc[i, cols].to_numpy(float)
            if n == "B_shuf":
                X = X[rng.permutation(len(X))]
            z.loc[i, n] = z.loc[i, "A"] + ridge(X, (a.actual - a.A).to_numpy(), T_, alpha)
    z["F"] = 0.5 * z.A + 0.5 * z[["B", "C", "D", "E"]].mean(axis=1)
    return z


def score(z, cols, by="k"):
    e = pd.DataFrame({c: np.abs(np.exp(z[c] - z.actual) - 1) * 100 for c in cols})
    return e.groupby([z[b] for b in ([by] if isinstance(by, str) else by)]).mean().round(2)


if __name__ == "__main__":
    z = table(last="2021-11")
    z.to_parquet(D.W / "r11/onion_dev_table.parquet")
    for al in (0.3, 1.0, 3.0):
        q = walk(z, al)
        q = q[(q.goal >= "2016-01") & (q.goal <= "2021-12") & q.B.notna()]
        print(al, len(q)); print(score(q, ["A", "base", "sim", *SETS, "F"]).to_string())
