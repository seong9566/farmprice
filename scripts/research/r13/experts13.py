"""전문가 선택 실험(H5, H6)과 실패 되먹임(H3): 기존 전문가들의 표본 밖 예측을, 그때까지 공개된 성적만 보고 섞거나 고른다.

    python scripts/research/r13/experts13.py --part dev      # 개발 기간에서 설정 고르기 -> r13/expert_dev.csv, frozen13.json
    python scripts/research/r13/experts13.py --part head     # 정한 설정으로 2022년부터 한 번 채점 -> r13/expert_head.csv, expert_pred.parquet

모든 방법은 예측 날짜 d에 known < d 인 줄의 성적만 쓴다. 기준일은 달마다 22일(다음 달·3·6개월)이고 단기는 날마다다.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from common13 import A, B, HERE, OUT, SIX, W, ape, judge, log

POOL = ["last", "g8", "r9", "A", "c10", "g10", "o10", "path12", "C11", "F11", "ridge13", "tree13"]
TWAIT = {"D1": 1, "D3": 3, "D7": 7, "D14": 14, "D30": 30, "A7": 7, "A30": 30}


def known(m: pd.DataFrame) -> pd.Series:
    """정답이 공개되는 날: 단기는 목표일 + 4일, 달 목표는 다음 달 4일."""
    end = pd.PeriodIndex(m.goal, freq="M").end_time.normalize() + pd.Timedelta(days=4)
    short = m.date + pd.to_timedelta(m.name.map(TWAIT).fillna(0), "D") + pd.Timedelta(days=4)
    return pd.Series(np.where(m.name.isin(list(TWAIT)), short, end), m.index)


REP = {"apple": "apple_rep", "pear": "pear_rep"}                  # 달 평균 목표는 그달의 조사 품종으로 잰다
MON7 = ["oper", "base_now", "seas_now", "r4_ridge", "r4_lgbm", "r4_stack", "season_half", "r6_adapt_smooth", "r6_fixed_share", "r6_stacking", "ma30", "mtd", "S_last", "mtd_05", "lgbm_e", "ridge_e", "fm", "r7_stack"]
DAY7 = ["season_half", "ridge", "lgbm", "r4_stack", "ma7", "ma30", "r2_ridge_heads", "fm", "r7_stack"]
OLD = [*dict.fromkeys(f"o_{c}" for c in (*MON7, *DAY7))]
MEM = ["mem_own", "mem_cat"]


def own13(m: pd.DataFrame) -> pd.DataFrame:
    """13차 전문가: 해마다 다시 배우는 릿지·나무(63개 줄 공동), 장기 기억 둘. 달 목표는 대표 줄의 값에서, 단기는 표의 now에서 움직임을 더한다."""
    add = []
    for t, n in (("m1", "NM"), ("m3", "M3"), ("d7", "D7"), ("d30", "D30")):
        for kind, cols in (("ridge", {"해마다": "ridge13"}), ("tree", {"해마다": "tree13"}), ("memory", {"own": "mem_own", "cat": "mem_cat"})):
            fs = [OUT / f"learn_{kind}_{t}.parquet"] if kind != "memory" else [OUT / f"memory_{t}.parquet", OUT / f"memory_{t}_rep.parquet"]
            for f in fs:
                if f.exists():
                    q = pd.read_parquet(f, columns=["key", "date", "now", *cols])
                    add += [pd.DataFrame({"key": q.key.astype(str), "date": q.date, "name": n, "col": v, "lv": q.now, "dy": q[c]}) for c, v in cols.items()]
    q = pd.concat(add)
    back = {v: k for k, v in REP.items()}
    mon = q.name.isin(["NM", "M3"])
    q = q[np.where(mon, ~q.key.isin(list(REP)), ~q.key.isin(list(back)))]
    q["item"] = q.key.replace(back)
    q = q[q["item"].isin(SIX)]
    q = q.pivot(index=["item", "date", "name"], columns="col", values=["dy", "lv"])
    lv = q["lv"].mean(axis=1)
    q = q["dy"].assign(lv=lv).reset_index().sort_values("date")
    m = pd.merge_asof(m.sort_values("date"), q, on="date", by=["item", "name"], tolerance=pd.Timedelta(days=10))
    lev = np.where(m.name.isin(["NM", "M3"]), m.lv, m.now)
    for c in [c for c in q.columns if c not in ("item", "date", "name", "lv")]:
        m[c] = lev + m[c]
    return m.drop(columns="lv")


def pool() -> pd.DataFrame:
    """12차 전문가 표 + 1~7차의 낱개 모델(7차 표) + 13차가 새로 배운 모델. 모두 표본 밖 예측이다."""
    m = pd.read_parquet(W / "r12/main12_final.parquet").rename(columns={"name": "tgt"})
    m["name"], m["item"], m["date"] = m.pop("tgt").astype(str), m["item"].astype(str), pd.to_datetime(m.date)
    a = pd.read_parquet(W / "r7/mon7_pred.parquet", columns=["item", "origin", "k", *MON7])
    a = a[a.k.isin([1, 3, 6])].rename(columns={"origin": "date", **{c: f"o_{c}" for c in MON7}})
    a["name"] = a.pop("k").map({1: "NM", 3: "M3", 6: "M6"})
    d = pd.read_parquet(W / "r7/day7_pred.parquet", columns=["item", "target", "date", *DAY7]).rename(columns={c: f"o_{c}" for c in DAY7})
    d["name"] = d.pop("target").map({"d7": "D7", "d30": "D30", "avg7": "A7", "avg30": "A30"})
    o = pd.concat([a, d], ignore_index=True)
    o["item"] = o["item"].astype(str)
    m = own13(m.merge(o.drop_duplicates(["item", "name", "date"]), on=["item", "name", "date"], how="left"))
    m["known"] = known(m)
    return m.sort_values(["item", "name", "date"]).reset_index(drop=True)


def monthly(m: pd.DataFrame, name: str) -> pd.DataFrame:
    """달마다 22일(없으면 그 앞의 마지막) 줄 하나."""
    g = m[(m.name == name) & (m.date.dt.day <= 22) & (m.date.dt.day >= 12)]
    g = g.assign(_o=g.date.dt.to_period("M")).sort_values("date").drop_duplicates(["item", "_o"], keep="last").drop(columns="_o")
    return g.sort_values(["item", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------- 시장 상태(실시간)

def regimes(m: pd.DataFrame) -> pd.Series:
    """품목마다 상태 셋(차분함·보통·거침)의 여과 확률 중 가장 큰 것. 해마다 1월 1일에 그때까지의 자료로만 다시 맞추고, 그날까지의 값만으로 상태를 정한다."""
    f = pd.read_parquet(OUT / "regime13.parquet")
    k = pd.merge_asof(m[["item", "date"]].reset_index().sort_values("date"), f.sort_values("date"), on="date", by="item", tolerance=pd.Timedelta(days=14))
    return k.set_index("index").state.reindex(m.index).fillna(1).astype(int)


# ---------------------------------------------------------------- 섞는 법

def seq(g: pd.DataFrame, cols: list[str], how: str, par: dict, both: pd.DataFrame | None = None) -> np.ndarray:
    """g: 한 품목·한 목표를 날짜 순서로 놓은 표. 돌려주는 값은 줄마다의 결합 예측."""
    P, y = g[cols].to_numpy(float), g.actual.to_numpy(float)
    E = np.abs(np.expm1(P - y[:, None])) * 100                   # 정답을 모르는 줄은 NaN
    d, k = g.date.to_numpy(), g.known.to_numpy()
    st = g.state.to_numpy() if "state" in g else np.zeros(len(g), int)
    out = np.full(len(g), np.nan)
    cache = {}
    for i in range(len(g)):
        ok = np.isfinite(P[i])
        if how == "equal":
            w = ok.astype(float)
        elif how == "median":
            out[i] = np.nanmedian(P[i])
            continue
        else:
            h = np.flatnonzero((k[:i] < d[i]) & np.isfinite(y[:i]))
            if len(h) < par.get("min", 8):
                w = ok.astype(float)
            else:
                e, age = E[h], (d[i] - d[h]) / np.timedelta64(1, "D") / 30.4
                v = 0.5 ** (age / par["half"])[:, None] * np.isfinite(e)
                if how == "regime":
                    v = v * np.where(st[h] == st[i], 1.0, par["other"])[:, None]
                n = v.sum(0)
                mid = np.nanmedian(e, axis=1, keepdims=True)                             # 줄마다 전문가들의 가운데 오차. 값이 비는 달이 전문가마다 달라, 같은 달끼리의 차이로 잰다
                allc = float((mid * v.max(1, keepdims=True)).sum() / v.max(1).sum())
                rel = np.where(np.isfinite(e), e - mid, 0.0)
                c = np.maximum(allc + (rel * v).sum(0) / (n + par.get("prior", 4)), 0.2 * allc)   # 성적이 짧은 전문가는 가운데로 줄인다
                if how in ("inv", "regime"):
                    w = c ** -par["pow"]
                elif how == "leader":
                    w = (c == np.where(ok, c, np.inf).min()).astype(float)
                elif how == "ewa":
                    w = np.exp(-par["eta"] * (c - c.min()) / max(allc, 1e-9))
                    w = (1 - par["share"]) * w / w.sum() + par["share"] / len(w)
                elif how == "ucb":                                # 한 번에 하나만 고르는 밴딧(고르지 않은 것의 성적도 나중에 알 수 있으므로 낙관 폭은 표본 수로만)
                    sd = np.sqrt(np.nansum((allc + rel - c) ** 2 * v, 0) / np.maximum(n, 1e-9) / np.maximum(n, 1))
                    z = np.where(ok, c - par["kappa"] * sd, np.inf)
                    w = (z == z.min()).astype(float)
                w = np.where(ok, w, 0.0)
        w = w / w.sum()
        out[i] = np.nansum(np.where(ok, P[i], 0) * w)
        if both is not None:
            both.loc[g.index[i], cols] = w
    return out


def stacker(g: pd.DataFrame, cols: list[str], lam: float, half: float | None, least: int = 24, both=None) -> np.ndarray:
    """계속 배우는 결합: 전문가들의 가운데 값에서 출발해, 공개된 성적으로 전문가마다의 몫을 릿지로 배운다. 날마다(여기서는 달마다) 새 정답을 더해 다시 푼다."""
    med = g[cols].median(axis=1)
    Q = g[cols].apply(lambda c: c.fillna(med)).sub(med, axis=0).to_numpy()
    y, d, k = (g.actual - med).to_numpy(float), g.date.to_numpy(), g.known.to_numpy()
    out = med.to_numpy().copy()
    for i in range(len(g)):
        h = np.flatnonzero((k[:i] < d[i]) & np.isfinite(y[:i]))
        if len(h) >= least:
            v = np.ones(len(h)) if half is None else 0.5 ** ((d[i] - d[h]) / np.timedelta64(1, "D") / 30.4 / half)
            X = Q[h]
            t = np.clip(y[h], *np.quantile(y[h], [0.02, 0.98]))
            w = np.linalg.solve((X * v[:, None]).T @ X + lam * 0.02 * np.eye(len(cols)), (X * v[:, None]).T @ t)
            out[i] += Q[i] @ w
            if both is not None:
                both.loc[g.index[i], cols] = w
    return out


def feedback(g: pd.DataFrame, pred: np.ndarray, half: float, lam: float, cap: float = 0.15, need=None) -> np.ndarray:
    """실패 되먹임: 최근에 공개된 오차(로그)의 가중 평균을 lam만큼 더한다. need: 되먹일 오차를 고르는 참·거짓(원인별 되먹임)."""
    y, d, k = g.actual.to_numpy(float), g.date.to_numpy(), g.known.to_numpy()
    r, out = y - pred, pred.copy()
    for i in range(len(g)):
        h = np.flatnonzero((k[:i] < d[i]) & np.isfinite(r[:i]) & (np.ones(i, bool) if need is None else need[:i]))
        if len(h) >= 3:
            v = 0.5 ** ((d[i] - d[h]) / np.timedelta64(1, "D") / 30.4 / half)
            out[i] = pred[i] + lam * np.clip((r[h] * v).sum() / (v.sum() + 1.0), -cap, cap)
    return out


# ---------------------------------------------------------------- 실험

def configs() -> dict[str, tuple[str, dict]]:
    """개발 기간에서 견주는 후보(40개를 넘지 않는다)."""
    c = {"같은 무게": ("equal", {}), "가운데 값": ("median", {})}
    for h in (6, 12, 24, 60):
        for p in (1, 2, 4):
            c[f"과거 오차 무게 h{h} p{p}"] = ("inv", {"half": h, "pow": p})
    for h in (12, 36):
        c[f"최근 1등 따르기 h{h}"] = ("leader", {"half": h})
        c[f"밴딧 h{h}"] = ("ucb", {"half": h, "kappa": 1.0})
    for h in (12, 36):
        for eta in (2.0, 5.0, 10.0):
            c[f"전문가 무게 갱신 h{h} e{eta:g}"] = ("ewa", {"half": h, "eta": eta, "share": 0.1})
    for h in (24, 60):
        for o in (0.0, 0.3):
            c[f"상태별 무게 h{h} o{o:g}"] = ("regime", {"half": h, "pow": 2, "other": o})
    return c


def cols_of(g: pd.DataFrame, mem: bool, per=A) -> list[str]:
    """그 품목·목표에서 개발 기간에 80% 넘게 값이 있는 전문가만. 거의 같은 예측(상관 0.9999 이상)은 하나만 남긴다."""
    v = g[g.goal.between(*per)]
    c = [x for x in [*POOL, *OLD, *(MEM if mem else [])] if x in g and v[x].notna().mean() > 0.5]
    out = []
    for x in c:
        if all((v[x] - v[o]).abs().mean() > 2e-4 for o in out):
            out.append(x)
    return out


def score_all(name: str, period: tuple, cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pool()
    g0 = monthly(m, name)
    g0["state"] = regimes(g0)
    rows, preds = [], []
    for item, g in g0.groupby("item"):
        g = g.sort_values("date").reset_index(drop=True)
        v = g.goal.between(*period) & g.actual.notna()
        dev = g.goal.between(*A) & g.actual.notna()
        res = {"R12": g.r12, "10차": g.A}
        for mem in (False, True):
            cols = cols_of(g, mem)
            tag = " +기억" if mem else ""
            if not mem:
                X0 = np.abs(np.expm1(g.loc[dev, cols].sub(g.actual[dev], axis=0)))
                e = X0.sub(X0.median(axis=1), axis=0).mean()
                res["개발 최고 하나"] = g[e.idxmin()].fillna(g[cols].median(axis=1))
                P, y = g.loc[dev, cols], g.actual[dev]
                from scipy.optimize import nnls
                P = P.apply(lambda c: c.fillna(P.median(axis=1)))
                k = P.notna().all(axis=1) & g.now[dev].notna()
                X = (P[k].sub(g.now[dev][k], axis=0)).to_numpy()
                w, _ = nnls(np.vstack([X, 0.05 * np.eye(len(cols)), 10 * np.ones(len(cols))]), np.r_[(y[k] - g.now[dev][k]).to_numpy(), np.full(len(cols), 0.05 / len(cols)), 10])
                Q = g[cols].apply(lambda c: c.fillna(g[cols].median(axis=1)))
                res["개발에서 정한 고정 무게"] = (Q * w).sum(axis=1) / w.sum()
                res["사후 최고(참고)"] = pd.Series(np.take_along_axis(g[cols].to_numpy(), np.nan_to_num(np.abs(g[cols].to_numpy() - g.actual.to_numpy()[:, None]), nan=9e9).argmin(1)[:, None], 1)[:, 0])
            for n, (how, par) in (cfg or configs()).items():
                res[n + tag] = pd.Series(seq(g, cols, how, par))
        for n, p in res.items():
            rows.append({"target": name, "item": item, "method": n, "n": int(v.sum()), "mape": ape(p[v], g.actual[v]).mean()})
            preds.append(pd.DataFrame({"target": name, "item": item, "date": g.date, "goal": g.goal, "known": g.known, "now": g.now, "actual": g.actual, "state": g.state, "method": n, "pred": p}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("dev", "head"), required=True)
    ap.add_argument("--name", default="NM")
    a = ap.parse_args()
    r, p = score_all(a.name, A if a.part == "dev" else B)
    r.to_csv(OUT / f"expert_{a.part}_{a.name}.csv", index=False)
    p.to_parquet(OUT / f"expert_pred_{a.part}_{a.name}.parquet")
    t = r.pivot_table(index="method", columns="item", values="mape", sort=False)
    t["평균 상대"] = t.div(t.loc["R12"]).mean(axis=1) * 100
    print(t.round(2).to_string())
