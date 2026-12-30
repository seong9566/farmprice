"""13차 통합 모델: 계속 배우는 결합(stacker)과 12차 예측 사이를, 2021년까지의 성적만으로 칸마다 고른다(H6, H11).

    python scripts/research/r13/final13.py dev --name NM    # 2016~2018로 시작해 2019~2021에서 고르기 -> r13/pick_<목표>.csv
    python scripts/research/r13/final13.py freeze            # frozen13.json (커밋한 뒤 head)
    python scripts/research/r13/final13.py head --name NM    # 2022-01~2026-11 채점 -> r13/final_<목표>.parquet
    python scripts/research/r13/final13.py report            # final13.csv, final13_year.csv

후보 넷: R12 그대로, S(계속 배우는 결합), 둘의 평균, S에 실패 되먹임을 더한 것. 2019~2021년에 R12보다 1% 넘게 나은 것이 없으면 R12를 쓴다.
"""

from __future__ import annotations

import argparse
import json

import experts13 as E
import numpy as np
import pandas as pd
from common13 import A, B, HERE, KO, OUT, SIX, ape, full, holm, judge, view22

A1, A2 = ("2016-01", "2018-12"), ("2019-01", "2021-12")
NAMES = ("D1", "D3", "D7", "D14", "D30", "A7", "A30", "NM", "M3", "M6")
LAM = 5.0
FROZEN = HERE / "frozen13.json"


def rows(m: pd.DataFrame, name: str) -> pd.DataFrame:
    return E.monthly(m, name) if name in ("NM", "M3", "M6") else m[m.name == name].sort_values(["item", "date"]).reset_index(drop=True)


def stack(g: pd.DataFrame, cols: list[str], daily: bool, keep: bool = False):
    """공개된 성적 전부로 날마다 다시 푸는 릿지 결합. 날마다 줄은 서로 겹치므로 규제를 20배로 둔다(한 달 거래일 수)."""
    med = g[cols].median(axis=1)
    Q = g[cols].apply(lambda c: c.fillna(med)).sub(med, axis=0).fillna(0).to_numpy()
    y = np.clip((g.actual - med).to_numpy(float), -0.4, 0.4)
    d, k, out = g.date.to_numpy(), g.known.to_numpy(), med.to_numpy().copy()
    o = np.argsort(k, kind="stable")
    n, p, at = len(g), len(cols), 0
    G, b, cnt = np.zeros((p, p)), np.zeros(p), 0
    P = LAM * 0.02 * (20 if daily else 1) * np.eye(p)
    W = np.full((n, p), np.nan)
    w = np.zeros(p)
    for i in range(n):
        moved = False
        while at < n and k[o[at]] < d[i]:
            j = o[at]
            if np.isfinite(y[j]):
                G += np.outer(Q[j], Q[j])
                b += Q[j] * y[j]
                cnt += 1
                moved = True
            at += 1
        if moved and cnt >= (400 if daily else 24):
            w = np.linalg.solve(G + P, b)
        out[i] += Q[i] @ w
        W[i] = w
    return (out, W) if keep else out


def feed(g: pd.DataFrame, pred: np.ndarray, daily: bool, lam: float = 0.25, half: float = 12.0) -> np.ndarray:
    """실패 되먹임: 공개된 오차의 지수 평균(반감기 12달)의 1/4을 더한다."""
    y, d, k = g.actual.to_numpy(float) - pred, g.date.to_numpy(), g.known.to_numpy()
    o, at, s, v, last, out = np.argsort(k, kind="stable"), 0, 0.0, 0.0, None, pred.copy()
    for i in range(len(g)):
        while at < len(g) and k[o[at]] < d[i]:
            j = o[at]
            if np.isfinite(y[j]):
                q = 1.0 if last is None else 0.5 ** ((k[j] - last) / np.timedelta64(1, "D") / 30.4 / half)
                s, v, last = s * q + y[j], v * q + 1, k[j]
            at += 1
        out[i] = pred[i] + lam * np.clip(s / (v + (20 if daily else 1)), -0.15, 0.15)
    return out


def cands(g: pd.DataFrame, name: str, period=A1) -> tuple[dict, list[str], np.ndarray]:
    daily = name not in ("NM", "M3", "M6")
    cols = E.cols_of(g, False, period)
    s, w = stack(g, cols, daily, True)
    s = pd.Series(s, g.index).fillna(g.r12)
    return {"R12": g.r12, "S": s, "평균": (s + g.r12) / 2, "S+되먹임": pd.Series(feed(g, s.to_numpy(float), daily), g.index)}, cols, w


def dev(name: str) -> None:
    g0, out = rows(E.pool(), name), []
    for item, g in g0.groupby("item"):
        g = g.reset_index(drop=True)
        c, _, _ = cands(g, name)
        v = g.goal.between(*A2) & g.actual.notna()
        e = {k: ape(p[v], g.actual[v]).mean() for k, p in c.items()}
        best = min(e, key=e.get)
        out.append({"target": name, "item": item, "n": int(v.sum()), **e, "pick": best if e[best] < 0.99 * e["R12"] else "R12"})
    r = pd.DataFrame(out)
    r.to_csv(OUT / f"pick_{name}.csv", index=False)
    print(r.round(3).to_string())


def freeze() -> None:
    r = pd.concat([pd.read_csv(OUT / f"pick_{n}.csv") for n in NAMES if (OUT / f"pick_{n}.csv").exists()])
    json.dump({"rule": "2016~2018 준비, 2019~2021 고르기, R12보다 1% 넘게 나을 때만 바꿈", "lam": LAM, "pick": {f"{x.target}|{x.item}": x.pick for x in r.itertuples()}}, open(FROZEN, "w"), ensure_ascii=False, indent=1)
    print(r.pick.value_counts())


def head(name: str) -> None:
    pick, g0, out, ws = json.load(open(FROZEN))["pick"], rows(E.pool(), name), [], []
    for item, g in g0.groupby("item"):
        g = g.reset_index(drop=True)
        c, cols, w = cands(g, name)
        g["S"], g["avgS"], g["Sfb"], g["r13"], g["pick"] = c["S"], c["평균"], c["S+되먹임"], c[pick[f"{name}|{item}"]], pick[f"{name}|{item}"]
        out.append(g)
        ws.append(pd.DataFrame(w, columns=cols).assign(item=item, date=g.date))
    pd.concat(out, ignore_index=True).to_parquet(OUT / f"final_{name}.parquet")
    pd.concat(ws, ignore_index=True).to_parquet(OUT / f"weights_{name}.parquet")


def report() -> None:
    R, Y = [], []
    for name in NAMES:
        f = OUT / f"final_{name}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        for item in SIX:
            g = d[(d["item"] == item) & d.goal.between(*B) & d.actual.notna() & d.r12.notna()]
            j = judge(g.r13, g.r12, g.actual, g.goal, {"M3": 3, "M6": 6}.get(name, 1))
            m = full(g.r13, g.actual, g.now)
            R.append({"target": name, "item": item, "pick": g.pick.iloc[0], "r13": j["cand"], "r12": j["ref"], "S": ape(g.S, g.actual).mean(), "avgS": ape(g.avgS, g.actual).mean(), "Sfb": ape(g.Sfb, g.actual).mean(), "now": ape(g.now, g.actual).mean(), **{k: v for k, v in j.items() if k not in ("cand", "ref")}, **{f"r13_{k}": m[k] for k in ("mae", "rmse", "wape", "median", "p90", "bias", "direction", "n_jump20", "mape_jump20")}, "r12_jump20": full(g.r12, g.actual, g.now)["mape_jump20"], "r12_direction": full(g.r12, g.actual, g.now)["direction"]})
            for y, q in g.groupby(g.goal.str[:4]):
                Y.append({"target": name, "item": item, "year": y, "n": len(q), "r13": ape(q.r13, q.actual).mean(), "r12": ape(q.r12, q.actual).mean()})
    r = pd.DataFrame(R)
    i = r.pick != "R12"
    r["p_holm"] = np.nan
    for _, k in r[i].groupby(r.target.isin(["NM", "M3", "M6"])).groups.items():
        r.loc[k, "p_holm"] = holm(r.p[k])
    r["decision"] = np.where(~i, "12차 유지", np.where((r.raw_decision == "채택 후보") & (r.p_holm < 0.1), "채택 후보", np.where(r.raw_decision.isin(["채택 후보", "작은 개선"]), "작은 개선(보정 전)", r.raw_decision)))
    r.to_csv(OUT / "final13.csv", index=False)
    pd.DataFrame(Y).to_csv(OUT / "final13_year.csv", index=False)
    print(r[["target", "item", "pick", "r13", "r12", "S", "avgS", "Sfb", "gain_pct", "ci_low", "ci_high", "p", "p_holm", "years_won", "worst10_cand", "worst10_ref", "decision"]].round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dev", "freeze", "head", "report"))
    ap.add_argument("--name", nargs="*", default=list(NAMES))
    a = ap.parse_args()
    if a.cmd in ("dev", "head"):
        for n in a.name:
            {"dev": dev, "head": head}[a.cmd](n)
    else:
        {"freeze": freeze, "report": report}[a.cmd]()
