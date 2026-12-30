"""가상 거래소 맞추기. 2013~2021년 가격의 특징만 쓰고 2022년부터는 보지 않는다.

    <numba 환경>/bin/python scripts/research/r12/calib12.py moments          # moments12.json: 실제 가격의 특징
    <numba 환경>/bin/python scripts/research/r12/calib12.py search onion 0    # 무작위 탐색 한 조각 -> r12/calib_onion_0.csv
    <numba 환경>/bin/python scripts/research/r12/calib12.py pick              # params12.json
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import market12 as K
import numpy as np
import pandas as pd
from common12 import HERE, OUT, RAW, W

BASE = {"onion": K.Par(), "pork": K.Par(storable=0.0, imp_base=0.30, imp_cap=0.15, cap_s=5.0, loss_s=0.001, loss_f=0.0, loss_w=0.006, lead=7, up=0.35, down=0.11)}
BASE["onion"] = replace(BASE["onion"], up=0.6, down=0.4)
SPACE = {"eps": (0.12, 1.0), "trend": (0.0, 1.3), "signal": (0.1, 2.5), "noise": (0.02, 0.15), "risk": (0.02, 0.12), "urge": (0.005, 0.08), "herd": (0.0, 0.7), "dsd": (0.005, 0.06), "ssd": (0.01, 0.12), "hold": (0.3, 4.0), "mood": (0.0, 0.10)}
SUP_ONION = -1.71  # 11차 onionfc11.elasticity(2022): 2021년까지의 30여 해, 생산량과 7~3월 생산자물가
KEYS = ["vol1", "vol4", "vol13", "ac1", "ac4", "kurt", "skew4", "sup"]


def feats(P: np.ndarray) -> dict:
    x = np.log(P)
    d, d4, d13 = np.diff(x), x[4:] - x[:-4], x[13:] - x[:-13]
    z = (d - d.mean()) / (d.std() + 1e-12)
    ac = lambda v, k: float(np.corrcoef(v[k:], v[:-k])[0, 1])
    q = np.quantile(d4, [0.02, 0.5, 0.98])
    return {"vol1": d.std(), "vol4": d4.std(), "vol13": d13.std(), "ac1": ac(d, 1), "ac4": ac(d4, 4), "kurt": float(min((z**4).mean(), 30)), "skew4": float((q[2] + q[0] - 2 * q[1]) / (q[2] - q[0] + 1e-9))}


def moments() -> None:
    s = pd.read_parquet(W / "r10start/baseline/series8.parquet", columns=["date", "x", "key"])
    out = {}
    for k in ("onion", "pork"):
        w = np.exp(s[s.key == k].set_index("date").x).resample("W").mean().interpolate(limit=3)["2013":"2021"].dropna()
        out[k] = feats(w.to_numpy())
    # 공급 탄력성: 양파는 해마다 (생산량 ÷ 앞 3년)과 (7~3월 값 ÷ 앞 3년), 돼지는 달마다 (도축의 전년 대비)와 (값의 전년 대비)
    out["onion"]["sup"], out["onion"]["sup_n"] = SUP_ONION, 30
    k = pd.read_csv(RAW / "kmta/slaughter.csv").assign(month=lambda t: pd.to_datetime(t.month)).set_index("month").pork.astype(float)
    pm = np.exp(s[s.key == "pork"].set_index("date").x).resample("MS").mean()
    e = pd.DataFrame({"q": np.log(k.rolling(3).mean()).diff(12), "p": np.log(pm.rolling(3).mean()).diff(12)})["2013":"2021"].dropna()
    out["pork"]["sup"], out["pork"]["sup_n"] = float(np.polyfit(e.q, e.p, 1)[0]), len(e)
    json.dump(out, open(HERE / "moments12.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def supply_test(item: str, p: K.Par, warmed: list) -> float:
    """같은 난수에서 한 해 공급을 10% 줄였을 때의 값 변화 ÷ log(0.9)."""
    v = []
    for s, (st, ws) in enumerate(warmed):
        n = 64
        h = np.ones(n)
        lo, hi = (18, n) if item == "onion" else (4, n)
        a = K.run(p, n, 900 + s, 0, st, ws, harvest=h)["out"][:, 0]
        h[lo:] = 0.9
        b = K.run(p, n, 900 + s, 0, st, ws, harvest=h)["out"][:, 0]
        j = slice(26, 64) if item == "onion" else slice(8, 40)
        v.append(np.log(b[j].mean() / a[j].mean()))
    return float(np.mean(v) / np.log(0.9))


def evaluate(item: str, p: K.Par, seeds: int = 2) -> dict:
    f, warmed, bad = [], [], 0.0
    for s in range(seeds):
        st, ws = K.warm(p, 10 + s, 5)
        r = K.run(p, 52 * 9, 100 + s, 0, st, ws)
        P = r["out"][:, 0]
        bad += r["out"][:, 8].mean() + float(P.min() < 0.1) + float(P.max() > 8)
        f.append({**feats(P), "mean": float(np.log(P).mean()), "short": float(r["out"][:, 8].mean())})
        warmed.append((st, ws))
    m = pd.DataFrame(f).mean().to_dict()
    m["sup"], m["bad"] = supply_test(item, p, warmed), bad / seeds
    return m


def loss(m: dict, t: dict) -> float:
    a = sum(np.log(max(m[k], 1e-4) / t[k]) ** 2 for k in ("vol1", "vol4", "vol13"))
    b = ((m["ac1"] - t["ac1"]) / 0.2) ** 2 + ((m["ac4"] - t["ac4"]) / 0.2) ** 2 + 0.3 * np.log(m["kurt"] / t["kurt"]) ** 2 + ((m["skew4"] - t["skew4"]) / 0.3) ** 2
    return float(3 * a + 0.5 * b + 2 * np.log(max(-m["sup"], 0.05) / -t["sup"]) ** 2 + 20 * m["bad"] + max(0, abs(m["mean"]) - 0.25) * 4)


def search(item: str, part: int, n: int = 1200) -> None:
    rng, t, rows = np.random.default_rng(1000 + part), json.load(open(HERE / "moments12.json"))[item], []
    best = []
    for i in range(n):
        if i < n // 2 or not best:
            c = {k: float(rng.uniform(a, b)) for k, (a, b) in SPACE.items()}
        else:                                                       # 뒤 절반은 지금까지 좋았던 곳 둘레
            c = {k: float(np.clip(best[rng.integers(len(best))][1][k] * np.exp(0.25 * rng.normal()) if rng.random() < 0.8 else rng.uniform(a, b), a, b)) for k, (a, b) in SPACE.items()}
        m = evaluate(item, replace(BASE[item], **c))
        v = loss(m, t)
        v = v if np.isfinite(v) else 1e6
        best = sorted([*best, (v, c)], key=lambda z: z[0])[:15]
        rows.append({"loss": v, **c, **{f"m_{k}": x for k, x in m.items()}})
    pd.DataFrame(rows).sort_values("loss").to_csv(OUT / f"calib_{item}_{part}.csv", index=False)


def pick() -> None:
    out, t = {}, json.load(open(HERE / "moments12.json"))
    for item in BASE:
        d = pd.concat([pd.read_csv(f) for f in OUT.glob(f"calib_{item}_*.csv")]).sort_values("loss")
        top = d.head(12)
        res = [(np.mean([loss(evaluate(item, replace(BASE[item], **{k: r[k] for k in SPACE}), 6), t[item])]), {k: float(r[k]) for k in SPACE}) for _, r in top.iterrows()]
        v, c = min(res, key=lambda z: z[0])
        m = evaluate(item, replace(BASE[item], **c), 12)
        out[item] = {"params": c, "loss": v, "sim": m, "real": t[item]}
        print(item, round(v, 2), {k: (round(m[k], 3), round(t[item][k], 3)) for k in KEYS}, "품절", round(m["short"], 4), c)
    json.dump(out, open(HERE / "params12.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"moments": moments, "pick": pick}[sys.argv[1]]() if sys.argv[1] in ("moments", "pick") else search(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1200)
