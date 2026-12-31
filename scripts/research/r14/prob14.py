"""확률 예측(부7): 50·80·90·95% 범위와 오름·내림 확률. 폭을 무조건 넓히지 않고 구간 점수(폭 + 벗어난 벌점)로 고른다.

    python prob14.py dev | head      # prob_dev.csv, prob14.csv, prob14.parquet, prob14_updown.csv

오차를 그때의 크기(최근 자기 오차와 변동성)로 나눈 값의 분포를 쓴다. 독립인 오차가 적은 품목은 여섯 품목의 분포를 섞고(w),
실제로 벗어난 횟수에 따라 폭을 날마다 조금씩 고친다(gam, 공개된 정답만). 가운데는 14차 최종 예측이다.
"""

import json
import sys

import numpy as np
import pandas as pd
from common14 import A2, C, OUT, SIX, W, ape, log
from transfer14 import FZ

T = ("D1", "D3", "D7", "D14", "D30", "A7", "A30", "NM", "M3", "M6")
LV = (0.5, 0.8, 0.9, 0.95)
QS = np.array(sorted([(1 - a) / 2 for a in LV] + [0.5] + [1 - (1 - a) / 2 for a in LV]))
D = pd.Timedelta(days=1)


def load(t: str, dev: bool) -> pd.DataFrame:
    if dev:
        from final14 import CAND, frame
        d = frame(t)
        pick = json.load(open(FZ))["final"]
        d["r14"] = np.nan
        for i in SIX:
            k = pick[f"{t}|{i}"]
            z = d["item"] == i
            d.loc[z, "r14"] = d.loc[z, CAND[k]].fillna(d.r12[z]) if k != "12차" else d.r12[z]
    else:
        d = pd.read_parquet(OUT / f"final14_{t}.parquet")
    d["date"], d["known"] = pd.to_datetime(d.date), pd.to_datetime(d.known)
    fr = pd.read_parquet(W / "r13/frame13.parquet", columns=["key", "date", "vol30"]).rename(columns={"key": "item"}).astype({"item": str}).sort_values("date")
    d = pd.merge_asof(d[["item", "date", "goal", "known", "now", "actual", "r12", "r13", "r14"]].sort_values("date"), fr, on="date", by="item", tolerance=20 * D)
    if t[0] in "DA":
        d["step"] = d.groupby("item").cumcount() % 5 == 0
    else:
        d["step"] = True
    return d.sort_values(["item", "date"]).reset_index(drop=True)


def bands(d: pd.DataFrame, cfg: dict) -> np.ndarray:
    """분위 QS의 로그 가격. 닷새에 한 번(달 목표는 달마다) 다시 맞춘다."""
    n = len(d)
    out = np.full((n, len(QS)), np.nan)
    e = (d.actual - d.r14).to_numpy()
    dt, kn, stp, mid = d.date.to_numpy(), d.known.to_numpy(), d.step.to_numpy(), d.r14.to_numpy()
    sc = np.full(n, np.nan)
    grp = {i: g.index.to_numpy() for i, g in d.groupby("item")}
    for i, ix in grp.items():                                               # 크기: 공개된 자기 오차의 지수 평균과 변동성을 곱해 섞음
        v = np.sqrt(d.vol30[ix].fillna(d.vol30[ix].median()).clip(lower=1e-3).to_numpy())
        a = np.abs(e[ix])
        o = np.argsort(kn[ix], kind="stable")
        at, s, m = 0, np.nan, np.nan
        hl = 0.5 ** (1 / cfg["half"])
        num = den = 0.0
        for j in range(len(ix)):
            while at < len(ix) and kn[ix[o[at]]] < dt[ix[j]]:
                k = o[at]
                if np.isfinite(a[k]) and stp[ix[k]]:
                    num, den = num * hl + a[k] / v[k], den * hl + 1
                at += 1
            if den > 4:
                sc[ix[j]] = num / den * v[j]
    z = e / sc
    allstep = stp.all()
    shift = {i: 0.0 for i in grp}
    seen = {i: 0 for i in grp}
    for t in np.unique(dt[stp]):
        ok = (kn < t) & np.isfinite(z) & stp
        for i, ix in grp.items():
            j = ix[(dt[ix] >= t)]
            if not len(j):
                continue
            own = z[ix[ok[ix]]]
            pool = z[ok]
            if len(own) < 18:
                continue
            # 폭 고치기: 새로 공개된 정답이 80% 범위를 벗어났으면 조금 넓히고 안이면 조금 줄임
            got = ix[ok[ix]]
            for k in got[seen[i]:]:
                if np.isfinite(out[k, 0]):
                    miss = float(e[k] < out[k, 2] - mid[k] or e[k] > out[k, -3] - mid[k])
                    shift[i] = np.clip(shift[i] + cfg["gam"] * (miss - 0.2), -0.7, 0.7)
            seen[i] = len(got)
            c = cfg["center"] * np.median(own)
            qo = np.quantile(own, np.clip((QS * (len(own) + 1) - 0.5) / len(own), 0, 1))
            qp = np.quantile(pool, QS)
            q = (1 - cfg["w"]) * qo + cfg["w"] * qp
            q = c + (q - q[4]) * np.exp(shift[i]) if cfg["center"] < 1 else q[4] + (q - q[4]) * np.exp(shift[i])
            upto = j[dt[j] < t + np.timedelta64(8 if not allstep else 1, "D")]
            out[upto] = mid[upto][:, None] + q[None] * sc[upto][:, None]
    return out


def winkler(lo, hi, y, a) -> np.ndarray:
    """구간 점수(가격의 %): 폭 + 벗어난 만큼 x 2/a. 작을수록 좋다."""
    L, H, Y = np.exp(lo), np.exp(hi), np.exp(y)
    return ((H - L) + 2 / a * np.clip(L - Y, 0, None) + 2 / a * np.clip(Y - H, 0, None)) / Y * 100


def summary(d: pd.DataFrame, q: np.ndarray, per: tuple) -> pd.DataFrame:
    v = d.goal.between(*per) & d.actual.notna() & np.isfinite(q[:, 0])
    rows = []
    for i, g in d[v].groupby("item"):
        z, y = q[g.index], g.actual.to_numpy()
        r = {"item": i, "n": len(g)}
        for a in LV:
            lo, hi = z[:, np.argmin(np.abs(QS - (1 - a) / 2))], z[:, np.argmin(np.abs(QS - (1 + a) / 2))]
            r |= {f"포함 {a:.0%}": ((y >= lo) & (y <= hi)).mean() * 100, f"폭 {a:.0%}": ((np.exp(hi) - np.exp(lo)) / np.exp(g.r14)).mean() * 100, f"점수 {a:.0%}": winkler(lo, hi, y, 1 - a).mean()}
        r["핀볼"] = np.mean([np.where(y >= z[:, k], QS[k] * (y - z[:, k]), (1 - QS[k]) * (z[:, k] - y)).mean() for k in range(len(QS))]) * 100
        rows.append(r)
    return pd.DataFrame(rows)


GRID = {"w0": {"w": 0.0}, "w0.5": {"w": 0.5}, "w1": {"w": 1.0}, "w0.5 고침": {"w": 0.5, "gam": 0.05}, "w1 고침": {"w": 1.0, "gam": 0.05}, "w0.5 가운데": {"w": 0.5, "center": 0.0, "gam": 0.05}, "w0.5 짧게": {"w": 0.5, "half": 12, "gam": 0.05}, "w0.5 많이 고침": {"w": 0.5, "gam": 0.12}}
BASE = {"w": 0.5, "half": 36, "gam": 0.0, "center": 1.0}


def main(cmd: str) -> None:
    from joblib import Parallel, delayed
    if cmd == "dev":
        D_ = {t: load(t, True) for t in T}
        r = Parallel(n_jobs=4)(delayed(lambda t, n, c: summary(D_[t], bands(D_[t], {**BASE, **c}), A2).assign(target=t, cfg=n))(t, n, c) for t in T for n, c in GRID.items())
        r = pd.concat(r)
        r["ok"] = r["포함 80%"].between(75, 85)
        r["rel"] = r["점수 80%"] / r.groupby(["item", "target"])["점수 80%"].transform("mean")
        r["kind"] = np.where(r.target.isin(["NM", "M3", "M6"]), "달", "단기")
        s = r.groupby(["kind", "cfg"]).agg(포함=("포함 80%", "mean"), 맞는칸=("ok", "sum"), 상대점수=("rel", "mean"), 핀볼=("핀볼", "mean"))
        s.to_csv(OUT / "prob_dev.csv")
        for k, x in s.iterrows():
            log("부7 확률", " ".join(k), "A2", "상대 구간 점수", x.상대점수)
        print(s.round(3).to_string())
        z = json.load(open(FZ))
        z["prob"] = {k: GRID[s.loc[k].상대점수.idxmin()] for k in ("단기", "달")}
        json.dump(z, open(FZ, "w"), ensure_ascii=False, indent=1)
        print(z["prob"])
        return
    cfg = json.load(open(FZ))["prob"]
    old = pd.read_parquet(W / "r13/band13.parquet")
    old["date"] = pd.to_datetime(old.date)

    def one(t):
        d = load(t, False)
        q = bands(d, {**BASE, **cfg["달" if t in ("NM", "M3", "M6") else "단기"]})
        s = summary(d, q, C).assign(target=t)
        o = old[old.target == t]
        o = o.assign(cov=((o.actual >= o.lo) & (o.actual <= o.hi)) * 100.0, wid=(np.exp(o.hi) - np.exp(o.lo)) / np.exp(o.r13) * 100, sc=winkler(o.lo, o.hi, o.actual, 0.2)).groupby("item")[["cov", "wid", "sc"]].mean()
        s = s.merge(o.rename(columns={"cov": "13차 포함 80%", "wid": "13차 폭 80%", "sc": "13차 점수 80%"}), left_on="item", right_index=True, how="left")
        x = d.assign(target=t, **{f"q{k:g}": q[:, j] for j, k in enumerate(QS)})
        # 분위 사이를 곧게 이어 확률로
        P = {}
        for nm, th in (("내림3", np.log(0.97)), ("오름3", np.log(1.03)), ("내림5", np.log(0.95)), ("오름5", np.log(1.05)), ("내림10", np.log(0.9)), ("오름10", np.log(1.1)), ("내림20", np.log(0.8)), ("오름20", np.log(1.2)), ("오름0", 0.0)):
            ref = d.now.to_numpy() + th
            c = np.full(len(d), np.nan)
            for j in np.flatnonzero(np.isfinite(q[:, 0]) & np.isfinite(ref)):
                w1, w2 = q[j, 1] - q[j, 0], q[j, -1] - q[j, -2]
                c[j] = np.interp(ref[j], np.r_[q[j, 0] - 2 * w1 - 1e-6, q[j], q[j, -1] + 2 * w2 + 1e-6], np.r_[0, QS, 1])
            P[nm] = c if nm.startswith("내림") else 1 - c
        return s, x.assign(**{f"p_{k}": v for k, v in P.items()})
    r = Parallel(n_jobs=4)(delayed(one)(t) for t in T)
    s, x = pd.concat([a for a, _ in r]), pd.concat([b for _, b in r])
    s.to_csv(OUT / "prob14.csv", index=False)
    x.to_parquet(OUT / "prob14.parquet")
    print(s.pivot(index="item", columns="target", values="포함 80%")[list(T)].round(0).to_string(), "\n맞는 칸", s["포함 80%"].between(75, 85).sum(), "13차", s["13차 포함 80%"].between(75, 85).sum(), "점수비", (s["점수 80%"] / s["13차 점수 80%"]).groupby(s.target).mean().round(3).to_dict(), "폭비", (s["폭 80%"] / s["13차 폭 80%"]).mean())
    v = x[x.goal.between(*C) & x.actual.notna() & x.now.notna()]
    rows = []
    for t, g in v.groupby("target"):
        for nm, f in (("오름0", lambda m: m > 0), ("오름5", lambda m: m > np.log(1.05)), ("내림5", lambda m: m < np.log(0.95)), ("오름10", lambda m: m > np.log(1.1)), ("내림10", lambda m: m < np.log(0.9)), ("오름20", lambda m: m > np.log(1.2)), ("내림20", lambda m: m < np.log(0.8))):
            p, y = g[f"p_{nm}"], f(g.actual - g.now).astype(float)
            k = p.notna()
            p, y = p[k], y[k]
            b = (p * 5).astype(int).clip(0, 4)
            rows.append({"target": t, "사건": nm, "n": len(p), "일어난 몫": y.mean() * 100, "평균 확률": p.mean() * 100, "Brier": ((p - y) ** 2).mean(), "Brier 늘 같은 확률": y.mean() * (1 - y.mean()), "ECE": sum((b == j).mean() * abs(p[b == j].mean() - y[b == j].mean()) for j in range(5) if (b == j).any())})
    u = pd.DataFrame(rows)
    u.to_csv(OUT / "prob14_updown.csv", index=False)
    print(u[u.target.isin(["D30", "NM"])].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
