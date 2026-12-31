"""H6. 급등락 경보. 7·14·30·60·90일, 5·10·15·20%, 오름·내림, 하루 가격과 7일 평균(지속)을 따로. -> alarm15.csv, alarm15_item.csv, alarm_{h}_{kind}.parquet

    python alarm15.py fit --h 30 | score

일어난 것(기준일 t에서 본 앞날): 하루 = 앞으로 h일 안 하루라도 x가 지금보다 문턱 넘게 움직임. 지속 = 7일 평균이 지금의 7일 평균에서 문턱을 넘고, 그 뒤 14일 평균도 문턱의 절반 이상.
경보: 확률이 문턱을 넘으면 한 번 울리고, 일이 나거나 h일이 지날 때까지 다시 울리지 않는다.
사건(놓친 것을 셀 때): 지난 h일의 꼭지(바닥)에서 문턱만큼 내려온(올라온) 날 하나. 문턱의 절반을 되돌려야 다음 사건을 센다.
"""

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from common15 import OUT, W, boot, log
from numba import njit
from turn15 import SIXK, series

HS, TH = (7, 14, 30, 60, 90), (0.05, 0.10, 0.15, 0.20)
YEARS = range(2018, 2027)


def ahead(v, h, kind):
    """날마다: 앞 h일의 (최대 오름, 최대 내림) 경로에서 문턱을 넘는 첫날을 뒤에서 계산하기 위한 배열을 돌려준다."""
    n = len(v)
    F = np.full((n, h), np.nan, np.float32)
    for k in range(1, h + 1):
        F[: n - k, k - 1] = v[k:] - v[:-k]
    return F


def rows(h, kind):
    out = []
    for i, s in series().items():
        x, w = s.to_numpy(), s.rolling(7, min_periods=5).mean().to_numpy()
        a14 = s[::-1].rolling(14, min_periods=8).mean()[::-1].to_numpy()          # 그날부터 14일 평균
        ref = x if kind == "하루" else w
        F = ahead(ref, h, kind)
        T = pd.Series(s)
        f = pd.DataFrame({"item": i, "date": s.index, "ref": ref})
        for k in (3, 7, 14, 30, 60, 90, 180, 365):
            f[f"c{k}"] = x - T.shift(k).to_numpy()
        for k in (30, 90, 365, 1095):
            r = T.rolling(k, min_periods=k // 2)
            f[f"m{k}"] = x - r.mean().to_numpy()
        f["wk"] = x - w
        d = T.diff().where(lambda z: z != 0)
        f["v30"], f["v180"] = d.rolling(45, min_periods=8).std().to_numpy(), d.rolling(270, min_periods=40).std().to_numpy()
        hi, lo = T.rolling(365, min_periods=150).max().to_numpy(), T.rolling(365, min_periods=150).min().to_numpy()
        f["pos"] = (x - lo) / np.clip(hi - lo, 0.02, None)
        ws = pd.Series(w, s.index)
        past = np.column_stack([(ws.shift(365 * j - h) - ws.shift(365 * j)).to_numpy() for j in range(1, 6)])
        ok = np.isfinite(past)
        cnt = ok.sum(1)
        f["sea"] = np.where(cnt >= 2, np.where(ok, past, 0).sum(1) / np.maximum(cnt, 1), np.nan)
        with np.errstate(all="ignore"):
            up_, dn_ = np.where(ok, past, -9).max(1), np.where(ok, past, 9).min(1)
        f["seamax"], f["seamin"] = np.where(cnt >= 2, up_, np.nan), np.where(cnt >= 2, dn_, np.nan)
        f["mon"] = s.index.month
        for th in TH:
            for sg, nm in ((1, "u"), (-1, "d")):
                hit = sg * F > np.log(1 + th) if sg > 0 else F < np.log(1 - th)
                if kind == "지속":
                    keep = np.zeros_like(hit)
                    for k in range(1, h + 1):
                        z = np.full(len(x), np.nan)
                        z[: len(x) - k] = a14[k:] - ref[:-k]
                        keep[:, k - 1] = sg * z >= abs(np.log(1 + sg * th)) / 2
                    hit &= keep
                f[f"{nm}{int(th * 100)}"] = np.where(hit.any(1), hit.argmax(1) + 1, 0)
        full = np.isfinite(F[:, -1]) & (True if kind == "하루" else np.isfinite(pd.Series(a14).shift(-h).to_numpy()))
        f["done"] = full
        seen = s.notna() & (s.index.weekday < 5) & np.isfinite(f.m365.to_numpy())
        out.append(f[seen.to_numpy()])
    return pd.concat(out, ignore_index=True)


BASE = ["c3", "c7", "c14", "c30", "c60", "c90", "c180", "c365", "m30", "m90", "m365", "m1095", "wk", "v30", "v180", "pos", "sea", "seamax", "seamin", "mon"]


def fit(h, kind):
    f = rows(h, kind)
    yr = f.date.dt.year.to_numpy()
    tr = f.done.to_numpy() & (f.date.dt.weekday == 2).to_numpy()               # 배우기는 수요일 줄만(겹침을 줄임)
    X = f[BASE].astype(np.float32).to_numpy()
    for nm in "ud":
        for y in YEARS:
            a = tr & (f.date + pd.Timedelta(days=h + 15) < f"{y}-01-01").to_numpy() & (yr >= 2012)
            z = yr == y
            XX = np.vstack([np.column_stack([X[a], np.full(a.sum(), th)]) for th in TH])
            yy = np.concatenate([(f.loc[a, f"{nm}{int(th * 100)}"] > 0).to_numpy() for th in TH]).astype(int)
            m = lgb.LGBMClassifier(n_estimators=140, learning_rate=0.06, num_leaves=15, min_child_samples=150, colsample_bytree=0.5, subsample=0.6, subsample_freq=1, reg_lambda=20, max_bin=63, verbose=-1, num_threads=1, random_state=15, monotone_constraints=[0] * len(BASE) + [-1]).fit(XX, yy)
            for th in TH:
                f.loc[z, f"p{nm}{int(th * 100)}"] = m.predict_proba(np.column_stack([X[z], np.full(z.sum(), th)]))[:, 1]
    keep = ["item", "date", "ref", "done", "sea", "seamax", "seamin", "v30", *[f"{a}{int(t * 100)}" for a in ("u", "d", "pu", "pd") for t in TH]]
    f[yr >= 2018][keep].to_parquet(OUT / f"alarm_{h}_{'day' if kind == '하루' else 'hold'}.parquet")
    print(h, kind, len(f))


@njit(cache=True)
def walk(item, day, score, hit, done, cut, h):
    """경보 자리와 결과(며칠 뒤, 0이면 거짓)."""
    n, busy, cur = len(day), -1, -1
    A, Rz = [np.int64(0) for _ in range(0)], [np.int64(0) for _ in range(0)]
    for t in range(n):
        if item[t] != cur:
            cur, busy = item[t], -1
        if day[t] <= busy or not done[t]:
            continue
        if score[t] >= cut:
            A.append(np.int64(t))
            Rz.append(np.int64(hit[t]))
            busy = day[t] + (hit[t] if hit[t] > 0 else h)
    return A, Rz


@njit(cache=True)
def events(item, day, x, th, h, sg):
    """sg=1 오름. 지난 h일의 바닥에서 th 넘게 오른 첫날."""
    out = [np.int64(0) for _ in range(0)]
    cur, armed, ext, start = -1, True, 0.0, 0
    for t in range(len(day)):
        if item[t] != cur:
            cur, armed, start = item[t], True, t
        while day[start] < day[t] - h:
            start += 1
        v = sg * x[t]
        if armed:
            b = v
            for j in range(start, t):
                if sg * x[j] < b:
                    b = sg * x[j]
            if v - b >= th:
                out.append(np.int64(t))
                armed, ext = False, v
        else:
            ext = max(ext, v)
            if ext - v >= th / 2:
                armed, start = True, t
    return out


def one(f, sc, nm, th, h, cut):
    k = f"{nm}{int(th * 100)}"
    return walk(f.code.to_numpy(np.int64), f.day.to_numpy(np.int64), sc.astype(float), f[k].to_numpy(np.int64), f.done.to_numpy(bool), float(cut), h)


def stat(f, A, Rz, ev, h):
    A, Rz = np.array(A, int), np.array(Rz, int)
    if not len(A):
        return {"경보": 0, "정밀도": np.nan, "재현율": 0.0, "7일 앞 재현율": 0.0, "앞선 날(중앙)": np.nan}
    item, day = f.code.to_numpy(), f.day.to_numpy()
    ai, ad = item[A], day[A]
    got = got7 = 0
    for e in ev:
        q = ad[(ai == item[e]) & (ad < day[e]) & (ad >= day[e] - h)]
        got += len(q) > 0
        got7 += (q <= day[e] - 7).any()
    return {"경보": len(A), "정밀도": (Rz > 0).mean() * 100, "재현율": got / max(len(ev), 1) * 100, "7일 앞 재현율": got7 / max(len(ev), 1) * 100, "앞선 날(중앙)": float(np.median(Rz[Rz > 0])) if (Rz > 0).any() else np.nan}


def score(hs, tag):
    from sklearn.metrics import roc_auc_score
    rowsout, items, need = [], [], 0.8
    for h in hs:
        for kd, kind in (("day", "하루"), ("hold", "7일 평균·지속")):
            g = pd.read_parquet(OUT / f"alarm_{h}_{kd}.parquet").sort_values(["item", "date"]).reset_index(drop=True)
            g["code"], g["day"] = g["item"].astype("category").cat.codes.astype(np.int64), (g.date - pd.Timestamp("2010-01-01")).dt.days
            dv, ev = g[g.date < pd.Timestamp("2022-01-01") - pd.Timedelta(days=h + 15)].reset_index(drop=True), g[(g.date >= "2022-01-01")].reset_index(drop=True)
            for th in TH:
                for nm, sg, ko in (("u", 1, "오름"), ("d", -1, "내림")):
                    k = f"{nm}{int(th * 100)}"
                    sc = dv[f"p{k}"].to_numpy()
                    best, pick = (0, 1.01), None
                    for cut in np.round(np.arange(0.2, 0.99, 0.02), 2):
                        A, Rz = one(dv, sc, nm, th, h, cut)
                        if len(A) < 20:
                            break
                        pr = np.mean(np.array(Rz) > 0)
                        if pr >= need:
                            pick = cut
                            break
                        if pr > best[0]:
                            best = (pr, cut)
                    ok = pick is not None
                    cut = pick if ok else best[1]
                    E = events(ev.code.to_numpy(), ev.day.to_numpy(), ev.ref.to_numpy(), abs(np.log(1 + sg * th)), h, sg)
                    if kd == "hold":                                             # 지속 사건: 넘은 뒤 14일 평균이 문턱의 절반 넘게 남은 것만
                        nx = ev.groupby("code").ref.transform(lambda s_: s_[::-1].rolling(10, min_periods=5).mean()[::-1]).to_numpy()
                        E = [e for e in E if sg * (nx[e] - ev.ref.to_numpy()[e]) > -abs(np.log(1 + sg * th)) / 2]
                    A, Rz = one(ev, ev[f"p{k}"].to_numpy(), nm, th, h, cut)
                    d = ev[ev.done]
                    yv = (d[k] > 0).astype(int)
                    base = {"며칠 안": h, "문턱(%)": int(th * 100), "방향": ko, "가격": kind, "개발에서 정밀도 80% 가능": ok, "컷": cut, "사건 수": len(E), "평소 비율(%)": yv.mean() * 100}
                    m = stat(ev, A, Rz, E, h)
                    auc = lambda s_: roc_auc_score(yv, s_) if 0 < yv.sum() < len(yv) else np.nan
                    rowsout.append({**base, "규칙": "15차 모델", "AUC": auc(d[f"p{k}"]), **m})
                    for rn, col in (("평년 계절", (sg * ev.sea).fillna(-9)), ("지난 다섯 해 최대", (ev.seamax if sg > 0 else -ev.seamin).fillna(-9)), ("변동성", ev.v30.fillna(0))):
                        s_ = col.to_numpy(float)
                        lo, hi_ = 0.0, 1.0                                       # 경보 횟수가 모델과 같아지는 문턱
                        if m["경보"]:
                            for _ in range(14):
                                mid = (lo + hi_) / 2
                                n_ = len(one(ev, s_, nm, th, h, np.quantile(s_, mid))[0])
                                lo, hi_ = (mid, hi_) if n_ > m["경보"] else (lo, mid)
                            q = stat(ev, *one(ev, s_, nm, th, h, np.quantile(s_, hi_)), E, h)
                        else:
                            q = m
                        rowsout.append({**base, "규칙": rn, "AUC": auc(col[ev.done]), **q})
                    log("H6 경보", f"{h}일 {k} {kind}", "평가", "정밀도", np.nan_to_num(m["정밀도"]))
                    if len(A):
                        a = pd.DataFrame({"item": ev["item"].to_numpy()[A], "ok": np.array(Rz) > 0})
                        for i, ko_i in SIXK.items():
                            z = a[a["item"] == i]
                            e_ = [e for e in E if ev["item"].iat[e] == i]
                            sub = ev[ev["item"] == i]
                            s6 = stat(ev, [t for t in A if ev["item"].iat[t] == i], [r for t, r in zip(A, Rz) if ev["item"].iat[t] == i], e_, h)
                            items.append({**{x: base[x] for x in ("며칠 안", "문턱(%)", "방향", "가격")}, "품목": ko_i, "사건 수": len(e_), **s6})
    pd.DataFrame(rowsout).to_csv(OUT / f"alarm15_part{tag}.csv", index=False)
    pd.DataFrame(items).to_csv(OUT / f"alarm15_item_part{tag}.csv", index=False)


def merge():
    r = pd.concat([pd.read_csv(OUT / f"alarm15_part{h}.csv") for h in HS])
    r.to_csv(OUT / "alarm15.csv", index=False)
    pd.concat([pd.read_csv(OUT / f"alarm15_item_part{h}.csv") for h in HS]).to_csv(OUT / "alarm15_item.csv", index=False)
    print(r[(r.규칙 == "15차 모델")].drop(columns="규칙").round(2).to_string())
    b = r[r.규칙 != "15차 모델"].groupby(["며칠 안", "문턱(%)", "방향", "가격"]).정밀도.max()
    m = r[r.규칙 == "15차 모델"].set_index(["며칠 안", "문턱(%)", "방향", "가격"])
    print("단순 규칙보다 정밀도 높은 칸", (m.정밀도 > b.reindex(m.index)).sum(), "/", m.정밀도.notna().sum(), "| 80/80 칸", ((m.정밀도 >= 80) & (m.재현율 >= 80)).sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--h", type=int, default=30)
    ap.add_argument("--kind", default="하루")
    a = ap.parse_args()
    fit(a.h, a.kind) if a.cmd == "fit" else score([a.h], a.h) if a.cmd == "score" else merge()
