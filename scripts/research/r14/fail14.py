"""크게 틀릴 모델을 미리 찾아 빼기(H2)와, 모델이 많아 우연히 맞는 몫 재기.

    python fail14.py dev  --name NM     # 2016~2021 -> fail_dev_NM.csv
    python fail14.py head --name NM     # frozen14.json의 설정으로 2022-01부터 -> fail_NM.parquet, fail_auc_NM.csv
    python fail14.py luck --name NM     # 정답을 보고 고른 최고가 얼마나 우연인가 -> luck_NM.csv

전문가 풀은 13차와 같다(품목마다 개발 기간에 절반 넘게 값이 있던 모델). pool14이면 해외 경험 모델 둘을 더한다.
예상 오차 모델은 품목과 전문가를 모두 모은 나무 하나로, 해마다 1월 1일에 그때까지 정답이 공개된 달만 보고 다시 배운다.
크게 실패 = 그달 전문가들의 가운데 오차보다 1.5배 넘게 틀리고, 그달 하위 4분의 1에 든 예측.
"""

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from common14 import A, C, KO, OUT, SIX, W, ape, log
from transfer14 import FZ

NEW = {"T14_셋": "P|tree|전이 셋", "T14_해외": "P|tree|해외만"}


def load(name: str, pool14: bool = False) -> dict[str, tuple[pd.DataFrame, list[str]]]:
    import experts13 as E
    d = pd.read_parquet(W / f"r13/final_{name}.parquet")
    d["date"], d["known"] = pd.to_datetime(d.date), pd.to_datetime(d.known)
    if name[0] in "DA":                                                     # 날마다의 예측은 겹치므로 주마다 하나
        d = d.assign(_w=d.date.dt.to_period("W")).drop_duplicates(["item", "_w"]).drop(columns="_w")
    if pool14:
        h = {"NM": 1, "M3": 3, "M6": 6}[name]
        t = pd.read_parquet(OUT / f"tr_{h}.parquet")
        t = t[~t["item"].isin(["apple", "pear"])].assign(item=lambda x: x["item"].replace({"apple_rep": "apple", "pear_rep": "pear"}))
        d = d.merge(t.rename(columns={v: k for k, v in NEW.items()})[["item", "goal", *NEW]], on=["item", "goal"], how="left")
    out = {}
    for item in SIX:
        g = d[(d["item"] == item) & (d.goal <= C[1])].sort_values("date").reset_index(drop=True)
        cols = E.cols_of(g, False, A)
        out[item] = (g, cols + [c for c in NEW if pool14])
    return out


def feats(g: pd.DataFrame, cols: list[str], code: int) -> pd.DataFrame:
    P, y, now = g[cols].to_numpy(float), g.actual.to_numpy(float), g.now.to_numpy(float)
    E = np.abs(np.expm1(P - y[:, None])) * 100
    mid = np.nanmedian(P, axis=1)
    spread = np.nanmean(np.abs(P - mid[:, None]), axis=1) + 1e-4
    em = np.nanmedian(E, axis=1)
    R = np.log((E + 0.5) / (em[:, None] + 0.5))
    d, k, mon = g.date.to_numpy(), g.known.to_numpy(), pd.PeriodIndex(g.goal, freq="M").month.to_numpy()
    n, p = P.shape
    day = np.timedelta64(1, "D")
    rows = []
    wrong = (R > np.log(1.5)) & (E >= np.nanquantile(E, 0.75, axis=1)[:, None])
    for i in range(n):
        h = np.flatnonzero((k[:i] < d[i]) & np.isfinite(y[:i]))
        if len(h) < 6:
            continue
        age = (d[i] - d[h]) / day / 30.4
        r, w = R[h], wrong[h]
        fin = np.isfinite(r)
        def mean(v, wt, pr):
            wt = wt[:, None] * fin
            return np.nansum(np.where(fin, v, 0) * wt, axis=0) / (wt.sum(0) + pr)
        dev = P[i] - mid[i]
        sm = np.abs((mon[h] - mon[i] + 6) % 12 - 6) <= 1
        own = np.nansum(np.where(fin, np.abs(P[h] - mid[h][:, None]), 0), axis=0) / np.maximum(fin.sum(0), 1) + 1e-4
        # 이 전문가가 가운데에서 위(아래)로 벗어났을 때 옳았던 몫
        side = np.sign(P[h] - mid[h][:, None]) == np.sign(dev)
        rows.append(pd.DataFrame({"i": i, "expert": cols, "r12m": mean(r, 0.5 ** (age / 12), 3), "r36m": mean(r, 0.5 ** (age / 36), 6), "last": np.where(np.isfinite(r[-1]), r[-1], 0), "fail": mean(w, 0.5 ** (age / 24), 4), "season": np.nansum(np.where(fin & sm[:, None], r, 0), 0) / ((fin & sm[:, None]).sum(0) + 4), "sided": np.nansum(np.where(fin & side, r, 0), 0) / ((fin & side).sum(0) + 6), "dev": dev / spread[i], "adev": np.abs(dev) / spread[i], "devown": np.abs(dev) / own, "move": (P[i] - now[i]) / (spread[i] + 0.01), "amove": (np.abs(P[i] - now[i]) - np.abs(mid[i] - now[i])) / spread[i], "spread": spread[i] / (np.nanmean(spread[h]) + 1e-4), "hist": np.log(np.nanmean(em[h[-6:]]) + 0.5) - np.log(np.nanmean(em[h]) + 0.5), "n": len(h), "R": R[i], "wrong": wrong[i].astype(float), "e": E[i], "ok": np.isfinite(P[i])}))
    x = pd.concat(rows, ignore_index=True)
    return x.assign(code=code)


FEAT = ["r12m", "r36m", "last", "fail", "season", "sided", "dev", "adev", "devown", "move", "amove", "spread", "hist", "code"]


def predict(data: dict) -> pd.DataFrame:
    """전문가마다의 예상 상대 오차(rhat)와 크게 실패할 확률(phat)."""
    xs = []
    for q, (item, (g, cols)) in enumerate(data.items()):
        x = feats(g, cols, q)
        x["item"], x["date"], x["known"], x["goal"] = item, g.date.to_numpy()[x.i], g.known.to_numpy()[x.i], g.goal.to_numpy()[x.i]
        xs.append(x)
    x = pd.concat(xs, ignore_index=True)
    x["rhat"], x["phat"] = x.r36m, x.fail
    yr = x.date.dt.year
    par = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=80, subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=20, verbose=-1, num_threads=2, random_state=14)
    for y in sorted(yr.unique()):
        a, z = (x.known < pd.Timestamp(f"{y}-01-01")) & x.R.notna(), yr == y
        if a.sum() < 1500:
            continue
        x.loc[z, "rhat"] = np.mean([lgb.LGBMRegressor(**{**par, "random_state": s}).fit(x.loc[a, FEAT], x.R[a].clip(-2, 2)).predict(x.loc[z, FEAT]) for s in (14, 15, 16)], axis=0)
        x.loc[z, "phat"] = np.mean([lgb.LGBMClassifier(**{**par, "random_state": s}).fit(x.loc[a, FEAT], x.wrong[a]).predict_proba(x.loc[z, FEAT])[:, 1] for s in (14, 15, 16)], axis=0)
    return x


def combine(P: np.ndarray, S: np.ndarray, how: str, par: float, agg: str) -> np.ndarray:
    """P: 달 x 전문가 예측. S: 나쁠수록 큰 점수. drop이면 점수가 나쁜 par 몫을 뺀다."""
    out = np.full(len(P), np.nan)
    for i, (p, s) in enumerate(zip(P, S)):
        ok = np.isfinite(p) & np.isfinite(s)
        if not ok.any():
            continue
        q, z = p[ok], s[ok]
        if how == "drop":
            keep = np.argsort(z, kind="stable")[: max(3, int(np.ceil(len(z) * (1 - par))))]
            out[i] = q[keep].mean() if agg == "평균" else np.median(q[keep])
        elif how == "soft":
            w = np.exp(-par * (z - z.min()))
            out[i] = (q * w).sum() / w.sum()
    return out


def methods(data: dict, x: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """한 줄 = 품목 x 달, 열 = 결합 방법. cfg가 없으면 모든 설정을 만든다."""
    res = []
    for item, (g, cols) in data.items():
        q = x[x["item"] == item]
        z = {c: q.pivot(index="i", columns="expert", values=c).reindex(columns=cols) for c in ("r36m", "r12m", "rhat", "phat", "adev")}
        ix = z["rhat"].index.to_numpy()
        h = g.iloc[ix].reset_index(drop=True)
        P = h[cols].to_numpy(float)
        Z = {k: v.to_numpy(float) for k, v in z.items()}
        o = h[["item", "date", "known", "goal", "now", "actual", "r12", "r13", "S"]].copy()
        o["같은 무게"], o["가운데 값"] = np.nanmean(P, axis=1), np.nanmedian(P, axis=1)
        for d in (0.3, 0.5):
            o[f"양끝 제외 {d:g}"] = combine(P, Z["adev"], "drop", d, "평균")
            for a in ("평균", "가운데"):
                o[f"과거 하위 제외 {d:g} {a}"] = combine(P, Z["r36m"], "drop", d, a)
                o[f"예상 오차 제외 {d:g} {a}"] = combine(P, Z["rhat"], "drop", d, a)
                o[f"실패 확률 제외 {d:g} {a}"] = combine(P, Z["phat"], "drop", d, a)
        for e in (2.0, 5.0, 10.0):
            o[f"예상 오차 무게 {e:g}"] = combine(P, Z["rhat"], "soft", e, "")
            o[f"과거 오차 무게 {e:g}"] = combine(P, Z["r36m"], "soft", e, "")
        # 자신 없으면 12차로: 예상 오차 무게가 지난 24번 동안 12차보다 못했으면 12차를 쓴다
        for e in (5.0,):
            m = o[f"예상 오차 무게 {e:g}"]
            gap = pd.Series(ape(m, o.actual) - ape(o.r12, o.actual))
            k, d0 = o.known.to_numpy(), o.date.to_numpy()
            use = [gap[(k < t) & gap.notna().to_numpy()].tail(24).mean() < 0 for t in d0]
            o["자신 없으면 12차"] = np.where(use, m, o.r12)
            o["12차와 반반"] = (m + o.r12) / 2
        # 13차의 계속 배우는 결합에서, 크게 실패할 것 같은 전문가의 벗어난 몫만 지움
        res.append(o)
    r = pd.concat(res, ignore_index=True)
    return r


def score(r: pd.DataFrame, per: tuple) -> pd.DataFrame:
    v = r[r.goal.between(*per) & r.actual.notna()]
    c = [k for k in r if k not in ("item", "date", "known", "goal", "now", "actual")]
    t = pd.DataFrame({k: pd.Series(ape(v[k], v.actual), v.index).groupby(v["item"]).mean() for k in ["now", *c]}).T[list(SIX)]
    t["평균"] = t.mean(axis=1)
    t["12차 대비"] = (1 - t[list(SIX)].div(t.loc["r12", list(SIX)])).mean(axis=1) * 100
    return t


def luck(name: str, n: int = 300) -> pd.DataFrame:
    """정답을 보고 달마다 고른 최고의 오차와, 같은 크기로 벗어나지만 정보는 없는 가짜 전문가들로 고른 최고의 오차.

    가짜: 가운데 값에서 벗어난 묶음(그달의 전문가 전체)을 다른 달의 것과 맞바꾼다. 전문가 수, 벗어나는 크기, 서로의 닮음은 그대로고 그달에 대한 정보만 사라진다.
    """
    rng, out = np.random.default_rng(14), []
    for item, (g, cols) in load(name).items():
        v = g[g.goal.between(*C) & g.actual.notna()].reset_index(drop=True)
        P, y = v[cols].to_numpy(float), v.actual.to_numpy(float)
        mid = np.nanmedian(P, axis=1)
        D = P - mid[:, None]
        best = np.nanmin(ape(P, y[:, None]), axis=1)
        fake, one = [], []
        for _ in range(n):
            j = rng.permutation(len(v))
            e = ape(mid[:, None] + D[j] * rng.choice([-1, 1], (len(v), 1)), y[:, None])
            fake.append(np.nanmin(e, axis=1).mean())
        e = pd.DataFrame(ape(P, y[:, None]), columns=cols)
        out.append({"item": item, "전문가 수": len(cols), "12차": ape(v.r12, y).mean(), "13차": ape(v.r13, y).mean(), "가운데 값": ape(mid, y).mean(), "달마다 최고(정답 보고)": best.mean(), "가짜 전문가로 고른 최고": np.mean(fake), "가짜 5%": np.quantile(fake, 0.05), "가짜 95%": np.quantile(fake, 0.95), "내내 하나만 최고(정답 보고)": e.mean().min(), "그 하나": e.mean().idxmin()})
    r = pd.DataFrame(out)
    r["우연으로 설명되는 몫(%)"] = (r["가운데 값"] - r["가짜 전문가로 고른 최고"]) / (r["가운데 값"] - r["달마다 최고(정답 보고)"]) * 100
    r.to_csv(OUT / f"luck_{name}.csv", index=False)
    return r


def main(cmd: str, name: str) -> None:
    from sklearn.metrics import roc_auc_score
    if cmd == "luck":
        print(luck(name).round(2).T.to_string())
        return
    for p14 in ([False, True] if name == "NM" else [False]):
        tag = " +해외" if p14 else ""
        data = load(name, p14)
        x = predict(data)
        r = methods(data, x)
        if not p14:
            r.to_parquet(OUT / f"failall_{name}.parquet")
        per = A if cmd == "dev" else C
        t = score(r, per)
        v = x[x.goal.between(*per) & x.R.notna()]
        auc = v.groupby("item").apply(lambda g: pd.Series({"실패 비율": g.wrong.mean(), "AUC 모델": roc_auc_score(g.wrong, g.phat), "AUC 과거 성적": roc_auc_score(g.wrong, g.fail), "AUC 벗어난 정도": roc_auc_score(g.wrong, g.adev), "AUC 많이 벗어난 것 안에서": roc_auc_score(*g[g.adev > g.adev.quantile(2 / 3)][["wrong", "phat"]].to_numpy().T), "순위 상관": g.groupby("i").apply(lambda q: q.rhat.corr(q.R, method="spearman")).mean(), "뺀 셋 가운데 실제 실패": g.sort_values("phat").groupby("i").tail(int(np.ceil(g.expert.nunique() * 0.3))).wrong.mean()}))
        print(name, tag, cmd, "\n", t.sort_values("12차 대비", ascending=False).round(2).to_string(), "\n", auc.round(3).to_string(), flush=True)
        if cmd == "dev":
            for k, z in t.iterrows():
                log("H2 실패 모델", f"{name}{tag} {k}", "A", "여섯 평균", z["평균"])
            t.to_csv(OUT / f"fail_dev_{name}{'_14' if p14 else ''}.csv")
        else:
            r.to_parquet(OUT / f"fail_{name}{'_14' if p14 else ''}.parquet")
            x.to_parquet(OUT / f"failx_{name}{'_14' if p14 else ''}.parquet")
            auc.to_csv(OUT / f"fail_auc_{name}{'_14' if p14 else ''}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dev", "head", "luck"))
    ap.add_argument("--name", default="NM")
    a = ap.parse_args()
    main(a.cmd, a.name)
