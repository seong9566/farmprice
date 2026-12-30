"""급등·급락 조기 경보(H9). 1·3·7·14·30일, 목표일 기준(at)과 기간 안 한 번이라도(in), 오름(up)과 내림(dn).

    python scripts/research/r13/spike13.py fit --h 7       # r13/spike_7.parquet (네 가지 사건의 확률, 해마다 다시 배움)
    python scripts/research/r13/spike13.py score           # spike13.csv, spike13_event.csv, spike13_items.csv, spike13_cal.csv

문턱: 7·14·30일은 12차와 같은 품목별 spike_cut(2021년까지의 자료로 정함), 1·3일은 그 절반.
확률 = LightGBM(63개 줄 함께)과 로지스틱의 평균을 앞 해들의 표본 밖 확률로 맞춘 값. 경보 문턱도 앞 해들에서만 정한다(정밀도 50%, 70%).
사건은 '앞 60일 동안 없다가 처음 문턱을 넘은 날'로 세어, 같은 급등이 이어진 날을 거듭 세지 않는다.
"""

from __future__ import annotations

import argparse
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from common13 import B, OUT, SIX, W
from learn13 import X
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

warnings.filterwarnings("ignore")
EV = ("at_up", "at_dn", "in_up", "in_dn")
D = pd.Timedelta(days=1)
PAR = dict(objective="binary", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=200, colsample_bytree=0.5, subsample=0.7, subsample_freq=1, reg_lambda=20.0, max_bin=63, verbose=-1, num_threads=1, random_state=13)


def table(h: int) -> pd.DataFrame:
    near = "d7" if h <= 7 else "d14" if h == 14 else "d30"
    f = pd.read_parquet(OUT / "frame13.parquet", columns=["key", "cat", "date", "now", *X, f"U_{near}", f"N_{near}", f"US_{near}", f"U1_{near}"])
    f = f[f.date >= "2011-01-01"].copy()
    cut = pd.read_csv(W / "r10start/baseline/spike_cut.csv").set_index("key").cut
    f["cut"] = f.key.map(cut) * (0.5 if h <= 3 else 1.0)
    f = f[f.cut.notna()].sort_values(["key", "date"]).reset_index(drop=True)
    parts = []
    for _, g in f.groupby("key", sort=False):
        x = g.set_index("date").now
        c = x.reindex(pd.date_range(x.index[0], x.index[-1])).ffill(limit=5)
        fw = pd.concat([c.shift(-j) for j in range(1, h + 1)], axis=1)
        full = fw.notna().sum(axis=1) >= max(1, 0.8 * h)
        q = pd.DataFrame({"y": c.shift(-h) - c, "hi": fw.max(axis=1).where(full) - c, "lo": fw.min(axis=1).where(full) - c}).reindex(x.index)
        parts.append(q.set_axis(g.index))
    f = f.join(pd.concat(parts))
    vol = f.vol30.clip(lower=0.003) * np.sqrt(h)
    f["cutz"], f["U"], f["ngap"], f["US"], f["U1"] = f.cut / vol, f[f"U_{near}"], f[f"N_{near}"] - f.now, f[f"US_{near}"], f[f"U1_{near}"]
    f["at_up"], f["at_dn"] = (f.y > f.cut).where(f.y.notna()), (f.y < -f.cut).where(f.y.notna())
    f["in_up"], f["in_dn"] = (f.hi > f.cut).where(f.hi.notna()), (f.lo < -f.cut).where(f.lo.notna())
    f["known"], f["goal"] = f.date + (h + 4) * D, (f.date + h * D).dt.strftime("%Y-%m")
    b = pd.read_parquet(W / "r12/behav_ship.parquet", columns=["key", "date", "h", "beh12", "r30"])
    b = b[b.h == (7 if h <= 7 else 30)]
    f = f.merge(b.assign(ship=b.beh12 - b.r30)[["key", "date", "ship"]], on=["key", "date"], how="left")
    v = pd.read_parquet(W / "r9/volume9.parquet", columns=["key", "date", "kg"]).pivot_table(index="date", columns="key", values="kg").sort_index()
    v = v.reindex(pd.date_range(v.index[0], v.index[-1])).fillna(0)
    m7, m30 = v.rolling(7).sum().shift(1), v.rolling(30).sum().shift(1)                      # 반입량은 하루 늦게 안다
    a = pd.concat({"a7": np.log(m7.clip(lower=1) * 30 / 7 / m30.clip(lower=1)), "ayoy": np.log(m30.clip(lower=1) / m30.shift(364).clip(lower=1))}, axis=1).stack(future_stack=True).reset_index()
    a.columns = ["date", "key", *a.columns[2:]]
    return f.merge(a, on=["key", "date"], how="left").sort_values(["date", "key"]).reset_index(drop=True)


FEATS = [*X, "cutz", "cut", "U", "ngap", "US", "U1", "ship", "a7", "ayoy"]
L = ["cutz", "chg7", "chg30", "vs_ma30", "yoy", "norm_dev", "vol30", "U", "US", "a7", "ayoy", "ship", "cat_chg7", "range90"]
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def cutoff(p: np.ndarray, y: np.ndarray, need: float) -> float:
    o = np.argsort(-p)
    prec = np.cumsum(y[o]) / np.arange(1, len(o) + 1)
    ok = np.flatnonzero((prec >= need) & (np.arange(1, len(o) + 1) >= 30))
    return float(p[o][ok[-1]]) if len(ok) else np.inf


def fit(h: int, first: int = 2016) -> None:
    f = table(h)
    out = []
    for y in range(first, f.date.max().year + 1):
        st = pd.Timestamp(y, 1, 1)
        z = f[f.date.dt.year == y]
        Z = z[["key", "cat", "date", "goal", "now", "cut", "y", "hi", "lo", *EV]].copy()
        for e in EV:
            a = f[(f.known < st) & f[e].notna()]
            t = a[e].astype(int)
            m = lgb.LGBMClassifier(**PAR).fit(a[FEATS], t)
            mu, sd = a[L].mean(), a[L].std().replace(0, 1)
            q = lambda d: ((d[L] - mu) / sd).clip(-4, 4).fillna(0).to_numpy()
            Q = lambda d: np.column_stack([q(d), q(d)[:, :1] ** 2, q(d)[:, 7] * q(d)[:, 0]])
            r = (m.predict_proba(z[FEATS])[:, 1] + LogisticRegression(C=0.05, max_iter=300).fit(Q(a), t).predict_proba(Q(z))[:, 1]) / 2
            Z[f"raw_{e}"] = r
            g = a.assign(mo=a.date.dt.month, t=t).groupby(["key", "mo"]).t.agg(["sum", "size"])
            k = a.assign(t=t).groupby("key").t.mean()
            sea = (g["sum"] + 60 * k.reindex(g.index.get_level_values(0)).to_numpy()) / (g["size"] + 60)
            Z[f"sea_{e}"] = [sea.get((i, d.month), k.get(i, t.mean())) for i, d in zip(z.key, z.date)]
            Z[f"p_{e}"], Z[f"a50_{e}"], Z[f"a70_{e}"] = r, 0, 0
            if len(out) >= 2:
                c = pd.concat(out)
                c = c[(c.date + (h + 5) * D < st) & c[e].notna()]
                if c[e].sum() >= 40:
                    cal = LogisticRegression(C=1e4).fit(logit(c[f"raw_{e}"]).to_numpy()[:, None], c[e].astype(int))
                    Z[f"p_{e}"] = cal.predict_proba(logit(r)[:, None])[:, 1]
                    for n in (50, 70):
                        Z[f"a{n}_{e}"] = (r >= cutoff(c[f"raw_{e}"].to_numpy(), c[e].astype(int).to_numpy(), n / 100)).astype(int)
        out.append(Z)
    pd.concat(out, ignore_index=True).assign(h=h).to_parquet(OUT / f"spike_{h}.parquet")
    print(h, "끝")


def onsets(g: pd.DataFrame, s: int, h: int) -> list[pd.Timestamp]:
    """h일 전 값 대비 문턱을 처음 넘은 날. 앞 60일 안에 넘은 적이 있으면 같은 사건으로 본다."""
    x = g.set_index("date").now
    c = x.reindex(pd.date_range(x.index[0], x.index[-1])).ffill(limit=5)
    back = c.rolling(h, min_periods=1).min().shift(1) if s > 0 else c.rolling(h, min_periods=1).max().shift(1)
    on = (s * (c - back) > g.cut.iloc[0]).reindex(x.index)
    out, last = [], pd.Timestamp("1900-01-01")
    for t in on[on].index:
        if (t - last).days > 60:
            out.append(t)
        last = t
    return out


def events(d: pd.DataFrame, e: str, al: str, h: int) -> dict:
    s, hit, lead, n, fa, clusters = (1 if e.endswith("up") else -1), 0, [], 0, 0, 0
    for _, g in d.groupby("key"):
        on = [t for t in onsets(g, s, h) if t >= pd.Timestamp("2022-01-31")]
        a = g[g[al] == 1].date.sort_values().tolist()
        n += len(on)
        for t in on:
            w = [i for i in a if t - h * D <= i < t]
            if w:
                hit += 1
                lead.append((t - w[0]).days)
        grp = []
        for i in a:                                                    # 14일 안에 이어진 경보는 한 번으로 센다
            if grp and (i - grp[-1][-1]).days <= 14:
                grp[-1].append(i)
            else:
                grp.append([i])
        clusters += len(grp)
        col = "hi" if s > 0 else "lo"
        ok = g.set_index("date")[col] * s > g.cut.iloc[0]
        fa += sum(1 for c in grp if not ok.reindex(c).fillna(False).any())
    return {"events": n, "detected": hit, "detect_pct": hit / n * 100 if n else np.nan, "alarm_groups": clusters, "false_groups": fa, "group_precision": (1 - fa / clusters) * 100 if clusters else np.nan, "lead_mean": np.mean(lead) if lead else np.nan, "lead_median": np.median(lead) if lead else np.nan}


def bench() -> None:
    """사건 단위 성적을 단순 경보와 같은 셈법으로 견준다(독립 감사 B1·B2 뒤에 더함). 묶음 정밀도는 묶음이 길수록 저절로 커지므로 날·첫날 정밀도를 함께 본다."""
    rows = []
    for h in (7, 14, 30):
        d = pd.read_parquet(OUT / f"spike_{h}.parquet")
        d = d[d.date >= "2021-11-01"].sort_values(["key", "date"]).reset_index(drop=True)
        for e in ("in_up", "in_dn"):
            for grp, g in {"63개 줄": d, "기존 6개": d[d.key.isin(SIX)]}.items():
                g = g.copy()
                for aim in (50, 70):
                    k = int((g[f"a{aim}_{e}"] == 1).sum())
                    if k < 20:
                        continue
                    g["always"], g["season"] = 1, (g[f"sea_{e}"] >= np.sort(g[f"sea_{e}"].to_numpy())[-k]).astype(int)
                    for nm, a in (("13차 모델", f"a{aim}_{e}"), ("계절 확률(같은 날수)", "season"), ("날마다 경보", "always")):
                        r = events(g, e, a, h)
                        first, fresh, lead, n = [], 0, [], 0
                        for _, q in g.groupby("key"):
                            on = q[q[a] == 1]
                            new = on[on.date.diff().dt.days.fillna(99) > 14]
                            first += new[e].dropna().astype(int).tolist()
                            for t in onsets(q, 1 if e.endswith("up") else -1, h):
                                if t < pd.Timestamp("2022-01-31"):
                                    continue
                                n += 1
                                w = new.date[(new.date >= t - h * D) & (new.date < t)]
                                fresh += len(w) > 0
                                lead += [(t - w.iloc[-1]).days] if len(w) else []
                        on = g[g[a] == 1][e].dropna().astype(int)
                        rows.append({"h": h, "event": e, "group": grp, "aim": aim, "rule": nm, "alarm_days": int((g[a] == 1).sum()), "group_precision": r["group_precision"], "day_precision": on.mean() * 100, "first_day_precision": np.mean(first) * 100, "detect_pct": r["detect_pct"], "lead_median": r["lead_median"], "fresh_detect_pct": fresh / n * 100, "fresh_lead_median": np.median(lead) if lead else np.nan})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "spike13_bench.csv", index=False)
    print(r[r.h == 30].round(1).to_string())


def score() -> None:
    from risk12 import auc_boot

    rows, ev, items, cal = [], [], [], []
    for h in (1, 3, 7, 14, 30):
        p = OUT / f"spike_{h}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        for grp, dd in {"63개 줄": d, "기존 6개": d[d.key.isin(SIX)]}.items():
            v = dd[dd.goal.between(*B)]
            for e in EV:
                q = v[v[e].notna()].copy()
                y = q[e].astype(int)
                if y.nunique() < 2:
                    continue
                r = {"h": h, "event": e, "group": grp, "n": len(q), "positives": int(y.sum()), "rate_pct": y.mean() * 100, "auc": roc_auc_score(y, q[f"p_{e}"]), "auc_season": roc_auc_score(y, q[f"sea_{e}"]), "pr_auc": average_precision_score(y, q[f"p_{e}"]), "pr_season": average_precision_score(y, q[f"sea_{e}"]), "brier": brier_score_loss(y, q[f"p_{e}"].clip(0, 1)), "brier_season": brier_score_loss(y, q[f"sea_{e}"].clip(0, 1))}
                b = pd.cut(q[f"p_{e}"], [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1], include_lowest=True)
                k = q.assign(t=y).groupby(b, observed=True).agg(p=(f"p_{e}", "mean"), hit=("t", "mean"), n=("t", "size"))
                r["ece"] = float((k.n * (k.p - k.hit).abs()).sum() / k.n.sum())
                if grp == "63개 줄":
                    cal.append(k.reset_index(names="bin").assign(h=h, event=e))
                for n in (50, 70):
                    a = q[f"a{n}_{e}"] == 1
                    r |= {f"prec{n}": y[a].mean() * 100 if a.any() else np.nan, f"rec{n}": (y & a).sum() / y.sum() * 100, f"f1_{n}": f1_score(y, a.astype(int)), f"alarms{n}": int(a.sum())}
                    if e.startswith("in"):
                        ev.append({"h": h, "event": e, "group": grp, "aim": n, **events(dd[dd.date >= "2021-11-01"], e, f"a{n}_{e}", h)})
                old = W / f"r12/risk_{h}_{e[-2:]}.parquet"
                if e.startswith("at") and old.exists():
                    o = q.merge(pd.read_parquet(old, columns=["key", "date", "p12", "alarm", "hit"]), on=["key", "date"], how="inner").dropna(subset=["p12", "hit"])
                    t = o[e].astype(int)
                    r |= {"auc_r12": roc_auc_score(t, o.p12), "auc_same": roc_auc_score(t, o[f"p_{e}"]), "pr_r12": average_precision_score(t, o.p12), "pr_same": average_precision_score(t, o[f"p_{e}"]), "prec_r12": t[o.alarm == 1].mean() * 100, "rec_r12": (t & (o.alarm == 1)).sum() / t.sum() * 100}
                    lo, hi, pv = auc_boot(o.assign(hit=t, pn=o[f"p_{e}"]), "pn", "p12")
                    r |= {"d_low": lo, "d_high": hi, "p": pv}
                rows.append(r)
        for (k, e) in ((k, e) for k in SIX for e in ("in_up", "in_dn")):
            q = d[(d.key == k) & d.goal.between(*B) & d[e].notna()]
            y = q[e].astype(int)
            if y.nunique() == 2:
                a = q[f"a50_{e}"] == 1
                items.append({"h": h, "event": e, "key": k, "n": len(q), "positives": int(y.sum()), "months": q[y == 1].goal.nunique(), "auc": roc_auc_score(y, q[f"p_{e}"]), "prec": y[a].mean() * 100 if a.any() else np.nan, "rec": (y & a).sum() / y.sum() * 100, **events(d[(d.key == k) & (d.date >= "2021-11-01")], e, f"a50_{e}", h)})
    r, v = pd.DataFrame(rows), pd.DataFrame(ev)
    r.to_csv(OUT / "spike13.csv", index=False)
    v.to_csv(OUT / "spike13_event.csv", index=False)
    pd.DataFrame(items).to_csv(OUT / "spike13_items.csv", index=False)
    pd.concat(cal).to_csv(OUT / "spike13_cal.csv", index=False)
    print(r[r.group == "63개 줄"].round(3).T.to_string())
    print(v.round(1).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "score", "bench"))
    ap.add_argument("--h", type=int)
    a = ap.parse_args()
    fit(a.h) if a.cmd == "fit" else {"score": score, "bench": bench}[a.cmd]()
