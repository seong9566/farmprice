"""급등락 경보를 사건 단위로 다시 짜기(H4). 1·3·7·14·30·60·90일, 문턱 3·5·10·15·20%와 품목별 문턱.

    python risk14.py fit --h 30     # r14/risk_30.parquet: 목표일(at), 기간 중(in), 새 사건(zz)의 확률
    python risk14.py score          # risk14_day.csv(날 단위), risk14_event.csv(사건 단위), risk14_item.csv

사건(zz)은 꼭지와 바닥을 번갈아 찾아 센다. 마지막 꼭지에서 문턱만큼 내려온 날이 급락의 날이고, 바닥에서 문턱의 절반 이상 되오른 뒤에야 다음 급락을 센다.
문턱은 한 모델의 특징으로 함께 넣고(문턱이 크면 확률이 커질 수 없게 묶음), 해마다 1월 1일에 다시 배운다. 확률은 앞 해들의 표본 밖 값으로 맞춘다.
"""

import argparse
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from common14 import C, OUT, SIX, boot
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
HS = (1, 3, 7, 14, 30, 60, 90)
PCT = (0.03, 0.05, 0.10, 0.15, 0.20)
D = pd.Timedelta(days=1)
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def zigzag(x: np.ndarray, day: np.ndarray, dn: float, up: float) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    """x: 로그 가격. 급락 날, 급등 날의 자리와, 날마다의 (다음 급락까지 남은 폭, 다음 급등까지 남은 폭). 장전이 안 됐으면 남은 폭은 비움."""
    n = len(x)
    drop, rise, gd, gu = [], [], np.full(n, np.nan), np.full(n, np.nan)
    hi = lo = x[0]                                                          # 급락용 꼭지, 급등용 바닥
    ad = au = True                                                          # 장전 여부
    td = tu = x[0]                                                          # 급락 뒤 바닥, 급등 뒤 꼭지
    for i in range(n):
        if i and day[i] - day[i - 1] > 30:                                  # 철이 바뀌어 끊긴 줄은 새로 시작
            hi = lo = td = tu = x[i]
            ad = au = True
        if ad:
            hi = max(hi, x[i])
            if x[i] <= hi - dn:
                drop.append(i)
                ad, td = False, x[i]
        else:
            td = min(td, x[i])
            if x[i] >= td + dn / 2:
                ad, hi = True, x[i]
        if au:
            lo = min(lo, x[i])
            if x[i] >= lo + up:
                rise.append(i)
                au, tu = False, x[i]
        else:
            tu = max(tu, x[i])
            if x[i] <= tu - up / 2:
                au, lo = True, x[i]
        gd[i] = x[i] - (hi - dn) if ad else np.nan
        gu[i] = (lo + up) - x[i] if au else np.nan
    return drop, rise, gd, gu


def table(h: int) -> pd.DataFrame:
    import spike13 as s
    f = s.table(h)
    own = f.cut
    keep = [c for c in s.FEATS if c not in ("cutz", "cut")]
    base = f[["key", "date", "goal", "now", "y", "hi", "lo", *keep]].copy()
    vol = f.vol30.clip(lower=0.003) * np.sqrt(h)
    out = []
    for name, dn, up in [("품목별", own, own), *((f"{int(p * 100)}%", pd.Series(-np.log(1 - p), f.index), pd.Series(np.log(1 + p), f.index)) for p in PCT)]:
        q = base.copy()
        q["thr"], q["tdn"], q["tup"] = name, dn, up
        for e, v, t in (("at_up", f.y, up), ("in_up", f.hi, up)):
            q[e] = (v > t).where(v.notna()).astype(float)
        for e, v, t in (("at_dn", f.y, dn), ("in_dn", f.lo, dn)):
            q[e] = (v < -t).where(v.notna()).astype(float)
        zz = np.full((len(q), 4), np.nan)
        for _, g in q.groupby("key", sort=False):
            g = g.sort_values("date")
            ok = g.now.notna()
            g = g[ok]
            if len(g) < 200:
                continue
            day = g.date.to_numpy().astype("datetime64[D]").astype(int)
            a, b, gd, gu = zigzag(g.now.to_numpy(), day, float(g.tdn.iloc[0]), float(g.tup.iloc[0]))
            i = g.index.to_numpy()
            for k, ev in enumerate((b, a)):
                e = day[ev]
                j = np.searchsorted(e, day, side="right")
                nxt = np.where(j < len(e), e[np.minimum(j, len(e) - 1)] if len(e) else 0, 10 ** 9)
                full = g.hi.notna().to_numpy() if h <= 30 else (day + h <= day[-1])
                zz[i, k] = np.where(full, (nxt - day <= h).astype(float), np.nan)
            zz[i, 2], zz[i, 3] = gu, gd
        q["zz_up"], q["zz_dn"], q["left_up"], q["left_dn"] = zz.T
        q["zup"], q["zdn"] = up / vol, dn / vol
        q["lz_up"], q["lz_dn"] = q.left_up / vol, q.left_dn / vol
        out.append(q)
    f = pd.concat(out, ignore_index=True)
    f["known"] = f.date + (h + 4) * D
    return f


def fit(h: int) -> None:
    import spike13 as s
    f = table(h)
    base = [c for c in s.FEATS if c not in ("cutz", "cut")]
    res = {}
    z0 = f.date >= "2016-01-01"
    keep = f.loc[z0, ["key", "date", "goal", "now", "thr", "tdn", "tup", "y", "hi", "lo", "left_up", "left_dn", "vol30", "at_up", "at_dn", "in_up", "in_dn", "zz_up", "zz_dn"]].copy()
    dow = f.date.dt.dayofyear % 4 == 0                                       # 이웃한 날은 거의 같아 나흘에 하루만 배움
    for e in ("at_up", "at_dn", "in_up", "in_dn", "zz_up", "zz_dn"):
        d = e[-2:]
        cols = [*base, f"t{d}", f"z{d}", *([f"left_{d}", f"lz_{d}"] if e[:2] == "zz" else [])]
        mono = [-1 if c in (f"t{d}", f"z{d}", f"left_{d}", f"lz_{d}") else 0 for c in cols]
        par = dict(objective="binary", n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=300, colsample_bytree=0.5, subsample=0.7, subsample_freq=1, reg_lambda=20.0, max_bin=63, verbose=-1, num_threads=1, random_state=14, monotone_constraints=mono)
        p, sea = pd.Series(np.nan, f.index), pd.Series(np.nan, f.index)
        for y in range(2016, 2027):
            st = pd.Timestamp(y, 1, 1)
            a, z = (f.known < st) & f[e].notna() & dow, f.date.dt.year == y
            if e[:2] == "zz":
                a &= f[f"left_{d}"].notna()
            m = lgb.LGBMClassifier(**par).fit(f.loc[a, cols], f.loc[a, e])
            p[z] = m.predict_proba(f.loc[z, cols])[:, 1]
            q = f[a].assign(mo=f.date.dt.month)
            g = q.groupby(["thr", "key", "mo"])[e].agg(["sum", "size"])
            k = q.groupby(["thr", "key"])[e].mean()
            r = ((g["sum"] + 15 * k.reindex(g.index.droplevel(2)).to_numpy()) / (g["size"] + 15)).rename("v").reset_index()
            w = f.loc[z, ["thr", "key", "date"]].assign(mo=f.date.dt.month)
            sea[z] = w.merge(r, on=["thr", "key", "mo"], how="left").v.to_numpy()
        cal = p.copy()
        for y in range(2018, 2027):
            st = pd.Timestamp(y, 1, 1)
            a, z = (f.known < st) & z0 & f[e].notna() & p.notna() & dow, f.date.dt.year == y
            c = LogisticRegression(C=1e4).fit(logit(p[a]).to_numpy()[:, None], f.loc[a, e])
            cal[z] = c.predict_proba(logit(p[z]).to_numpy()[:, None])[:, 1]
        res[f"p_{e}"], res[f"s_{e}"] = cal[z0], sea[z0]
    keep.assign(**res, h=h).to_parquet(OUT / f"risk_{h}.parquet")
    print(h, len(keep), flush=True)


# ---------------------------------------------------------------- 경보 규칙

@njit(cache=True)
def _walk(day, u, d, eu, ed, lu, ld, cu, cd, h, gap):
    o, until = [], -10 ** 9
    for i in range(len(day)):
        if day[i] <= until:
            continue
        a, b = u[i] >= cu and lu[i], d[i] >= cd and ld[i]
        if a and b:
            if abs(u[i] - d[i]) < gap:
                continue
            a, b = u[i] >= d[i], u[i] < d[i]
        if not (a or b):
            continue
        e = eu if a else ed
        j = np.searchsorted(e, day[i], side="right")
        hit = j < len(e) and e[j] - day[i] <= h
        until = e[j] if hit else day[i] + h
        o.append((float(day[i]), 1.0 if a else -1.0, 1.0 if hit else 0.0, float(e[j] - day[i]) if hit else np.nan))
    return o


def alarms(g: dict, su: str, sd: str, cu: float, cd: float, h: int, gap: float = 0.0) -> list[tuple]:
    """한 줄의 경보. 한 번 울리면 사건이 나거나 h일이 지날 때까지 어느 쪽도 다시 울리지 않는다. 둘 다 넘으면 더 크게 넘은 쪽, 차이가 gap보다 작으면 침묵."""
    return _walk(g["day"], g[su], g[sd], g["eu"], g["ed"], g["lu"], g["ld"], float(cu), float(cd), h, gap)


def pack(d: pd.DataFrame) -> dict:
    out = {}
    for k, g in d.groupby("key", sort=False):
        day = g.date.to_numpy().astype("datetime64[D]").astype(np.int64)
        out[k] = {"day": day, "eu": np.sort(day[g._eu.to_numpy()]), "ed": np.sort(day[g._ed.to_numpy()]), "lu": g.left_up.notna().to_numpy(), "ld": g.left_dn.notna().to_numpy(), **{c: g[c].fillna(-9e9).to_numpy(float) for c in g if c[:2] in ("p_", "s_", "v_", "l_", "r_") and c[-2:] in ("up", "dn")}}
    return out


def mark(d: pd.DataFrame) -> pd.DataFrame:
    """사건의 날 표시(문턱마다, 줄마다)."""
    d = d.sort_values(["key", "date"]).reset_index(drop=True)
    d["_eu"], d["_ed"] = False, False
    for _, g in d.groupby("key", sort=False):
        ok = g[g.now.notna()]
        if len(ok) < 100:
            continue
        a, b, _, _ = zigzag(ok.now.to_numpy(), ok.date.to_numpy().astype("datetime64[D]").astype(int), float(ok.tdn.iloc[0]), float(ok.tup.iloc[0]))
        d.loc[ok.index[a], "_ed"], d.loc[ok.index[b], "_eu"] = True, True
    return d


def collect(d: pd.DataFrame, su, sd, cu, cd, h, gap=0.0) -> pd.DataFrame:
    if "_pack" not in d.attrs or d.attrs["_n"] != len(d):
        d.attrs["_pack"], d.attrs["_n"] = pack(d), len(d)
    r = [(k, *x) for k, g in d.attrs["_pack"].items() for x in alarms(g, su, sd, cu, cd, h, gap)]
    return pd.DataFrame(r, columns=["key", "day", "dir", "hit", "lead"]).astype({"day": int, "dir": int, "hit": bool})


def evaluate(a: pd.DataFrame, d: pd.DataFrame, h: int, sign: int) -> dict:
    """첫 경보의 정밀도(결과가 아직 안 나온 경보는 뺌), 독립 사건 탐지율, 앞선 날수, 한 줄 한 해의 거짓 경보."""
    day = d.date.to_numpy().astype("datetime64[D]").astype(int)
    last = d.groupby("key").date.max().to_numpy().astype("datetime64[D]").astype(int)
    last = dict(zip(d.groupby("key").date.max().index, last))
    q = a[a.dir == sign]
    q = q[q.hit | (q.day + h <= np.array([last[k] for k in q.key], dtype=float))]
    col = "_eu" if sign > 0 else "_ed"
    ev = d.loc[d[col].to_numpy(), ["key"]].assign(day=day[d[col].to_numpy()])
    det = 0
    by = {k: np.sort(v.day.to_numpy()) for k, v in q.groupby("key")}
    got = []
    for k, t in zip(ev.key, ev.day):
        x = by.get(k, np.array([]))
        ok = ((x >= t - h) & (x < t)).any()
        det += ok
        got.append(ok)
    mv = q[["key", "day"]].merge(pd.DataFrame({"key": d.key.to_numpy(), "day": day, "m": (d.hi if sign > 0 else -d.lo).to_numpy() / (d.tup if sign > 0 else d.tdn).to_numpy()}), on=["key", "day"], how="left").m
    yrs = d.groupby("key").date.agg(lambda s: s.dt.to_period("M").nunique()).sum() / 12
    return {"경보": len(q), "정밀도": q.hit.mean() * 100 if len(q) else np.nan, "사건": len(ev), "탐지율": det / len(ev) * 100 if len(ev) else np.nan, "앞선 날(중앙)": q.lead.median(), "경보 뒤 더 움직인 폭(문턱=100)": mv.median() * 100, "경보 뒤 문턱 절반 넘게 더 움직임(%)": (mv >= 0.5).mean() * 100, "한 달 경보": len(q) / max(yrs, 1e-9) / 12, "한 달 거짓 경보": (~q.hit).sum() / yrs / 12, "줄당 한 해 거짓 경보": (~q.hit).sum() / yrs, "_q": q, "_ev": ev.assign(got=got)}


def cut_for(d: pd.DataFrame, su, sd, h: int, need: float, gap: float) -> tuple[float, float]:
    """앞 해들에서 첫 경보 정밀도가 need가 되는 가장 낮은 문턱(오름, 내림 따로)."""
    res = []
    for sign, s in ((1, su), (-1, sd)):
        best = 1.01
        for c in np.arange(0.9, 0.14, -0.05):
            a = collect(d, su, sd, c if sign > 0 else 9, c if sign < 0 else 9, h, gap)
            if len(a) < 30:
                continue
            if a.hit.mean() >= need:
                best = c
        res.append(best)
    return tuple(res)


def same_count(d, su, sd, h, n_up, n_dn) -> pd.DataFrame:
    """단순 규칙이 같은 수만큼 울리도록 문턱을 맞춘다(단순 규칙에 유리하게 채점 기간을 보고 맞춤)."""
    out = []
    for sign, s, n in ((1, su, n_up), (-1, sd, n_dn)):
        lo, hi = 0.0, 1.0
        v = np.sort(d[s].dropna().to_numpy())
        for _ in range(12):
            m = (lo + hi) / 2
            c = v[int(m * (len(v) - 1))]
            a = collect(d, su, sd, c if sign > 0 else 9e9, c if sign < 0 else 9e9, h)
            lo, hi = (m, hi) if len(a) > n else (lo, m)
        out.append(a)
    return pd.concat(out)


def score_one(h: int, thr: str, need: float) -> tuple[list, list, pd.DataFrame]:
    d = pd.read_parquet(OUT / f"risk_{h}.parquet")
    d = mark(d[d.thr == thr])
    rng = np.random.default_rng(14)
    for x in ("up", "dn"):
        d[f"v_{x}"] = d.vol30 / d[f"t{x}"]                                   # 변동성 규칙
        d[f"l_{x}"] = -d[f"left_{x}"] / (d.vol30.clip(lower=0.003))           # 문턱까지 남은 폭 규칙
        d[f"r_{x}"] = rng.random(len(d))
    dev = d[(d.date >= "2018-01-01") & (d.date < "2021-12-01")].copy()
    dev.attrs = {}
    cu, cd = cut_for(dev, "p_zz_up", "p_zz_dn", h, need, 0.1)
    v = d[(d.date >= "2021-12-31") & (d.date <= "2026-11-30")].reset_index(drop=True)
    v.attrs = {}
    a = collect(v, "p_zz_up", "p_zz_dn", cu, cd, h, 0.1)
    rows, items = [], []
    n_up, n_dn = (a.dir == 1).sum(), (a.dir == -1).sum()
    rules = {"14차": a}
    if len(a) >= 10:
        for nm, c in (("계절", "s_zz"), ("변동성", "v"), ("남은 폭", "l"), ("무작위", "r")):
            rules[nm] = same_count(v, f"{c}_up", f"{c}_dn", h, n_up, n_dn)
    keep = None
    for nm, q in rules.items():
        for sign, ko in ((1, "오름"), (-1, "내림")):
            e = evaluate(q, v, h, sign)
            r = {"h": h, "문턱": thr, "목표 정밀도": need, "규칙": nm, "방향": ko, "컷": cu if sign > 0 else cd, **{k: x for k, x in e.items() if k[0] != "_"}}
            if nm == "14차":
                keep = keep or {}
                keep[sign] = e
                for i in SIX:
                    qi = evaluate(q[q.key == i], v[v.key == i], h, sign)
                    items.append({"h": h, "문턱": thr, "목표 정밀도": need, "방향": ko, "item": i, **{k: x for k, x in qi.items() if k[0] != "_"}})
            elif len(e["_q"]) > 5 and len(keep[sign]["_q"]) > 5:              # 정밀도 차이의 달 덩어리 부트스트랩
                A_, B_ = keep[sign]["_q"], e["_q"]
                r |= dict(zip(("차이 낮음", "차이 높음", "p"), diff(A_, B_)))
            rows.append(r)
    return rows, items, a.assign(h=h, thr=thr, need=need)


def diff(a: pd.DataFrame, b: pd.DataFrame, n: int = 4000) -> tuple:
    m = lambda q: (pd.to_datetime(q.day, unit="D").dt.year * 12 + pd.to_datetime(q.day, unit="D").dt.month).to_numpy()
    ma, mb = m(a), m(b)
    k = np.unique(np.r_[ma, mb])
    f = lambda q, mm: np.array([[q.hit.to_numpy()[mm == i].sum(), (mm == i).sum()] for i in k], float)
    x, y = f(a, ma), f(b, mb)
    i = np.random.default_rng(14).integers(0, len(k), (n, len(k)))
    d = (x[i, 0].sum(1) / x[i, 1].sum(1).clip(1) - y[i, 0].sum(1) / y[i, 1].sum(1).clip(1)) * 100
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95)), float(min(max(p, 1 / n), 1))


def day_scores(h: int) -> list[dict]:
    d = pd.read_parquet(OUT / f"risk_{h}.parquet")
    d = d[d.goal.between(*C)]
    rows = []
    for thr, g in d.groupby("thr"):
        for e in ("at_up", "at_dn", "in_up", "in_dn", "zz_up", "zz_dn"):
            q = g[g[e].notna() & g[f"p_{e}"].notna()]
            if e[:2] == "zz":
                q = q[q[f"left_{e[-2:]}"].notna()]
            if q[e].nunique() < 2 or q[e].sum() < 30:
                continue
            y, p, s = q[e].to_numpy(), q[f"p_{e}"].to_numpy(), q[f"s_{e}"].fillna(q[e].mean()).to_numpy()
            v = (q.vol30 / q[f"t{e[-2:]}"]).fillna(0).to_numpy()
            a = p >= 0.5
            tp = (y[a] == 1).sum()
            b = np.clip((p * 10).astype(int), 0, 9)
            ece = sum((b == i).mean() * abs(p[b == i].mean() - y[b == i].mean()) for i in range(10) if (b == i).any())
            six = q[q.key.isin(SIX)]
            rows.append({"h": h, "문턱": thr, "사건": e, "n": len(q), "일어난 몫(%)": y.mean() * 100, "AUC": roc_auc_score(y, p), "AUC 계절": roc_auc_score(y, s), "AUC 변동성": roc_auc_score(y, v), "AUC 여섯": roc_auc_score(six[e], six[f"p_{e}"]) if six[e].nunique() == 2 else np.nan, "PR": average_precision_score(y, p), "PR 계절": average_precision_score(y, s), "Brier": brier_score_loss(y, p), "Brier 계절": brier_score_loss(y, s.clip(0, 1)), "ECE": ece, "정밀도(확률 50% 넘음)": tp / a.sum() * 100 if a.any() else np.nan, "재현율": tp / y.sum() * 100, "거짓 경보율": (y[a] == 0).sum() / (y == 0).sum() * 100})
    return rows


def stages(h: int, thr: str = "품목별") -> pd.DataFrame:
    """다섯 단계(정상, 관심, 주의, 경계, 심각)의 실제 발생률. 확률 10, 25, 45, 65%에서 나눈다."""
    d = pd.read_parquet(OUT / f"risk_{h}.parquet")
    d = d[(d.thr == thr) & d.goal.between(*C)]
    rows = []
    for x, ko in (("up", "오름"), ("dn", "내림")):
        q = d[d[f"left_{x}"].notna() & d[f"zz_{x}"].notna() & d[f"p_zz_{x}"].notna()]
        s = pd.cut(q[f"p_zz_{x}"], [-1, 0.1, 0.25, 0.45, 0.65, 2], labels=["정상", "관심", "주의", "경계", "심각"])
        g = q.groupby(s, observed=False).agg(날=(f"zz_{x}", "size"), 예상=(f"p_zz_{x}", "mean"), 실제=(f"zz_{x}", "mean"))
        rows.append(g.reset_index(names="단계").assign(h=h, 방향=ko))
    return pd.concat(rows)


def pork_check() -> pd.DataFrame:
    """R13 추가 검토 B: 돼지 30일 급락 경보를 옛 셈법과 새 사건 셈법으로 다시 셈."""
    import spike13 as s
    d = pd.read_parquet(OUT.parent / "r13/spike_30.parquet")
    rows = []
    r = mark(pd.read_parquet(OUT / "risk_30.parquet").query("thr == '품목별'"))
    for k in SIX:
        g = d[(d.key == k) & d.goal.between(*C)].sort_values("date").reset_index(drop=True)
        z = r[(r.key == k) & (r.date >= g.date.min()) & (r.date <= g.date.max())]
        ev = z.date[z._ed].sort_values().to_numpy()
        for a in ("a50_in_dn", "a70_in_dn"):
            v = g[g.in_dn.notna()]
            on = v[v[a] == 1]
            t = on.in_dn.astype(float)
            old = [x for x in s.onsets(d[d.key == k].sort_values("date"), -1, 30) if x >= pd.Timestamp("2022-01-01")]
            days = on.date.to_numpy()
            det = [((days >= e - np.timedelta64(30, "D")) & (days < e)).any() for e in ev]
            new = on[on.date.diff().dt.days.fillna(99) > 14]
            rows.append({"item": k, "설정": "기본(50% 목표)" if a[1] == "5" else "강화(70% 목표)", "평가 날": len(v), "경보 날": len(on), "맞은 날": int(t.sum()), "날 정밀도": t.mean() * 100, "날 탐지율": t.sum() / v.in_dn.astype(float).sum() * 100, "급락 조건 날": int(v.in_dn.astype(float).sum()), "옛 셈법 사건": len(old), "새 셈법 사건": len(ev), "새 사건 탐지율": np.mean(det) * 100 if len(det) else np.nan, "이어진 경보 묶음": len(new), "묶음 첫날 정밀도": new.in_dn.astype(float).mean() * 100, "문턱(%)": (1 - np.exp(-g.cut.iloc[0])) * 100})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "risk14_pork.csv", index=False)
    print(r.round(1).to_string())
    return r


def score() -> None:
    from joblib import Parallel, delayed
    pd.DataFrame(sum(Parallel(n_jobs=4)(delayed(day_scores)(h) for h in HS), [])).to_csv(OUT / "risk14_day.csv", index=False)
    jobs = [(h, t, n) for h in HS for t in ("품목별", "5%", "10%", "15%", "20%") for n in (0.5, 0.7)]
    r = Parallel(n_jobs=4)(delayed(score_one)(*j) for j in jobs)
    e = pd.DataFrame(sum((x[0] for x in r), []))
    e.to_csv(OUT / "risk14_event.csv", index=False)
    pd.DataFrame(sum((x[1] for x in r), [])).to_csv(OUT / "risk14_item.csv", index=False)
    st = pd.concat([stages(h) for h in HS])
    st.to_csv(OUT / "risk14_stage.csv", index=False)
    pork_check()
    pd.concat([x[2] for x in r]).to_parquet(OUT / "risk14_alarms.parquet")
    print(e[(e.문턱 == "품목별") & e.h.isin([7, 14, 30])].round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "score"))
    ap.add_argument("--h", type=int)
    a = ap.parse_args()
    fit(a.h) if a.cmd == "fit" else score()
