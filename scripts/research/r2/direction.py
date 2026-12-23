"""묶음 D: 7·14·30일 뒤 상승·보합·하락 확률과 급등락 위험을 해마다 다시 배워 채점한다.

    python scripts/research/r2/direction.py --data-dir data --out data/processed/research-r2

확률 모델은 그해 1월 1일까지 정답이 나온 날로, 보정은 그보다 앞선 해의 '배우지 않은 예측'으로만 배운다.
"""

from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import daily as D
import lightgbm as lgb
import numpy as np
import pandas as pd
import short_term as S
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

FIRST = 2015  # 2015~2016년 예측은 보정을 배우는 데만 쓴다
HORIZON = (7, 14, 30)
CLASSES = ("down", "flat", "up")
FLATS = {"1": 0.01, "2": 0.02, "3": 0.03, "5": 0.05, "vol": None}  # vol: 최근 1년 같은 기간 움직임 표준편차의 0.5배
TREES = S.TREES | {"objective": "multiclass", "num_class": 3}
SHOCKS = {"up7": (7, 0.05, 1), "down7": (7, 0.05, -1), "up14": (14, 0.10, 1), "down14": (14, 0.10, -1),
          "up30": (30, 0.15, 1), "down30": (30, 0.15, -1)}
RELATIVE = {f"rel_{way}{h}": (h, None, sign) for h in HORIZON for way, sign in (("up", 1), ("down", -1))}
TIMES = 2  # 상대 사건: 그 품목의 최근 1년 h일 움직임 표준편차의 이만큼
X = [*S.FEATURES, "season_sin", "season_cos"]


def brier(p: np.ndarray, k: np.ndarray) -> np.ndarray:
    return ((p - np.eye(3)[k]) ** 2).sum(axis=1)


def month_rate(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """그때까지 같은 달의 비율. 다섯 번만큼 전체 비율을 섞는다."""
    every = np.bincount(train.k, minlength=3) / len(train)
    out = np.empty((len(test), 3))
    for m in range(1, 13):
        n = np.bincount(train.k[train.index.month == m], minlength=3)
        out[test.index.month == m] = (n + 5 * every) / (n.sum() + 5)
    return out


def scaled(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    a, b = train[X].to_numpy(float), test[X].to_numpy(float)
    mean, sd = np.nanmean(a, axis=0), np.nanstd(a, axis=0)
    f = lambda v: np.clip(np.nan_to_num((v - mean) / np.where(sd > 1e-9, sd, 1)), -4, 4)  # noqa: E731
    return f(a), f(b)


def full(p: np.ndarray, classes: np.ndarray) -> np.ndarray:
    out = np.zeros((len(p), 3))
    out[:, classes] = p
    return np.clip(out, 1e-3, 1) / np.clip(out, 1e-3, 1).sum(axis=1, keepdims=True)


def recent_errors(f: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, flat: np.ndarray) -> np.ndarray:
    """릿지 예측에 최근 3년의 (배우지 않은 해의) 오차를 더해 센 비율."""
    year = test.index[0].year
    miss = []
    for y in range(year - 3, year):
        old, new = train[D.target_end(train.index, f.attrs["target"]) < pd.Timestamp(y, 1, 1)], train[train.index.year == y]
        if len(old) > 300 and len(new):
            miss.append(new.y - S.ridge_fit(old[S.FEATURES].to_numpy(), old.y.to_numpy())(new[S.FEATURES].to_numpy()))
    miss = np.sort(np.concatenate(miss))
    move = S.ridge_fit(train[S.FEATURES].to_numpy(), train.y.to_numpy())(test[S.FEATURES].to_numpy())
    down = np.searchsorted(miss, -flat - move) / len(miss)
    up = 1 - np.searchsorted(miss, flat - move) / len(miss)
    return full(np.column_stack([down, 1 - down - up, up]), np.arange(3))


def temper(p: np.ndarray, t: float) -> np.ndarray:
    q = p ** (1 / t)
    return q / q.sum(axis=1, keepdims=True)


def calibrate(p: np.ndarray, base: np.ndarray, past: np.ndarray, past_base: np.ndarray, k: np.ndarray) -> dict[str, np.ndarray]:
    """앞선 해의 예측(past)과 정답(k)으로 배운 세 가지 보정."""
    t = minimize_scalar(lambda v: -np.log(temper(past, v)[np.arange(len(k)), k]).mean(), bounds=(0.5, 10), method="bounded").x
    iso = np.column_stack([IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(past[:, c], k == c).predict(p[:, c])
                           for c in range(3)])
    w = minimize_scalar(lambda v: brier(v * past + (1 - v) * past_base, k).mean(), bounds=(0, 1), method="bounded").x
    return {"temp": temper(p, t), "iso": iso / iso.sum(axis=1, keepdims=True), "shrink": w * p + (1 - w) * base}


def past_spread(f: pd.DataFrame, h: int) -> np.ndarray:
    """그날까지 결과가 나온 최근 1년 h일 움직임의 표준편차."""
    done = f.y.shift(freq=pd.Timedelta(days=h + D.MAX_WAIT)).rolling("365D", min_periods=100).std()
    return D.at_or_before(done.dropna(), f.index, 10)


def labelled(d: pd.DataFrame, item: str, h: int, flat: str, live: bool = False) -> pd.DataFrame:
    """날짜마다 특징과 정답 묶음. live면 아직 정답이 없는 날도 k=-1로 남긴다."""
    f = S.frame(d, item, f"d{h}")
    if FLATS[flat] is None:
        f["flat"] = 0.5 * past_spread(f, h)
    else:
        f["flat"] = np.log1p(FLATS[flat])
    f = f.dropna(subset=["flat"] if live else ["y", "flat"])
    f["k"] = np.where(f.y.isna(), -1, np.where(f.y > f.flat, 2, np.where(f.y < -f.flat, 0, 1)))
    f = f[f.index.year >= S.LEARN_FROM]
    f.attrs["target"] = f"d{h}"
    return f


def run_direction(job: tuple[dict, int, str], live: bool = False, last: int = S.LAST) -> pd.DataFrame:
    """예측 기간 하나, 보합 폭 하나의 모든 품목."""
    warnings.filterwarnings("ignore")
    days, h, band = job
    frames = {i: labelled(d, i, h, band, live) for i, d in days.items()}
    items, target, main = list(frames), f"d{h}", band == "3"
    out = []
    for year in range(FIRST, last + 1):
        when = pd.Timestamp(year, 1, 1)
        train = {i: f[(D.target_end(f.index, target) < when) & (f.k >= 0)] for i, f in frames.items()}
        if main:
            code = lambda f, i: f[X].assign(item=items.index(i))  # noqa: E731
            trees = lgb.train(TREES, lgb.Dataset(pd.concat([code(t, i) for i, t in train.items()]),
                                                 np.concatenate([t.k for t in train.values()]), categorical_feature=["item"]), 100)
        for i, f in frames.items():
            test = f[f.index.year == year]
            if test.empty:
                continue
            a, b = scaled(train[i], test)
            fit = LogisticRegression(C=0.02, max_iter=500).fit(a, train[i].k)
            p = {"base": month_rate(train[i], test), "logit": full(fit.predict_proba(b), fit.classes_)}
            if main:
                f.attrs["target"] = target
                p["errors"] = recent_errors(f, train[i], test, test.flat.to_numpy())
                p["lgbm"] = trees.predict(code(test, i))
                p["mean"] = (p["logit"] + p["lgbm"]) / 2
            out += [pd.DataFrame({"item": i, "h": h, "band": band, "date": test.index, "k": test.k.to_numpy(), "model": m,
                                  **{c: v[:, j] for j, c in enumerate(CLASSES)}}) for m, v in p.items()]
    d = pd.concat(out, ignore_index=True)
    more = []
    for (i, m), g in d[d.model != "base"].groupby(["item", "model"]):
        base = d[(d["item"] == i) & (d.model == "base")]
        for year in range(S.FIRST, last + 1):
            # 정답이 새해 전에 나온 예측만으로 보정을 배운다
            past = (D.target_end(pd.DatetimeIndex(g.date), target) < pd.Timestamp(year, 1, 1)) & (g.k.to_numpy() >= 0)
            now = (g.date.dt.year == year).to_numpy()
            if not now.any():
                continue
            v, u = g[list(CLASSES)].to_numpy(), base[list(CLASSES)].to_numpy()
            for name, q in calibrate(v[now], u[now], v[past], u[past], g.k.to_numpy()[past]).items():
                more.append(g[now].assign(model=f"{m}_{name}", **{c: q[:, j] for j, c in enumerate(CLASSES)}))
    d = pd.concat([d, *more], ignore_index=True)
    return d[d.date.dt.year >= S.FIRST]


def extreme(price: pd.Series, h: int, sign: int) -> np.ndarray:
    """앞으로 h일 안의 가장 큰 움직임(로그, 부호를 곱함). 기간이 끝나지 않았으면 빈 값."""
    v, day = price.to_numpy() * sign, price.index
    hi = day.searchsorted(day + pd.Timedelta(days=h), side="right")
    return np.array([v[i + 1:j].max() - v[i] if j > i + 1 and day[i] + pd.Timedelta(days=h) <= day[-1] else np.nan
                     for i, j in enumerate(hi)])


def run_shock(job: tuple[dict, str], live: bool = False, last: int = S.LAST) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    days, name = job
    h, size, sign = (SHOCKS | RELATIVE)[name]
    frames = {}
    for i, d in days.items():
        f = S.frame(d, i, f"d{h}")
        f["hit"] = extreme(d.price, h, sign)
        f["limit"] = TIMES * past_spread(f, h) if size is None else np.log1p(size) if sign > 0 else -np.log1p(-size)
        f = f[(live | np.isfinite(f.hit)) & np.isfinite(f.limit) & (f.index.year >= S.LEARN_FROM)]
        frames[i] = f.assign(k=np.where(f.hit.isna(), -1, f.hit >= f.limit).astype(int))
    items, out = list(frames), []
    code = lambda f, i: f[X].assign(item=items.index(i))  # noqa: E731
    for year in range(S.FIRST, last + 1):
        train = {i: f[(f.index + pd.Timedelta(days=h) < pd.Timestamp(year, 1, 1)) & (f.k >= 0)] for i, f in frames.items()}
        trees = lgb.train(S.TREES | {"objective": "binary"}, lgb.Dataset(pd.concat([code(t, i) for i, t in train.items()]),
                          np.concatenate([t.k for t in train.values()]), categorical_feature=["item"]), 100)
        for i, f in frames.items():
            test, t = f[f.index.year == year], train[i]
            if test.empty:
                continue
            rate = (t.k.groupby(t.index.month).sum() + 5 * t.k.mean()) / (t.groupby(t.index.month).size() + 5)
            row = {"item": i, "shock": name, "date": test.index, "k": test.k.to_numpy(), "limit": test.limit.to_numpy(),
                   "base": rate.reindex(test.index.month).fillna(t.k.mean()).to_numpy(), "momentum": sign * test.chg7.fillna(0).to_numpy()}
            a, b = scaled(t, test)
            row["logit"] = LogisticRegression(C=0.02, max_iter=500).fit(a, t.k).predict_proba(b)[:, 1] if t.k.sum() >= 10 else row["base"]
            row["lgbm"] = trees.predict(code(test, i))
            out.append(pd.DataFrame(row))
    d = pd.concat(out, ignore_index=True)
    d["mean"] = (d.logit + d.lgbm) / 2
    return d


def ece(p: np.ndarray, hit: np.ndarray, bins: int = 10) -> float:
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == j].mean() - hit[b == j].mean()) * (b == j).mean() for j in range(bins) if (b == j).any()))


def judge_direction(d: pd.DataFrame) -> pd.DataFrame:
    """고르는 기간 Brier 1등이 확인 기간에 과거 비율보다 5% 이상 낮고 5년 중 4년 나으면 통과."""
    rows = []
    d = d.assign(b=brier(d[list(CLASSES)].to_numpy(), d.k.to_numpy()), y=d.date.dt.year)
    for (i, h, band), g in d.groupby(["item", "h", "band"]):
        w = g.pivot(index="date", columns="model", values="b")
        year = w.index.year
        sel, con = w[year <= 2021].mean(), w[year >= 2022].mean()
        yearly = w.groupby(year).mean()
        best = sel.drop("base").idxmin()
        for m in w.columns.drop("base"):
            q = g[(g.model == m) & (g.y >= 2022)]
            p, k = q[list(CLASSES)].to_numpy(), q.k.to_numpy()
            top, right = p.max(axis=1), p.argmax(axis=1) == k
            gain, years = 1 - con[m] / con["base"], int((yearly[m] < yearly["base"]).loc[2022:].sum())
            recall = [right[k == c].mean() for c in range(3) if (k == c).any()]
            up, down = p.argmax(axis=1) == 2, p.argmax(axis=1) == 0
            rows.append({"item": i, "h": h, "band": band, "model": m, "select_base": sel["base"], "select": sel[m],
                         "brier_base": con["base"], "brier": con[m], "bss": gain, "better_years": years,
                         "logloss": -np.log(np.clip(p[np.arange(len(k)), k], 1e-6, 1)).mean(), "ece": ece(top, right),
                         "accuracy": right.mean(), "balanced": np.mean(recall),
                         "up_precision": (k[up] == 2).mean() if up.any() else np.nan, "up_recall": up[k == 2].mean(),
                         "down_precision": (k[down] == 0).mean() if down.any() else np.nan, "down_recall": down[k == 0].mean(),
                         "n": len(k), "challenger": m == best,
                         "decision": "PASS" if m == best and sel[m] < sel["base"] and gain >= 0.05 and years >= 4 else "REJECT"})
    return pd.DataFrame(rows)


def spells(dates: pd.Series, h: int) -> int:
    """겹치지 않는 예측 기간으로 센 횟수. 날마다 겹친 예측을 따로 세지 않기 위해서다."""
    n, last = 0, pd.Timestamp.min
    for day in sorted(dates):
        if day >= last:
            n, last = n + 1, day + pd.Timedelta(days=h)
    return n


def confidence(d: pd.DataFrame, best: pd.DataFrame) -> pd.DataFrame:
    """고른 모델이 '확실하다'고 말한 정도별 실제 적중률(2022~2026년)."""
    rows = []
    for r in best.itertuples():
        g = d[(d["item"] == r.item) & (d.h == r.h) & (d.band == r.band) & (d.model == r.model) & (d.date.dt.year >= 2022)]
        p = g[list(CLASSES)].to_numpy()
        top, right = p.max(axis=1), p.argmax(axis=1) == g.k.to_numpy()
        for least in (0, 0.5, 0.6, 0.7, 0.8, 0.9):
            for way in ("all", "move"):  # move: 보합이 아닌 방향을 말한 날만
                on = (top >= least) & ((p.argmax(axis=1) != 1) | (way == "all"))
                rows.append({"item": r.item, "h": r.h, "model": r.model, "way": way, "least": least, "days": int(on.sum()),
                             "coverage": on.mean(), "stated": top[on].mean() if on.any() else np.nan,
                             "right": right[on].mean() if on.any() else np.nan, "windows": spells(g.date[on], r.h)})
    return pd.DataFrame(rows)


def wilson(hits: float, n: int) -> tuple[float, float]:
    """적중률의 95% 구간. n에는 겹치지 않는 기간 수를 넣는다."""
    if not n:
        return np.nan, np.nan
    q, z = hits, 1.96
    mid, half = (q + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(q * (1 - q) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return mid - half, mid + half


def confidence_bins(d: pd.DataFrame, best: pd.DataFrame) -> pd.DataFrame:
    """지침 13.4의 신뢰도 구간별 적중률(2022~2026년). 구간은 겹치지 않는 기간 수로 센다."""
    rows, edges = [], (0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)
    for r in best.itertuples():
        g = d[(d["item"] == r.item) & (d.h == r.h) & (d.band == r.band) & (d.model == r.model) & (d.date.dt.year >= 2022)]
        p, k = g[list(CLASSES)].to_numpy(), g.k.to_numpy()
        top, said = p.max(axis=1), p.argmax(axis=1)
        for low, high in zip(edges, edges[1:]):
            on = (top >= low) & (top < high)
            n = spells(g.date[on], r.h)
            row = {"item": r.item, "h": r.h, "model": r.model, "from": low, "to": min(high, 1), "days": int(on.sum()), "share": on.mean(),
                   "windows": n, "stated": top[on].mean() if on.any() else np.nan, "right": (said == k)[on].mean() if on.any() else np.nan}
            row |= {f"{c}_right": (k[on & (said == j)] == j).mean() if (on & (said == j)).any() else np.nan for j, c in enumerate(CLASSES)}
            row["low95"], row["high95"] = wilson(row["right"], n)
            rows.append(row)
    return pd.DataFrame(rows)


def judge_shock(d: pd.DataFrame) -> pd.DataFrame:
    """PR-AUC가 같은 달 빈도와 최근 7일 움직임 둘 다보다 높고 5년 중 4년 나으면 통과."""
    models, rows = ("base", "momentum", "logit", "lgbm", "mean"), []
    pr = lambda g, m: average_precision_score(g.k, g[m]) if 0 < g.k.sum() < len(g) else np.nan  # noqa: E731
    for (i, s), g in d.groupby(["item", "shock"]):
        y = g.date.dt.year
        sel, con = ({m: pr(g[q], m) for m in models} for q in (y <= 2021, y >= 2022))
        yearly = pd.DataFrame({yy: {m: pr(g[y == yy], m) for m in models} for yy in range(2022, 2027)}).T
        cand = [m for m in models[2:] if np.isfinite(sel[m])]
        best = max(cand, key=sel.get) if cand else None
        c = g[y >= 2022]
        for m in models[2:]:
            rival = yearly[["base", "momentum"]].max(axis=1)
            wins = int((yearly[m] > rival).sum())
            bar = c[m].quantile(0.9)
            top = c[c[m] >= bar]
            ok = m == best and con[m] > max(con["base"], con["momentum"]) and sel[m] > max(sel["base"], sel["momentum"]) and wins >= 4
            rows.append({"item": i, "shock": s, "model": m, "rate": c.k.mean(), "events_spells": spells(c.date[c.k == 1], (SHOCKS | RELATIVE)[s][0]),
                         "pr_base": con["base"], "pr_momentum": con["momentum"], "pr": con[m], "better_years": wins,
                         "years_with_events": int(yearly[m].notna().sum()), "top10_hit": top.k.mean(), "top10_caught": top.k.sum() / max(c.k.sum(), 1),
                         "brier": ((c[m] - c.k) ** 2).mean(), "brier_base": ((c.base - c.k) ** 2).mean(), "challenger": m == best,
                         "decision": "PASS" if ok else "REJECT"})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    days = {i: D.load(args.data_dir, i) for i in D.SERIES}
    with ProcessPoolExecutor(4) as pool:
        ways = pool.map(run_direction, [(days, h, f) for f in ("3", "1", "2", "5", "vol") for h in HORIZON])
        shocks = pool.map(run_shock, [(days, s) for s in SHOCKS])
        d, s = pd.concat(ways, ignore_index=True), pd.concat(shocks, ignore_index=True)
    d.to_parquet(args.out / "direction.parquet", index=False)
    s.to_parquet(args.out / "shock.parquet", index=False)
    j = judge_direction(d)
    j.to_csv(args.out / "judge_D_direction.csv", index=False)
    confidence_bins(d, j[j.challenger & (j.band == "3")]).to_csv(args.out / "direction_bins.csv", index=False)
    confidence(d, j[j.challenger & (j.band == "3")]).to_csv(args.out / "direction_confidence.csv", index=False)
    judge_shock(s).to_csv(args.out / "judge_D_shock.csv", index=False)


if __name__ == "__main__":
    main()
