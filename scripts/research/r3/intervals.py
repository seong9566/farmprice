"""R3-PI: 단기 예측의 범위(P05~P95)를 여러 방법으로 만들어 포함률과 폭을 견준다. 계획은 RESEARCH_PLAN_R3.md.

    python scripts/research/r3/intervals.py --data-dir data --r2 data/processed/research-r2 --out data/processed/research-r3

점 예측은 계획대로 현재 가격이다(--center blend는 2차 묶음 A의 blend를 가운데로 둔 보조 계산).
범위는 그날까지 정답이 나온 예측의 오차만으로 만든다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r2"))
sys.path.insert(0, str(Path(__file__).parent))
import daily as D  # noqa: E402
import short_term as S  # noqa: E402

TARGETS = ("d1", "d3", "d7", "d14", "d30", "avg7", "avg30", "next_month")
LEVELS = (0.05, 0.10, 0.25, 0.75, 0.90, 0.95)
PAIRS = ((0.05, 0.95), (0.10, 0.90), (0.25, 0.75))
METHODS = ("resid_all", "resid_roll", "conformal", "aci", "conformal_vol", "qr", "state")
PRIMARY, REFERENCE = "conformal_vol", "resid_all"
MIN_PAST, ROLL, GAMMA = 100, pd.Timedelta(days=365), 0.01
SELECT, CONFIRM = (2018, 2021), (2022, 2026)


def horizon(target: str) -> int:
    return {"avg7": 7, "avg30": 30, "next_month": 30}.get(target) or int(target[1:])


def bands(g: pd.DataFrame, target: str, center_name: str = "last") -> dict[str, np.ndarray]:
    """방법마다 (예측 수, 분위 수) 크기의 로그 가격 분위. 정답이 덜 쌓인 날은 빈 값."""
    day = pd.DatetimeIndex(g.date)
    mid = g[center_name].to_numpy()
    err = g.actual.to_numpy() - mid  # 로그 오차
    scale = np.where(np.isfinite(g.vol30) & (g.vol30 > 0), g.vol30, np.nan) * np.sqrt(horizon(target))
    known = np.searchsorted(D.target_end(day, target).to_numpy(), day.to_numpy(), side="left")  # 그날 전에 정답이 나온 예측의 수
    n, q = len(g), np.array(LEVELS)
    out = {m: np.full((n, len(q)), np.nan) for m in METHODS}
    alpha = {pair: 1 - (pair[1] - pair[0]) for pair in PAIRS}  # aci가 고쳐 가는 값
    done, recent = 0, np.searchsorted(day.to_numpy(), (day - ROLL).to_numpy())
    low, high = (g.vs_normal.expanding(60).quantile(q).shift(1).to_numpy() for q in (1 / 3, 2 / 3))
    state = np.where(g.vs_normal.to_numpy() > high, 2, np.where(g.vs_normal.to_numpy() < low, 0, 1))  # 평년 대비 높음·보통·낮음
    trees: dict[float, lgb.Booster] = {}
    x = np.column_stack([g.vol30, g.vs_normal, np.sin(2 * np.pi * day.dayofyear / 365.25), np.cos(2 * np.pi * day.dayofyear / 365.25)])
    for i in range(n):
        k = known[i]
        if i and day[i].year != day[i - 1].year and k >= MIN_PAST * 3:  # 분위 회귀는 해마다 1월 첫 조사일에 다시 배운다
            ok = np.isfinite(err[:k])
            for level in LEVELS:
                params = {"objective": "quantile", "alpha": level, "num_leaves": 15, "learning_rate": 0.03, "min_data_in_leaf": 50,
                          "verbose": -1, "seed": 0, "num_threads": 1}
                trees[level] = lgb.train(params, lgb.Dataset(x[:k][ok], err[:k][ok]), 200)
        while done < k:  # 새로 정답이 나온 예측으로 aci의 α를 고친다
            for j, pair in enumerate(PAIRS):
                lo, hi = out["aci"][done, LEVELS.index(pair[0])], out["aci"][done, LEVELS.index(pair[1])]
                if np.isfinite(lo) and np.isfinite(err[done]):
                    miss = not (lo <= mid[done] + err[done] <= hi)
                    alpha[pair] = float(np.clip(alpha[pair] + GAMMA * ((1 - (pair[1] - pair[0])) - miss), 0.01, 0.99))
            done += 1
        past = err[:k][np.isfinite(err[:k])]
        if len(past) < MIN_PAST:
            continue
        center = mid[i]
        last_year = err[recent[i]:k]
        last_year = last_year[np.isfinite(last_year)]
        if len(last_year) < MIN_PAST:
            last_year = past[-MIN_PAST:]
        out["resid_all"][i] = center + np.quantile(past, q)
        out["resid_roll"][i] = center + np.quantile(last_year, q)
        size = np.abs(last_year)
        for pair in PAIRS:
            a, b = LEVELS.index(pair[0]), LEVELS.index(pair[1])
            cover = pair[1] - pair[0]
            w = np.quantile(size, min(1.0, cover * (1 + 1 / len(size))))
            out["conformal"][i, [a, b]] = center - w, center + w
            w = np.quantile(np.abs(past), min(1.0, 1 - alpha[pair]))
            out["aci"][i, [a, b]] = center - w, center + w
        s_past = scale[:k][np.isfinite(err[:k])]
        ok = np.isfinite(s_past)
        if np.isfinite(scale[i]) and ok.sum() >= MIN_PAST:
            ratio = np.abs(past[ok]) / s_past[ok]
            for pair in PAIRS:
                a, b = LEVELS.index(pair[0]), LEVELS.index(pair[1])
                w = np.quantile(ratio, min(1.0, (pair[1] - pair[0]) * (1 + 1 / len(ratio)))) * scale[i]
                out["conformal_vol"][i, [a, b]] = center - w, center + w
        same = state[:k][np.isfinite(err[:k])] == state[i]
        out["state"][i] = center + np.quantile(past[same] if same.sum() >= MIN_PAST else past, q)
        if trees:
            out["qr"][i] = center + np.sort([trees[level].predict(x[i:i + 1])[0] for level in LEVELS])
    return out


def score(g: pd.DataFrame, band: np.ndarray, center_name: str = "last") -> pd.DataFrame:
    """예측마다 범위 안에 들었는지, 폭, 구간 점수, 분위 손실, WIS."""
    y, ok = g.actual.to_numpy(), np.isfinite(band).all(axis=1) & np.isfinite(g.actual.to_numpy())
    r = pd.DataFrame({"date": g.date.to_numpy(), "year": g.date.dt.year.to_numpy(), "ok": ok})
    wis = 0.5 * np.abs(y - g[center_name].to_numpy())
    for lo, hi in PAIRS:
        a, b, alpha = band[:, LEVELS.index(lo)], band[:, LEVELS.index(hi)], 1 - (hi - lo)
        name = f"{round((hi - lo) * 100)}"
        r[f"in{name}"] = (y >= a) & (y <= b)
        r[f"width{name}"] = (np.exp(b) / np.exp(a) - 1) * 100
        interval = (b - a) + 2 / alpha * (np.maximum(a - y, 0) + np.maximum(y - b, 0))
        r[f"is{name}"] = interval
        wis = wis + alpha / 2 * interval
    r["wis"] = wis / (len(PAIRS) + 0.5)
    r["pinball"] = np.mean([np.maximum(q * (y - band[:, j]), (q - 1) * (y - band[:, j])) for j, q in enumerate(LEVELS)], axis=0)
    r["below10"], r["above90"] = y < band[:, LEVELS.index(0.10)], y > band[:, LEVELS.index(0.90)]
    r["big_move"] = np.abs(y - g.now.to_numpy()) > np.log(1.10)
    return r[r.ok]


def summarize(r: pd.DataFrame, period: tuple[int, int]) -> dict:
    r = r[r.year.between(*period)]
    if r.empty:
        return {}
    yearly = r.groupby("year").in80.mean() * 100
    return {"n": len(r), "cover50": r.in50.mean() * 100, "cover80": r.in80.mean() * 100, "cover90": r.in90.mean() * 100,
            "cover80_min_year": yearly.min(), "cover80_max_year": yearly.max(), "width80": r.width80.mean(), "width90": r.width90.mean(),
            "wis": r.wis.mean(), "pinball": r.pinball.mean(), "is80": r.is80.mean(), "below10": r.below10.mean() * 100,
            "above90": r.above90.mean() * 100, "cover80_calm": r.in80[~r.big_move].mean() * 100,
            "cover80_big_move": r.in80[r.big_move].mean() * 100 if r.big_move.any() else np.nan, "big_move_share": r.big_move.mean() * 100,
            "calibration_error": float(np.mean([abs(r[f"in{c}"].mean() - c / 100) for c in (50, 80, 90)]) * 100)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--r2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--center", default="last", choices=("last", "blend"))
    args = parser.parse_args()
    tag = "" if args.center == "last" else "_blend"
    p = pd.read_parquet(args.r2 / "short_term.parquet")
    feats = {i: D.price_features(D.load(args.data_dir, i))[["vol30", "vs_normal"]] for i in D.SERIES}
    rows, yearly, keep = [], [], []
    for (item, target), g in p[p.target.isin(TARGETS)].groupby(["item", "target"], sort=False):
        g = g.sort_values("date").join(feats[item], on="date").reset_index(drop=True)
        for method, band in bands(g, target, args.center).items():
            r = score(g, band, args.center)
            sel, con = summarize(r, SELECT), summarize(r, CONFIRM)
            rows.append({"item": item, "target": target, "method": method, **con, "select_wis": sel.get("wis"), "select_cover80": sel.get("cover80")})
            yearly.append(r.groupby("year").agg(cover80=("in80", "mean"), width80=("width80", "mean"), wis=("wis", "mean"), n=("in80", "size"))
                          .reset_index().assign(item=item, target=target, method=method))
            if method in (PRIMARY, REFERENCE):
                keep.append(pd.DataFrame({"item": item, "target": target, "method": method, "date": g.date, "predicted": np.exp(g[args.center]),
                                          "actual": np.exp(g.actual), **{f"p{round(q * 100):02d}": np.exp(band[:, j]) for j, q in enumerate(LEVELS)}})
                            [np.isfinite(band).all(axis=1)])
    t = pd.DataFrame(rows)
    ref = t[t.method == REFERENCE].set_index(["item", "target"])
    key = pd.MultiIndex.from_frame(t[["item", "target"]])
    t["wis_vs_ref"] = 1 - t.wis / ref.wis.reindex(key).to_numpy()
    t["select_better"] = t.select_wis < ref.select_wis.reindex(key).to_numpy()
    t["meets"] = (t.cover80.between(77, 83) & (t.cover80_min_year >= 70) & (t.cover80_max_year <= 90) & (t.wis_vs_ref >= 0.02) & t.select_better)
    t["decision"] = np.where(t.method == REFERENCE, "BASELINE", np.where(t.meets, np.where(t.method == PRIMARY, "BACKTEST_PASSED", "EXPERIMENTAL"), "REJECTED"))
    t.round(4).to_csv(args.out / f"intervals{tag}.csv", index=False)
    pd.concat(yearly).round(4).to_csv(args.out / f"intervals_yearly{tag}.csv", index=False)
    pd.concat(keep).round(2).to_parquet(args.out / f"intervals_predictions{tag}.parquet", index=False)
    pd.set_option("display.width", 250)
    print(t.groupby("method")[["cover50", "cover80", "cover90", "width80", "wis", "wis_vs_ref", "cover80_min_year", "cover80_max_year"]].mean().round(3))
    print(t.pivot_table(index=["item", "target"], columns="method", values="cover80").round(1))
    print(t[t.method == PRIMARY][["item", "target", "n", "cover80", "cover80_min_year", "cover80_max_year", "width80", "wis_vs_ref", "select_better", "decision"]].round(3).to_string())
    print(t.decision.value_counts())


if __name__ == "__main__":
    main()
