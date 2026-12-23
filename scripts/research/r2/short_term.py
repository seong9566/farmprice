"""묶음 A: 가격만 쓰는 단기 예측을 예측 대상마다 따로 배우고 2017~2026년의 예측을 만든다.

    python scripts/research/r2/short_term.py --data-dir data --out data/processed/research-r2

계획은 docs/research/round2/00_RESEARCH_PLAN.md에 있다. 해마다 1월 1일에 다시 배우고, 그날까지 정답이 모두 나온 것만 쓴다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import daily as D
import lightgbm as lgb
import numpy as np
import pandas as pd
from judge import judge

FIRST, LAST = 2017, 2026
LEARN_FROM = 2011  # 1년 전 가격이 필요한 특징이 있어 2011년부터 배운다
PENALTY = 0.1
TARGETS = [*(f"d{h}" for h in D.HORIZONS), "avg7", "avg30", "next_month"]
TREES = {"objective": "l1", "num_leaves": 15, "learning_rate": 0.03, "min_data_in_leaf": 100, "feature_fraction": 0.7,
         "bagging_fraction": 0.7, "bagging_freq": 1, "verbose": -1, "seed": 0, "num_threads": 1}  # 예측 대상마다 프로세스를 나눠 돌린다
ROUNDS = 200
CANDIDATES = ["season", "season_half", "ridge", "lgbm", "blend"]


def ridge_fit(x: np.ndarray, y: np.ndarray, penalty: float = PENALTY):
    """빈 값은 평균으로 채우고 표준화한 릿지. 표준화 값도 배우는 자료에서만 구한다."""
    mean, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    z = np.clip(np.nan_to_num((x - mean) / sd), -4, 4)
    base = y.mean()
    beta = np.linalg.solve(z.T @ z + penalty * len(y) * np.eye(z.shape[1]), z.T @ (y - base))
    return lambda new: base + np.clip(np.nan_to_num((new - mean) / sd), -4, 4) @ beta


def learnable(day: pd.DatetimeIndex, y: np.ndarray, target: str, when: pd.Timestamp) -> np.ndarray:
    """when에 이미 정답이 나온 예측."""
    return np.isfinite(y) & (D.target_end(day, target) < when) & (day.year >= LEARN_FROM)


def frame(d: pd.DataFrame, item: str, target: str) -> pd.DataFrame:
    """날짜마다 특징과 정답(현재 가격에서 움직인 정도)."""
    x = D.price_features(d)
    x["usual"] = D.usual_move(d.price, target)
    x["season_sin"], x["season_cos"] = (f(2 * np.pi * x.index.dayofyear / 365.25) for f in (np.sin, np.cos))
    return x.assign(item=item, now=d.price, y=D.targets(d.price)[target] - d.price)


FEATURES = ["chg1", "chg3", "chg7", "chg14", "chg30", "chg60", "chg90", "vs_ma7", "vs_ma30", "vs_normal", "grade_gap",
            "seoul_gap", "city_spread", "vol30", "usual"]


def run_target(frames: dict[str, pd.DataFrame], target: str, first: int = FIRST, last: int = LAST) -> pd.DataFrame:
    out = []
    items = list(frames)
    for year in range(first, last + 1):
        when = pd.Timestamp(year, 1, 1)
        train = {i: f[learnable(f.index, f.y.to_numpy(), target, when)] for i, f in frames.items()}
        cat = lambda f: f[[*FEATURES, "season_sin", "season_cos"]].assign(k=items.index(f["item"].iloc[0]))
        # 품목마다 움직임의 크기가 달라 표준편차로 나눠 함께 배운다
        size = {i: t.y.std() for i, t in train.items()}
        xs = pd.concat([cat(t) for t in train.values()])
        ys = np.concatenate([(t.y / size[i]).to_numpy() for i, t in train.items()])
        trees = lgb.train(TREES, lgb.Dataset(xs, ys, categorical_feature=["k"]), ROUNDS)
        for i, f in frames.items():
            test = f[f.index.year == year]
            if test.empty:
                continue
            move = ridge_fit(train[i][FEATURES].to_numpy(), train[i].y.to_numpy())(test[FEATURES].to_numpy())
            tree = trees.predict(cat(test)) * size[i]
            season = test.usual.fillna(0).to_numpy()
            out.append(pd.DataFrame({"item": i, "target": target, "date": test.index, "now": test.now.to_numpy(),
                                     "actual": (test.now + test.y).to_numpy(), "last": 0.0, "season": season,
                                     "season_half": season / 2, "ridge": move, "lgbm": tree, "blend": (move + tree) / 2}))
    d = pd.concat(out, ignore_index=True)
    for m in ("last", "season", "season_half", "ridge", "lgbm", "blend"):
        d[m] = d.now + d[m]
    return d


def one(job: tuple[dict, str], last: int = LAST) -> pd.DataFrame:
    days, target = job
    return run_target({i: frame(d, i, target) for i, d in days.items()}, target, last=last)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    days = {i: D.load(args.data_dir, i) for i in D.SERIES}
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(one, [(days, t) for t in TARGETS]))
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(args.out / "short_term.parquet", index=False)
    judged = [judge(g, t, CANDIDATES).assign(item=i) for (t, i), g in d.groupby(["target", "item"], sort=False)]
    pd.concat(judged).to_csv(args.out / "judge_A.csv", index=False)


if __name__ == "__main__":
    main()
