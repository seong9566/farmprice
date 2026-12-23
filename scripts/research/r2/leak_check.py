"""실제 자료에서 예측 시점 뒤의 가격을 엉뚱한 값으로 바꿔도 가격 예측, 확률, 급등락 위험이 그대로인지 본다.

    python scripts/research/r2/leak_check.py --data-dir data --out data/processed/research-r2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import daily as D
import direction as X
import numpy as np
import pandas as pd
import short_term as S

CUTS = ("2019-08-20", "2022-11-15", "2025-03-10")


def scramble(d: pd.DataFrame, cut: pd.Timestamp) -> pd.DataFrame:
    d = d.copy()
    after = d.index > cut
    d.loc[after] += np.random.default_rng(0).normal(1.5, 1, (after.sum(), d.shape[1]))
    return d


def check(job: tuple[dict, str, str]) -> dict:
    days, cut, what = job
    cut = pd.Timestamp(cut)
    both = []
    for x in (days, {i: scramble(d, cut) for i, d in days.items()}):
        if what.startswith("shock_"):
            p = X.run_shock((x, what[6:]), live=True, last=cut.year)
            cols = ["base", "momentum", "logit", "lgbm", "mean"]
        elif what.startswith("direction_"):
            p = X.run_direction((x, int(what[11:]), "3"), live=True, last=cut.year)
            cols = list(X.CLASSES)
        else:
            p = S.one((x, what), last=cut.year)
            cols = ["last", *S.CANDIDATES]
        both.append(p.loc[p.date <= cut, cols].to_numpy(float))
    return {"cut": str(cut.date()), "what": what, "predictions": len(both[0]), "worst_change": float(np.abs(both[0] - both[1]).max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    days = {i: D.load(args.data_dir, i) for i in D.SERIES}
    jobs = [(days, c, w) for c in CUTS for w in ("d7", "d30", "d90", "avg30", "next_month", "direction_d14", "shock_up30")]
    with ProcessPoolExecutor(4) as pool:
        r = pd.DataFrame(pool.map(check, jobs))
    r.to_csv(args.out / "leak_check.csv", index=False)
    print(r.to_string())
    if r.worst_change.max() > 1e-9:
        raise SystemExit("예측 시점 뒤의 자료가 예측을 바꿨습니다")


if __name__ == "__main__":
    main()
