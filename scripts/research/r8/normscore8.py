"""8차 덧붙임 1의 채점(탐색): 정규화 변형 g8n과 걷는 창 선택 g8w.

    python scripts/research/r8/normscore8.py --out out/r8      # norm_scores.csv, norm_old.csv

- norm_scores.csv: 줄 × 대상(대표 기간)에서 가장 나은 단순 기준, g8, g8n, g8w의 MAPE와 g8w의 판정(score8.verdict와 같은 규칙).
- norm_old.csv: 기존 여섯 품목의 7일·30일 뒤를 7차 최고(prior)와 같은 줄에서. g8wb = prior와 g8w의 평균.
계획서에 없던 후보를 대표 기간을 본 뒤에 만들었으므로 판정에 쓰지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import score8 as S
from score7 import block_ci


def run(out: Path) -> None:
    p = S.load(out).merge(pd.read_parquet(out / "pred8n.parquet"), on=["key", "date", "target"], how="left")
    rows = []
    for (key, t), g in p[p.target.isin(S.NEED)].groupby(["key", "target"]):
        r = S.verdict(g, "g8w", key, t, "all")
        if not r:
            continue
        h = g[g.period == "head"].dropna(subset=["g8", "g8n", "g8w"])
        rows.append({**{k: r[k] for k in ("key", "target", "n", "blocks", "best_simple", "simple_mape")}, "g8_mape": S.ape(h.g8, h.y).mean(), "g8n_mape": S.ape(h.g8n, h.y).mean(), "g8w_mape": r["cand_mape"],
                     "g8w_rel_gain_pct": r["rel_gain_pct"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "years_won": r["years_won"], "years": r["years"], "g8w_decision": r["decision"]})
    pd.DataFrame(rows).round(4).to_csv(out / "norm_scores.csv", index=False)

    d = pd.read_parquet(out / "old_day.parquet")
    n = pd.read_parquet(out / "pred8n.parquet").rename(columns={"key": "item"})
    d = d[d.target.isin(["d7", "d30"]) & (d.period == "head")].merge(n[["item", "date", "target", "g8n", "g8w"]], on=["item", "date", "target"], how="inner").dropna(subset=["g8w", "prior", "actual"])
    d = d.assign(g8w=d.now + d.g8w, g8n=d.now + d.g8n)
    d["g8wb"] = (d.g8w + d.prior) / 2
    rows = []
    for (item, t), g in d.groupby(["item", "target"]):
        e = {c: S.ape(g[c], g.actual) for c in ("now", "prior", "g8", "g8b", "g8n", "g8w", "g8wb")}
        lo, hi = block_ci(g.block.to_numpy(), e["g8wb"] - e["prior"])
        rows.append({"item": item, "target": t, "n": len(g), **{c: v.mean() for c, v in e.items()}, "g8wb_minus_prior_low": lo, "g8wb_minus_prior_high": hi})
    pd.DataFrame(rows).round(3).to_csv(out / "norm_old.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args().out)
