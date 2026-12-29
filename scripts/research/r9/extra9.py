"""9차 채점 뒤의 묶음 비교. 채점 결과와 개별 예측만 읽는다.

    python scripts/research/r9/extra9.py --work out/r9    --r8 out/r8    # cuts9_pooled.csv, fair9.csv, trend9.csv, auction_lag9.csv

cuts9_pooled  돼지 부분육 다섯 부위를 달마다 평균해 견준 것(말일·23일 기준)
fair9         [사후 분석] 정답을 본 뒤 고른 최고가 아니라, 개발 기간(2017~2021)에서 가장 나았던 1~8차 방법을 그대로 썼다면 얼마였나
trend9        해마다의 오차(8차 전역 모델, 9차, 현재 가격 그대로)
auction_lag9  [사후 분석] 가락 경매가가 조사가보다 벌어진 만큼(au_gap3)과 그 뒤 조사가 변화의 순위상관을 조사일 간격마다 잰 것
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
from score7 import block_ci, block_p
from score9 import NAME, SPAN, ape

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--r8", type=Path, required=True)
    a = ap.parse_args()
    w = a.work
    c = pd.read_csv(w / "cuts9_pred.csv")
    c = c[(c.stage == "도매(부분육)") & (c.target >= "2022-01")]
    rows = []
    for bd, g in c.groupby("base_day"):
        g = g.dropna(subset=["flat", "sflat", "ecm8", "ecm9", "avg9"])
        e = pd.DataFrame({m: ape(g[m], g.actual) for m in ("flat", "sflat", "ecm8", "ecm9", "avg9")}).assign(target=g.target.to_numpy()).groupby("target").mean()
        for m in e:
            d = (e.avg9 - e[m]).to_numpy()
            lo, hi = block_ci(np.arange(len(e)).astype(str), d) if m != "avg9" else (np.nan, np.nan)
            b3 = [np.quantile([d[i].mean() for i in ((np.random.default_rng(9).integers(0, len(d), (2000, len(d) // 3 + 1))[:, :, None] + np.arange(3)) % len(d)).reshape(2000, -1)[:, : len(d)]], q) for q in (0.05, 0.95)]
            rows.append({"base_day": bd, "method": m, "months": len(e), "mape": e[m].mean(), "avg9_minus": d.mean(), "ci_low": lo, "ci_high": hi, "ci3_low": b3[0], "ci3_high": b3[1], "p": np.nan if m == "avg9" else block_p(e.index.to_numpy(), d),
                         "years_won": int((pd.Series(d, e.index).groupby(e.index.str[:4]).mean() < 0).sum())})
    pd.DataFrame(rows).round(3).to_csv(w / "cuts9_pooled.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string())

    dev, head = pd.read_csv(w / "dev_pool.csv"), pd.read_csv(w / "head_pool.csv")
    m = pd.read_csv(w / "head_pool_methods.csv").set_index(["key", "target", "view", "method"]).mape
    k = ["key", "target", "view"]
    f = head.merge(dev[[*k, "best", "best_mape", "r9_mape"]], on=k, suffixes=("", "_dev"))
    f["picked_mape"] = [m.get((r.key, r.target, r.view, r.best_dev), np.nan) for r in f.itertuples()]
    f["gain_vs_picked_pct"] = (1 - f.r9_mape / f.picked_mape) * 100
    f["gain_vs_g8_pct"], f["gain_vs_simple_pct"], f["gain_vs_krid_pct"] = (1 - f.r9_mape / f.g8_mape) * 100, (1 - f.r9_mape / f.simple_mape) * 100, (1 - f.r9_mape / f.krid_mape) * 100
    f[[*k, "best", "best_mape", "best_dev", "picked_mape", "g8_mape", "simple_mape", "krid_mape", "r9_mape", "gain_pct", "gain_vs_picked_pct", "gain_vs_g8_pct", "gain_vs_simple_pct", "gain_vs_krid_pct"]].round(3).to_csv(w / "fair9.csv", index=False)
    g = f[f["view"].isin(["all", "d23"])]
    lg = lambda a_, b_: np.log(g[a_] / g[b_]) * 100
    s = pd.DataFrame({"최고(정답 본 뒤)": lg("r9_mape", "best_mape"), "미리 고른 최고": lg("r9_mape", "picked_mape"), "8차 전역": lg("r9_mape", "g8_mape"), "단순 최고": lg("r9_mape", "simple_mape"), "품목별 릿지": lg("r9_mape", "krid_mape")}).groupby([g.target, g["view"]]).mean()
    print(s.round(1).to_string())

    e = pd.read_parquet(w / "pred9.parquet", columns=["key", "date", "target", "y", "r9"])
    e = e[e.y.notna() & e.r9.notna() & e.target.isin(["d7", "d30", "m1"])]
    end = (e.date + pd.to_timedelta(e.target.map(SPAN).fillna(28), unit="D")).dt.year
    t = pd.DataFrame({"r9": ape(e.r9, e.y), "now": ape(0 * e.y, e.y)}).groupby([e.key.to_numpy(), e.target.map(NAME).to_numpy(), end.to_numpy()]).mean()
    t.index.names = ["key", "target", "year"]
    t.round(3).reset_index().to_csv(w / "trend9.csv", index=False)

    s, u, rows = pd.read_parquet(a.r8 / "series8.parquet", columns=["key", "date", "x"]), pd.read_parquet(w / "auction9.parquet"), []
    q = s.sort_values("date").merge(u[["key", "date", "au_gap3"]], on=["key", "date"])
    for key, g in q.groupby("key"):
        if g.au_gap3.notna().sum() >= 300:
            steps = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20)]
            rows.append({"key": key, "n": int(g.au_gap3.notna().sum()), **{f"d{i}_{j}": g.au_gap3.corr(g.x.shift(-j) - g.x.shift(-i), method="spearman") for i, j in steps}})
    pd.DataFrame(rows).round(3).to_csv(w / "auction_lag9.csv", index=False)
