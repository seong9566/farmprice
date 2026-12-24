"""R3-NEW: 문헌에서 고른 새 가설 두 개(계획 덧붙임 1). 둘 다 앞 결과를 본 뒤 세워 최고 SHADOW다.

    python scripts/research/r3/new_r3.py --data-dir data --out data/processed/research-r3

1. tri_mix: 운영 값, 2차 blend, 일별 가격에 바로 쓴 Chronos-2의 평균(양파·깐마늘·사과·배의 다음 달 평균).
2. oper_ridge: 돼지 운영 월 예측과 일별 릿지의 평균(30일 뒤, 앞 30일 평균, 다음 달 평균).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r2"))
sys.path.insert(0, str(Path(__file__).parent))
import daily as D  # noqa: E402
import judge3 as J3  # noqa: E402

from farmprice.model import livestock as ls  # noqa: E402

STEPS, CONTEXT = 46, 512


def next_month_from_path(path: np.ndarray, origin: pd.Timestamp) -> float:
    """앞으로의 조사일 경로에서 다음 달에 해당하는 날의 평균(로그). 조사일은 평일로 센다."""
    month = origin.to_period("M")
    first = np.busday_count((origin + pd.Timedelta(days=1)).date(), (month + 1).to_timestamp().date())
    last = first + np.busday_count((month + 1).to_timestamp().date(), (month + 2).to_timestamp().date())
    return float(np.log(path[first:min(last, len(path))].mean()))


def crops(data_dir: Path, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_parquet(out / "monthly_mix.parquet")
    p = p[(p.target == "next_calendar_month") & p.refresh & p.shown & p.oper.notna()].copy()
    ai = ls.load_ai()
    parts, judged = [], []
    for item, g in p.groupby("item", sort=False):
        level = np.exp(D.load(data_dir, item).price)
        paths = ai([level[:t].to_numpy()[-CONTEXT:] for t in g.date], STEPS)
        g = g.assign(ai_daily=[next_month_from_path(path, t) for path, t in zip(paths, g.date)])
        g["tri_mix"], g["oper_ai"] = (g.oper + g.blend + g.ai_daily) / 3, (g.oper + g.ai_daily) / 2
        parts.append(g)
        e = J3.evaluate(g, 30, ["tri_mix", "ai_daily", "oper_ai", "mix50", "last"], "oper", "tri_mix")
        mix = e.loc[e.method == "mix50", "confirm"].iloc[0]
        e["beats_mix50"] = e.confirm < mix
        e.loc[e.primary & ~e.beats_mix50 & (e.decision != "REJECTED"), ["decision", "why"]] = ["REJECTED", "mix50보다 낫지 않음"]
        e.loc[e.decision == "BACKTEST_PASSED", "decision"] = "SHADOW"  # 결과를 본 뒤 세운 가설
        judged.append(e.assign(item=item, target="next_calendar_month", **{"unseen_2013_2016": str(J3.confirmed_elsewhere(g, "tri_mix", "oper", (2013, 2016)))}))
    return pd.concat(parts, ignore_index=True), pd.concat(judged, ignore_index=True)


def pork(out: Path) -> pd.DataFrame:
    p = pd.read_parquet(out / "livestock_daily_r3.parquet")
    p = p[(p["item"] == "pork") & p.target.isin(["d30", "avg30", "next_month"])].copy()
    p["oper_ridge"] = (p.B5_oper + p.ridge_heads) / 2
    rows = []
    for target, g in p.groupby("target", sort=False):
        for base in ("B0_last", "B5_oper"):
            e = J3.evaluate(g, 30, ["oper_ridge", "ridge_heads"], base, "oper_ridge", select=None, confirm=(2025, 2026))
            rows.append(e.assign(item="pork", target=target))
    j = pd.concat(rows, ignore_index=True)
    j.loc[j.decision == "BACKTEST_PASSED", "decision"] = "INCONCLUSIVE"
    return j


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    preds, judged = crops(args.data_dir, args.out)
    preds.to_parquet(args.out / "new_r3_crops.parquet", index=False)
    judged.round(4).to_csv(args.out / "new_r3_crops_judge.csv", index=False)
    j = pork(args.out)
    j.round(4).to_csv(args.out / "new_r3_pork_judge.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["item", "target", "base", "method", "n", "windows", "select_base", "select", "confirm_base", "confirm", "relative_gain", "better_years", "ci_high", "decision"]
    print(judged[show].round(3).to_string())
    print(judged[judged.primary][["item", "unseen_2013_2016"]].to_string())
    print(j[show].round(3).to_string())


if __name__ == "__main__":
    main()
