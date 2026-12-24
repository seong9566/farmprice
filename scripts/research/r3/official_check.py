"""R3-NOW, R3-MIX의 보조 확인: 화면에 쓰는 aT 공식 월평균을 정답으로 해도 같은 결론인지 본다.

    python scripts/research/r3/official_check.py --data-dir data --out data/processed/research-r3

일별 도매가의 달 평균과 공식 월평균은 품종·등급 묶음이 조금 달라 수준이 어긋날 수 있다.
후보 값은 공식 월평균과 일별 평균의 차이를 더해 공식 가격 단위로 옮긴다. 차이는 지난달 한 달(last)과
지난 열두 달 평균(year) 두 가지로 구해 둘 다 적는다(모두 그날 이미 아는 값).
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
from monthly_mix import DAYS, TARGETS, monthly  # noqa: E402

from farmprice.model import forecast as fc  # noqa: E402
from farmprice.model import fruit as fr  # noqa: E402
from farmprice.model.panel import build_panel  # noqa: E402


def official(data_dir: Path) -> dict[str, pd.Series]:
    panel = build_panel(data_dir, weather=False)
    return {"onion": fc.CropModel(panel, "onion", "wholesale").prices, "garlic": fc.CropModel(panel, "garlic", "wholesale").prices,
            "apple": np.log(fr.load_prices(data_dir, "apple")), "pear": np.log(fr.load_prices(data_dir, "pear"))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    p = pd.read_parquet(args.out / "monthly_mix.parquet")
    prices, rows, gaps = official(args.data_dir), [], []
    for item, off in prices.items():
        idx = monthly(D.load(args.data_dir, item).price)
        both = pd.concat([off.rename("official"), idx.rename("daily")], axis=1).dropna()["2017":]
        gaps.append({"item": item, "months": len(both), "mean_gap_pct": (np.exp(both.official - both.daily) - 1).mean() * 100,
                     "mean_abs_gap_pct": J3.ape(both.daily, both.official).mean(),
                     "abs_gap_after_rebase_pct": J3.ape(both.daily - (both.daily - both.official).shift(1), both.official)[1:].mean()})
        for target, k in TARGETS.items():
            g = p[(p["item"] == item) & (p.target == target) & p.refresh & p.shown & p.oper.notna()].copy()
            month = pd.PeriodIndex(g.date, freq="M")
            gap = (off - idx).dropna()  # 공식 − 일별(로그)
            methods = ["mix50", "blend", "last"] + (["mtd", "ma7"] if k == 0 else [])
            for name, known in (("last", gap), ("year", gap.rolling(12, min_periods=6).mean())):
                shift = known.reindex(month - 1).to_numpy()
                h = g.assign(actual=off.reindex(month + k).to_numpy())
                for m in methods:
                    h[m] = (g[m] + shift) if m != "mix50" else (g.oper + g.blend + shift) / 2
                e = J3.evaluate(h, DAYS[target], methods, "oper", None)
                if not e.empty:
                    rows.append(e.assign(item=item, target=target, rebase=name))
    out = pd.concat(rows, ignore_index=True)
    out.round(4).to_csv(args.out / "official_check.csv", index=False)
    pd.DataFrame(gaps).round(3).to_csv(args.out / "official_vs_daily_gap.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(gaps).round(2).to_string())
    print(out[out.method.isin(["mtd", "mix50"])][["item", "target", "rebase", "method", "n", "select_base", "select", "confirm_base", "confirm",
                                                    "relative_gain", "better_years", "ci_high", "meets"]].round(3).to_string())


if __name__ == "__main__":
    main()
