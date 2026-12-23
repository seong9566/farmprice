"""돼지 부위별 식육포장가격이 경매 낙찰가를 얼마나 따라 움직이는지 잰다. 규칙은 docs/pork-data-plan.md.

    python scripts/compare_cuts.py --data-dir data --out data/processed/comparison_cuts --ai-model amazon/chronos-2

웹의 "지금 살까 기다릴까"는 부위 매입가가 낙찰가 예측과 같은 비율로 움직인다고 봤다(same). 부위마다 그때까지의 자료로 잰
비율만큼만 움직인다고 볼 때(by_part), 지금 값이 그대로라고 볼 때(flat)와 견준다. 낙찰가는 실제가 아니라 그때 한 예측을 쓴다.
raw/ekape_part_price/pork_part_price_month.csv(month와 부위별 원/kg)가 필요하다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from compare_farms import tested

from farmprice.model import livestock as ls

CUTS = ["삼겹살", "목심", "앞다리", "갈비", "등심", "안심", "뒷다리"]
LEADS = (2, 3, 4)  # 화면에서는 1~3달 뒤를 고르는데, 아는 가격이 지난달 것이라 2~4달 앞이 된다
FIRST = 2022
MIN_PAIRS = 24


def slope(price: pd.Series, auction: pd.Series, h: int, cut: pd.Period) -> float:
    """cut까지 끝난 h개월 변화들로 잰, 낙찰가가 1% 움직일 때 부위 값이 움직인 %."""
    x, y = auction[:cut].diff(h), price[:cut].diff(h)
    ok = x.notna() & y.notna()
    return np.polyfit(x[ok], y[ok], 1)[0] if ok.sum() >= MIN_PAIRS else np.nan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ai-model", default=ls.AI_MODEL)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.data_dir / "raw" / "ekape_part_price" / "pork_part_price_month.csv", index_col="month")
    d.index = pd.PeriodIndex(d.index, freq="M")
    parts = np.log(d.reindex(pd.period_range(d.index.min(), d.index.max(), freq="M")))
    panel = ls.build_panel(args.data_dir)
    auction = ls.log_prices(panel, "pork", "wholesale").reindex(parts.index)
    f = tested(panel, "pork", "wholesale", ls.load_ai(args.ai_model))
    f = f[f.h.isin(LEADS) & (f.year >= FIRST) & f.cut.isin(parts.index) & f.month.isin(parts.index)]
    rows = []
    for name in CUTS:
        for t in f.itertuples():
            now, actual = parts[name].get(t.cut), parts[name].get(t.month)
            if not np.isfinite([now, actual]).all():
                continue
            b = slope(parts[name], auction, t.h, t.cut)
            move = t.design - auction[t.cut]
            rows.append({"part": name, "h": t.h, "year": t.year, "slope": b,
                         "log_error": now + b * move - actual,
                         **{k: abs(np.exp(now + m - actual) - 1) * 100
                            for k, m in (("same", move), ("by_part", b * move), ("flat", 0.0))}})
    r = pd.DataFrame(rows).dropna()
    yearly = r.groupby(["part", "year"])[["same", "by_part", "flat"]].mean()
    out = r.groupby("part")[["same", "by_part", "flat"]].mean()
    out["better_years"] = (yearly.by_part < yearly.same).groupby("part").sum()
    out["n"] = r.groupby("part").size()
    spread = r.assign(e=np.abs(r.log_error)).groupby(["part", "h"]).e.quantile(0.8).unstack()
    for h in LEADS:
        out[f"slope_{h}"] = [slope(parts[p], auction, h, parts.index[-1]) for p in out.index]
    for h in LEADS:
        out[f"spread_{h}"] = spread[h]  # 예측의 80%가 이 안에 든 로그 오차. 화면의 범위에 쓴다
    out["pass"] = (out.by_part - out.same <= -0.3) & (out.better_years >= 4)
    out = out.reindex(CUTS)
    out.to_csv(args.out / "cuts.csv", float_format="%.3f")
    print(out.round(2).to_string())
    print(r.groupby(["part", "h"])[["same", "by_part", "flat"]].mean().round(1).unstack().to_string())


if __name__ == "__main__":
    main()
