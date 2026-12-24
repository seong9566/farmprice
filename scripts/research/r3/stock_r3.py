"""R3-STOCK: 재고 흐름식과, 가락시장 누적 거래량으로 본 양파 출하 속도의 탐색(설명용, 판정 없음).

    python scripts/research/r3/stock_r3.py --data-dir data --out data/processed/research-r3

실제 저장량(톤) 통계는 공개되지 않는다. 가락시장 거래량은 한 시장의 반입량이라 전국 재고로 부르지 않는다.
여기서 구하는 것은 "앞선 해들 같은 때보다 가락시장에 빨리 나왔는가"뿐이다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r2"))
import daily as D  # noqa: E402


def closing_stock(opening: float, inflow: float, imports: float, outflow: float, exports: float, disposal: float, loss: float) -> float:
    """기말 재고 = 기초 + 입고 + 수입 − 출고 − 수출 − 폐기 − 감모. 음수가 나오면 입력이 서로 맞지 않는 것이다."""
    closing = opening + inflow + imports - outflow - exports - disposal - loss
    if closing < -1e-9:
        raise ValueError(f"기말 재고가 음수입니다({closing:.1f}). 출고·폐기·감모의 합이 들어온 양보다 큽니다")
    return closing


def roll(opening: float, months: pd.DataFrame, loss_rate: float) -> pd.DataFrame:
    """달마다 흐름식을 이어 간 추정 재고. months에는 inflow, imports, outflow, exports, disposal이 있다. 감모는 기초 재고의 loss_rate."""
    rows, stock = [], opening
    for month, r in months.iterrows():
        loss = stock * loss_rate
        end = closing_stock(stock, r.inflow, r.imports, r.outflow, r.exports, r.disposal, loss)
        rows.append({"month": month, "opening": stock, "loss": loss, "closing": end})
        stock = end
    return pd.DataFrame(rows).set_index("month")


def ship_pace(day: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """양파: 9월 1일~11월 30일 가락시장 거래량이 앞선 해들의 같은 기간 평균보다 많은 정도와, 그 뒤 1~3월 가격이 11월보다 오른 정도."""
    q = day.qty
    month = np.log(np.exp(price).groupby(price.index.to_period("M")).mean())
    rows = []
    for year in sorted(set(q.index.year)):
        autumn = q[f"{year}-09-01":f"{year}-11-30"]
        if len(autumn) < 40:
            continue
        nov, spring = month.get(pd.Period(f"{year}-11", "M")), [month.get(pd.Period(f"{year + 1}-{m:02d}", "M")) for m in (1, 2, 3)]
        spring = [s for s in spring if s is not None and np.isfinite(s)]
        rows.append({"crop_year": year, "autumn_kg": autumn.sum(), "days": len(autumn),
                     "spring_vs_nov_pct": (np.exp(np.mean(spring) - nov) - 1) * 100 if spring and nov is not None else np.nan})
    t = pd.DataFrame(rows).set_index("crop_year")
    t["pace_vs_earlier_pct"] = (t.autumn_kg / t.autumn_kg.expanding().mean().shift(1) - 1) * 100
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    d = pd.read_csv(args.out / "settlement_dedup/settlement_formal_daily.csv", parse_dates=["date"])
    day = d[d["item"] == "onion"].set_index("date")
    t = ship_pace(day, D.load(args.data_dir, "onion").price)
    ok = t.dropna()
    t.attrs["corr"] = float(ok.pace_vs_earlier_pct.corr(ok.spring_vs_nov_pct)) if len(ok) >= 3 else np.nan
    t.round(2).to_csv(args.out / "onion_ship_pace.csv")
    print(t.round(1).to_string(), f"\n해 수 {len(ok)}, 상관 {t.attrs['corr']:.2f} (해가 적어 판정하지 않는다)")


if __name__ == "__main__":
    main()
