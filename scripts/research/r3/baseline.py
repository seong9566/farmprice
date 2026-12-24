"""대표 성능(전년 12월 초에 한 예측의 다음 해 오차)을 운영 코드에서 다시 만들고, 2차 보고서의 값과 맞춘다.

    python scripts/research/r3/baseline.py --data-dir data --r2-bundle <2차 묶음의 data 폴더> --out data/processed/research-r3

만드는 파일
- yearahead_predictions.csv: 예측 하나하나(기준 달, 목표 달, 예측, 실제, 단순 기준 셋). 한우·돼지의 12월도 들어 있다.
- monthly_predictions.csv: 달마다 다시 한 예측(운영 월 모델, 1~13개월 뒤).
- baseline_metrics.csv: R2_LEGACY(보고서 값), 2차 csv에서 다시 센 값, R3_CORRECTED_BASELINE을 나란히.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import periods

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model import livestock as ls
from farmprice.model.panel import build_panel

FIRST, LAST = 2017, 2026
NAMES = {"onion": "양파", "bulb": "통마늘", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}
REPORTED = {"onion": 21.3, "bulb": 9.8, "clove": 8.3, "apple": 15.4, "pear": 12.7, "beef": 6.1, "pork": 7.0}  # 2차 보고서의 대표값
STAGE = {"onion": "중도매(aT 5대 도시)", "bulb": "중도매(aT)", "clove": "중도매(aT 5대 도시)", "apple": "중도매(aT)", "pear": "중도매(aT)",
         "beef": "도매시장 경락가(거세, 등외 제외)", "pork": "도매시장 경락가(탕박, 제주·등외 제외)"}
COLUMNS = ["series", "name", "distribution_stage", "price_unit", "model_version", "prediction_origin", "last_observation_month",
           "target_month", "model_step_h", "user_term", "predicted", "actual", "base_current_price", "base_same_month_last_year",
           "base_five_year_mean", "ape_pct", "ape_current_price_pct"]


def code_version() -> str:
    here = Path(__file__).parent
    done = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() or "unknown"


def tidy(d: pd.DataFrame, series: str) -> pd.DataFrame:
    """cut, month, h, predicted, actual, current, last_year, five(원 가격)을 공통 모양으로."""
    origin = [(c + 1).start_time.date() for c in d.cut]  # 기준 달 다음 달 초에 예측한다
    out = pd.DataFrame({
        "series": series, "name": NAMES[series], "distribution_stage": STAGE[series], "price_unit": "원/kg",
        "prediction_origin": origin, "last_observation_month": d.cut.astype(str), "target_month": d.month.astype(str),
        "model_step_h": d.h.to_numpy(), "user_term": [periods.user_term(c, o, h) for c, o, h in zip(d.cut, origin, d.h)],
        "predicted": d.predicted.to_numpy(), "actual": d.actual.to_numpy(), "base_current_price": d.current.to_numpy(),
        "base_same_month_last_year": d.last_year.to_numpy(), "base_five_year_mean": d.get("five", pd.Series(np.nan, d.index)).to_numpy()})
    out["ape_pct"] = (out.predicted / out.actual - 1).abs() * 100
    out["ape_current_price_pct"] = (out.base_current_price / out.actual - 1).abs() * 100
    return out


def crops(data_dir: Path) -> pd.DataFrame:
    """양파, 통마늘, 깐마늘: 운영 코드의 backtest(전년 11월 가격까지 알고 한 예측)."""
    t = fc.backtest(build_panel(data_dir, weather=False), LAST)
    t = t[t.market.isin(("wholesale", fc.BULB))].assign(cut=lambda d: [fc.first_cut(y) for y in d.target_year])
    t["series"] = np.where(t["item"] == "onion", "onion", np.where(t.market == fc.BULB, "bulb", "clove"))
    t = t.rename(columns={"model": "predicted", "current_price": "current", "same_month_last_year": "last_year", "five_year_mean": "five"})
    return pd.concat([tidy(g, s) for s, g in t.groupby("series")])


def fruit(data_dir: Path) -> pd.DataFrame:
    out = []
    for item in fr.ITEMS:
        f = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
        method = fr.METHOD[item]
        t = fr.backtest(f, LAST, (method, "current", "last_year", "five_year_mean"))
        t = t[(t.cut.dt.month == 11) & (t.year >= FIRST)]
        e = np.exp(t[[method, "actual", "current", "last_year", "five_year_mean"]])
        e.columns = ["predicted", "actual", "current", "last_year", "five"]
        out.append(tidy(pd.concat([t[["cut", "month", "h"]], e], axis=1), item))
    return pd.concat(out)


def livestock(data_dir: Path, every_cut: bool = False) -> pd.DataFrame:
    """한우·돼지 도매가: 운영 코드의 backtest(13개월 뒤까지). every_cut이 아니면 11월 가격까지 안 예측만."""
    t = ls.backtest(ls.build_panel(data_dir), ls.load_ai())
    t = t[t.market == "wholesale"]
    if not every_cut:
        t = t[t.cut.dt.month == 11]
    e = np.exp(t[["log_price", "actual", "log_current", "log_last_year"]])
    e.columns = ["predicted", "actual", "current", "last_year"]
    d = pd.concat([t[["item", "cut", "month", "h"]], e], axis=1)
    return pd.concat([tidy(g, s) for s, g in d.groupby("item")])


def summary(y: pd.DataFrame, bundle: Path | None) -> pd.DataFrame:
    """대표값을 정의마다 나눠 센다. 목표 달은 모두 그 해 안(전년 12월 제외)."""
    y = y[y.user_term != "current_month"]  # 전년 12월(예측한 그달)은 대표값에 넣지 않는다
    old = pd.read_csv(bundle / "yearahead_predictions.csv") if bundle else None
    rows = []
    for s, g in y.groupby("series", sort=False):
        month = pd.PeriodIndex(g.target_month, freq="M")
        year = month.year
        to_nov = g[month.month <= 11]
        yearly = g.groupby(year).ape_pct.mean()
        row = {"series": s, "name": NAMES[s], "R2_LEGACY_reported": REPORTED[s],
               "R2_csv_recomputed": np.nan, "R2_csv_rows": 0,
               "R3_CORRECTED_BASELINE": g.ape_pct.mean(), "rows": len(g), "months": f"{g.target_month.min()}~{g.target_month.max()}",
               "jan_to_nov_only": to_nov.ape_pct.mean(), "jan_to_nov_rows": len(to_nov),
               "december_targets": g[month.month == 12].ape_pct.mean(), "december_rows": int((month.month == 12).sum()),
               "current_price_baseline": g.ape_current_price_pct.mean(),
               "same_month_last_year_baseline": (g.base_same_month_last_year / g.actual - 1).abs().mean() * 100,
               "years_2017_2021": g[year <= 2021].ape_pct.mean(), "years_2022_2026": g[year >= 2022].ape_pct.mean(),
               "worst_year": int(yearly.idxmax()), "worst_year_mape": yearly.max(), "median_ape": g.ape_pct.median(),
               "bias_pct": ((g.predicted / g.actual - 1) * 100).mean()}
        if old is not None:
            o = old[old["품목"] == NAMES[s]]
            row |= {"R2_csv_recomputed": o["오차율_pct"].mean(), "R2_csv_rows": len(o)}
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--r2-bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    every = livestock(args.data_dir, every_cut=True)
    december = every[every.last_observation_month.str.endswith("-11")]
    y = pd.concat([crops(args.data_dir), fruit(args.data_dir), december], ignore_index=True).assign(model_version=code_version())
    y = y[pd.PeriodIndex(y.target_month, freq="M").year >= FIRST]
    y[COLUMNS].round(3).to_csv(args.out / "yearahead_predictions.csv", index=False)
    every.assign(model_version=code_version())[COLUMNS].round(3).to_csv(args.out / "livestock_monthly_predictions.csv", index=False)
    s = summary(y, args.r2_bundle)
    s.round(3).to_csv(args.out / "baseline_metrics.csv", index=False)
    print(s.round(2).to_string())


if __name__ == "__main__":
    main()
