"""공개했던 예측을 git 기록에서 꺼내 실제 가격이 나온 달만 채점한다.

    python scripts/research/ledger.py --out docs/research/ledger

공개 예측(web/data/*/forecast.csv)은 바뀔 때마다 main에 커밋되므로, 지난 커밋이 곧 고칠 수 없는 예측 이력이다.
과거 시험(backtest)과 섞지 않는다. 실제 가격은 지금의 web/data/*/history.csv에서 읽는다.
"""

from __future__ import annotations

import argparse
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

FOLDERS = ("crops", "fruit", "livestock")
BASIS = {"onion": "양파 상품", "garlic": "깐마늘 상품", "apple": "사과 상품", "pear": "배 상품",
         "beef": "한우 거세 등외 제외", "pork": "돼지 탕박 등외·제주 제외"}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, encoding="utf-8").stdout


def published(ref: str) -> pd.DataFrame:
    rows = []
    for folder in FOLDERS:
        path = f"web/data/{folder}/forecast.csv"
        for line in git("log", "--first-parent", "--diff-filter=AM", "--format=%H %cI", ref, "--", path).splitlines():
            commit, when = line.split()
            d = pd.read_csv(io.StringIO(git("show", f"{commit}:{path}")))
            if "market" not in d:
                d["market"] = "wholesale"
            first = pd.Period(d.month.min(), freq="M")
            rows.append(d.assign(folder=folder, model_version=commit[:7], forecast_created_at=when,
                                 data_cutoff=str(first - 1),
                                 horizon=[(pd.Period(m, freq="M") - first).n + 1 for m in d.month]))
    d = pd.concat(rows, ignore_index=True)
    d.insert(0, "forecast_id", d.model_version + ":" + d["item"] + ":" + d.market + ":" + d.month)
    return d


def actuals(root: Path) -> pd.Series:
    """(품목, 시장, 달)별 실제 가격. 조사가 없어 앞달 값을 이은 달은 뺀다."""
    out = {}
    for folder in FOLDERS:
        for r in pd.read_csv(root / "web" / "data" / folder / "history.csv").to_dict("records"):
            for market in ("wholesale", "retail", "bulb"):
                value = r.get(market, np.nan)
                if pd.notna(value) and not (market == "bulb" and r.get("bulb_carried") in (True, "True")):
                    out[r["item"], market, r["month"]] = float(value)
    return pd.Series(out)


def grade(d: pd.DataFrame, real: pd.Series) -> pd.DataFrame:
    key = list(zip(d["item"], d.market, d.month))
    actual = pd.Series([real.get(k, np.nan) for k in key], index=d.index)
    now = pd.Series([real.get((i, m, c), np.nan) for i, m, c in zip(d["item"], d.market, d.data_cutoff)], index=d.index)
    error = d.mid - actual
    same = np.sign(d.mid - now) == np.sign(actual - now)
    return pd.DataFrame({
        "forecast_id": d.forecast_id, "commodity": d["item"], "variety_grade": d["item"].map(BASIS), "price_type": d.market,
        "unit": "원", "forecast_created_at": d.forecast_created_at, "data_cutoff_at": d.data_cutoff,
        "target_period": d.month, "horizon": d.horizon, "model_version": d.model_version, "predicted_price": d.mid,
        "prediction_lower": d.low, "prediction_upper": d.high, "actual_price": actual, "absolute_error": error.abs(),
        "percentage_error": (error / actual * 100).round(2), "inside": actual.between(d.low, d.high).where(actual.notna()),
        "directional_result": same.where(actual.notna() & now.notna())}).sort_values(["forecast_created_at", "forecast_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ref", default="origin/main")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = grade(published(args.ref), actuals(Path(git("rev-parse", "--show-toplevel").strip())))
    out.to_csv(args.out / "published_forecasts.csv", index=False)
    done = out[out.actual_price.notna()]
    print(f"공개한 예측 {len(out)}개, 실제 가격이 나온 것 {len(done)}개")
    if len(done):
        t = done.assign(ape=done.percentage_error.abs()).groupby(["commodity", "price_type", "horizon"])
        print(t.agg(n=("ape", "size"), mape=("ape", "mean"), inside=("inside", "mean")).round(2).to_string())


if __name__ == "__main__":
    main()
