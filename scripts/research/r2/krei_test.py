"""묶음 B: 농업관측센터 월보(발표 당시 재고, 출하 전망, 가격 전망)가 단기 예측에 도움이 되는지 채점한다.

    python scripts/research/r2/krei_test.py --data-dir data --reports-csv data/processed/research-r2/krei_reports.csv \
        --out data/processed/research-r2

예측 시점은 월보가 나온 날(그날 조사가 없으면 다음 조사일)이다. `ridge`는 같은 시점에서 가격 특징만으로 배운 것이라,
`ridge_krei`와의 차이가 월보의 몫이다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import daily as D
import numpy as np
import pandas as pd
import short_term as S
from judge import judge

TARGETS = ("d30", "d60", "d90", "avg30", "next_month")
EXTRA = {"onion": ["krei_gap", "krei_trend", "stock"], "garlic": ["krei_gap", "krei_trend", "stock"],
         "apple": ["krei_gap", "ship_now", "ship_later"], "pear": ["krei_gap", "ship_now", "ship_later"]}
PAST_ISSUES, MIN_ISSUES = 12, 4


def report_features(reports: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """발표일마다 그날까지 아는 것만으로 만든 월보 특징.

    월보의 가격은 가락시장 경락가 등이라 중도매 가격과 높이가 다르다. 이미 끝난 달의 '실제 - 월보' 차이 중앙값
    (같은 가격 종류의 최근 12호)만큼 옮긴 뒤 현재 가격과 견준다.
    """
    r = reports.sort_values("published_at").reset_index(drop=True)
    level = np.exp(price)
    monthly = np.log(level.groupby(level.index.to_period("M")).mean())
    goal = pd.PeriodIndex(r.target_month, freq="M")
    mid = np.log((r.price_low + r.price_high) / 2).to_numpy()
    miss = monthly.reindex(goal).to_numpy() - mid
    ends = goal.to_timestamp(how="end").normalize()
    rows = []
    for i, x in r.iterrows():
        pos = price.index.searchsorted(x.published_at)
        if pos >= len(price) or (price.index[pos] - x.published_at).days > 7:
            continue
        day, now = price.index[pos], price.iloc[pos]
        known = (ends < x.published_at) & np.isfinite(miss) & (r.price_basis == x.price_basis).to_numpy()
        past = miss[known][-PAST_ISSUES:]
        gap = mid[i] + np.median(past) - now if len(past) >= MIN_ISSUES else np.nan
        rows.append({"date": day, "krei_gap": gap if abs(gap) < 0.7 else np.nan, "krei_trend": x.get("price_trend"),
                     "stock": _yoy(x.get("stock_yoy")), "ship_now": _yoy(x.get("ship_now")), "ship_later": _yoy(x.get("ship_later"))})
    return pd.DataFrame(rows).drop_duplicates("date", keep="last").set_index("date").astype(float)


def _yoy(pct) -> float:
    return float(np.clip(np.log1p(pct / 100), -1, 1)) if pd.notna(pct) and pct > -100 else np.nan


def run(d: pd.DataFrame, reports: pd.DataFrame, item: str, target: str) -> pd.DataFrame:
    f = S.frame(d, item, target).join(report_features(reports, d.price), how="inner")
    out = []
    for year in range(S.FIRST, S.LAST + 1):
        train = f[S.learnable(f.index, f.y.to_numpy(), target, pd.Timestamp(year, 1, 1))]
        test = f[f.index.year == year]
        row = {"item": item, "target": target, "date": test.index, "now": test.now.to_numpy(),
               "actual": (test.now + test.y).to_numpy(), "last": test.now.to_numpy()}
        for name, cols in (("ridge", S.FEATURES), ("ridge_krei", [*S.FEATURES, *EXTRA[item]]), ("krei_only", EXTRA[item])):
            row[name] = test.now.to_numpy() + S.ridge_fit(train[cols].to_numpy(), train.y.to_numpy())(test[cols].to_numpy())
        if target == "avg30":
            row["krei_price"] = (test.now + test.krei_gap.fillna(0)).to_numpy()
        out.append(pd.DataFrame(row))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reports-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = pd.read_csv(args.reports_csv, parse_dates=["published_at"])
    parts, judged = [], []
    for item in D.SERIES:
        d = D.load(args.data_dir, item)
        for target in TARGETS:
            p = run(d, reports[reports["item"] == item], item, target)
            parts.append(p)
            # krei_only는 계획에 없던 참고용이라 판정에서 뺀다
            names = ["ridge", "ridge_krei"] + (["krei_price"] if target == "avg30" else [])
            j = judge(p, target, names)
            own = judge(p, target, ["ridge_krei"], base="ridge")
            j["gain_vs_ridge"] = [own.relative_gain.iloc[0] if m == "ridge_krei" else np.nan for m in j.candidate]
            j["years_vs_ridge"] = [own.better_years.iloc[0] if m == "ridge_krei" else np.nan for m in j.candidate]
            judged.append(j.assign(item=item))
    pd.concat(parts, ignore_index=True).to_parquet(args.out / "krei_test.parquet", index=False)
    j = pd.concat(judged, ignore_index=True)
    j.to_csv(args.out / "judge_B.csv", index=False)
    print(j[["item", "target", "candidate", "select_base", "select", "confirm_base", "confirm", "relative_gain", "better_years",
             "gain_high", "windows", "decision", "gain_vs_ridge", "years_vs_ridge"]].round(3).to_string())


if __name__ == "__main__":
    main()
