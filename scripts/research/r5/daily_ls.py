"""R5-LSD: 넓힌 축산 일별 경락가로 3차 릿지를 다시 채점한다(30일 뒤, 30일 평균, 다음 달).

    python scripts/research/r5/daily_ls.py --data-dir data --new dl --kmta data/raw/kmta_daily --out out/r5

특징과 벌점은 3차 livestock_r3.py 그대로다. 해마다 1월 1일에 그때까지 정답이 나온 날만으로 배운다. 옛 구간(~2022-07-19)과
새 구간은 가격의 정의가 달라 특징과 정답을 구간 안에서만 만들고, 배울 때만 함께 쓴다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r4"), str(HERE.parent / "r3"), str(HERE.parent / "r2")]
import daily as D  # noqa: E402
import dyn_ls as L  # noqa: E402
import livestock_r3 as L3  # noqa: E402
import short_term as S  # noqa: E402

from farmprice.model import livestock as ls  # noqa: E402

TARGETS = ("d30", "avg30", "next_month")
SPAN = {"d30": 30, "avg30": 30, "next_month": 30}
FEATURES = {"ridge": L3.BASE, "ridge_heads": L3.BASE + L3.HEADS}
MIN_ROWS = 500


def usual(price: pd.Series, monthly: pd.Series) -> pd.DataFrame:
    """그날 아는 월 가격만으로 만든 계절 규칙의 앞으로 한 달 움직임."""
    rows = []
    for t in price.index:
        m = t.to_period("M")
        s = ls.seasonal(monthly[monthly.index < m])
        a, b = s[m.month], s[(m + 1).month]
        rows.append(b - a)
    return pd.Series(rows, index=price.index)


def run(args, item: str) -> pd.DataFrame:
    d = L.daily(args, item)
    monthly = ls.log_prices(ls.build_panel(args.data_dir), item, "wholesale")
    parts = []
    for era, g in d.groupby("era"):
        g = g.assign(price=np.log(g.price), top_share=np.nan)
        x, goals = L3.features(g, None), D.targets(g.price)
        x["season_move"] = usual(g.price, monthly)
        x["ma7"], x["ma30"] = g.price.rolling("7D").mean(), g.price.rolling("30D").mean()
        x["last"] = g.price
        for t in TARGETS:
            parts.append(x.assign(target=t, actual=goals[t], era=era, date=g.index, end=D.target_end(g.index, t)))
    f = pd.concat(parts, ignore_index=True)
    out = []
    for target, g in f.groupby("target", sort=False):
        g = g.sort_values("date", ignore_index=True)
        y, year = (g.actual - g["last"]).to_numpy(), g.date.dt.year.to_numpy()
        for name in FEATURES:
            g[name] = np.nan
        ready = g.chg90.notna().to_numpy()
        for now_year in range(year.min() + 1, year.max() + 1):
            know = np.isfinite(y) & ready & (g.end < pd.Timestamp(now_year, 1, 1)).to_numpy()
            test = (year == now_year) & ready
            if know.sum() >= MIN_ROWS and test.any():
                for name, cols in FEATURES.items():
                    g.loc[test, name] = g["last"][test] + S.ridge_fit(g.loc[know, cols].to_numpy(float), y[know])(g.loc[test, cols].to_numpy(float))
        g["season"] = g["last"] + g.season_move
        g["season_half"] = g["last"] + 0.5 * g.season_move
        out.append(g[["date", "target", "era", "last", "ma7", "ma30", "season", "season_half", *FEATURES, "actual"]])
    return pd.concat(out, ignore_index=True).assign(item=item)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data-dir", "new", "kmta", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    d = pd.concat([run(args, i) for i in L.ITEMS], ignore_index=True)
    day = d.date.dt.to_period("M")
    d["month"] = day.astype(str)
    d["goal"] = np.where(d.target == "next_month", (day + 1).astype(str), (d.date + pd.Timedelta(days=30)).dt.to_period("M").astype(str))
    d.to_parquet(args.out / "daily_ls.parquet", index=False)


if __name__ == "__main__":
    main()
