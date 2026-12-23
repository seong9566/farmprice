"""묶음 W5: 변동성에 견준 급등락을 채점하고, 통과한 경보가 며칠 앞서 울렸는지 센다.

    python scripts/research/r2/shock_relative.py --data-dir data --out data/processed/research-r2

계획은 00_RESEARCH_PLAN.md의 덧붙임 3. direction.py의 결과(shock.parquet, judge_D_shock.csv)가 필요하다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import daily as D
import direction as R
import numpy as np
import pandas as pd

ALERT = 0.9  # 앞선 해들의 위험도 상위 10%를 경고선으로 쓴다


def alerts(d: pd.DataFrame, model: str) -> pd.Series:
    """해마다 앞선 해들의 위험도로 미리 정한 선을 넘은 날."""
    s = d.set_index("date")[model].sort_index()
    return pd.concat([g >= s[s.index.year < year].quantile(ALERT) for year, g in s.groupby(s.index.year) if year >= 2022])


def lead_days(price: pd.Series, d: pd.DataFrame, model: str, h: int, sign: int) -> dict:
    """급등락 하나마다, 문턱을 넘은 날과 그 앞 h일 안의 첫 경고 사이의 날수. 이어진 사건은 하나로 센다."""
    on, limit = alerts(d, model), d.set_index("date").limit.sort_index()
    k = d.set_index("date").k.sort_index()
    v, events, last = price * sign, [], pd.Timestamp.min
    for day in k.index[(k == 1) & (k.index.year >= 2022)]:
        ahead = v[day:day + pd.Timedelta(days=h)]
        cross = ahead.index[(ahead - v[day]).to_numpy() >= limit[day]][0]
        if cross <= last + pd.Timedelta(days=h):  # 앞 사건이 이어지는 중
            last = max(last, cross)
            continue
        last = cross
        before = on[cross - pd.Timedelta(days=h): cross - pd.Timedelta(days=1)]
        events.append((cross - before.index[before][0]).days if before.any() else np.nan)
    e = pd.Series(events, dtype=float)
    hit = k.reindex(on.index)[on]
    return {"events": len(e), "warned": int(e.notna().sum()), "lead_mean": e.mean(), "lead_median": e.median(),
            "lead_3plus": int((e >= 3).sum()), "alert_days": int(on.sum()), "alert_share": on.mean(), "alert_hit": (hit == 1).mean(),
            "event_day_rate": k[k.index.year >= 2022].mean()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    days = {i: D.load(args.data_dir, i) for i in D.SERIES}
    with ProcessPoolExecutor(4) as pool:
        d = pd.concat(pool.map(R.run_shock, [(days, s) for s in R.RELATIVE]), ignore_index=True)
    d.to_parquet(args.out / "shock_relative.parquet", index=False)
    j = R.judge_shock(d)
    j.to_csv(args.out / "judge_W5.csv", index=False)
    fixed, old = pd.read_parquet(args.out / "shock.parquet"), pd.read_csv(args.out / "judge_D_shock.csv")
    rows = []
    for table, preds in ((old, fixed), (j, d)):
        for r in table[table.decision == "PASS"].itertuples():
            h, size, sign = (R.SHOCKS | R.RELATIVE)[r.shock]
            g = preds[(preds["item"] == r.item) & (preds.shock == r.shock)]
            if "limit" not in g or g.limit.isna().all():
                g = g.assign(limit=np.log1p(size) if sign > 0 else -np.log1p(-size))
            rows.append({"item": r.item, "shock": r.shock, "model": r.model, **lead_days(days[r.item].price, g, r.model, h, sign)})
    lead = pd.DataFrame(rows)
    lead.to_csv(args.out / "alert_lead_days.csv", index=False)
    print(j[j.challenger].round(3).to_string(), lead.round(2).to_string(), sep="\n")


if __name__ == "__main__":
    main()
