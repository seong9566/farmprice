"""9차 공급 예측: 가락시장 반입 물량(농식품부 정산정보, 품목 × 날)을 앞서 맞히고, 농업관측 출하량 전망이 실제와 맞았는지 채점한다.

    python scripts/research/r9/supply9.py --work out/r9    # volume9.parquet, supply_day.csv, supply_month.csv, outlook_check.csv

물량은 순거래량(반품·정정 차감)이다. 가락시장 한 곳의 값이므로 전국 출하량이 아니다. 원자료는 저장소에 넣지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ITEMS = {  # 우리 이름 → (정산 품목, 품종 조건)
    "onion": ("양파", None), "baechu": ("배추", None), "radish": ("무", None), "yangbaechu": ("양배추", "~수입|저장"), "carrot": ("당근", "~수입"), "lettuce_red": ("상추", None), "spinach": ("시금치", None),
    "daepa": ("대파", None), "jjokpa": ("쪽파", None), "cucumber_dadagi": ("오이", "다다기"), "cucumber_chwi": ("오이", "취청"), "aehobak": ("호박", "애호박"), "tomato": ("토마토", None), "cherry": ("방울토마토", None),
    "pepper_cheongyang": ("풋고추", "청양"), "pepper_oimat": ("풋고추", "오이고추"), "pepper_green": ("풋고추", "녹광"), "paprika": ("파프리카", None), "eggplant": ("가지", None), "strawberry": ("딸기", None),
    "watermelon": ("수박", None), "chamoe": ("참외", None), "citrus": ("감귤", None), "grape": ("포도", None), "peach": ("복숭아", None), "persimmon": ("단감", None), "potato": ("감자", None), "sweetpotato": ("고구마", None),
    "apple": ("사과", None), "pear": ("배", None), "clove": ("마늘", "깐마늘"),
}
MIN_DAYS = 15


def load(work: Path) -> pd.DataFrame:
    v = pd.concat([pd.read_csv(f) for f in sorted((work / "vol2").glob("20*.csv.gz"))])
    v["date"] = pd.to_datetime(v.date)
    parts = []
    for key, (item, cond) in ITEMS.items():
        q = v[v["item"] == item]
        if cond:
            hit = q.variety.astype(str).str.contains(cond.lstrip("~"))
            q = q[~hit if cond[0] == "~" else hit]
        q = q.groupby("date").agg(kg=("kg", "sum"), amount=("amount", "sum")).reset_index().assign(key=key)
        parts.append(q)
    d = pd.concat(parts)
    total = v.groupby("date").kg.sum()
    open_ = total[total > 0.25 * total.rolling(60, center=True, min_periods=10).median()].index  # 휴장일의 자투리 정산을 뺀다
    d = d[d.date.isin(open_) & (d.kg > 0)]
    return d.sort_values(["key", "date"]).reset_index(drop=True)


def monthly(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(month=d.date.dt.to_period("M"))
    days = d[d.key == "onion"].groupby("month").date.nunique()
    m = d.groupby(["key", "month"]).agg(kg=("kg", "sum"), amount=("amount", "sum")).reset_index()
    m["open_days"] = m.month.map(days)
    m["per_day"] = m.kg / m.open_days
    return m[m.open_days >= MIN_DAYS]


def outlook_check(m: pd.DataFrame, k: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """월보의 출하량 전년 대비 전망 대 가락 반입량(영업일당)의 실제 전년 대비."""
    p = m.set_index(["key", "month"]).per_day
    k = k[k.k.isin([0, 1])].copy()
    k["month"] = pd.PeriodIndex(k.goal, freq="M")
    k["f"] = k.ship.fillna(k.area)
    k["src"] = np.where(k.ship.notna(), "출하량", "출하면적")
    k = k.dropna(subset=["f"])
    now = p.reindex(pd.MultiIndex.from_arrays([k["item"], k.month])).to_numpy()
    ly = p.reindex(pd.MultiIndex.from_arrays([k["item"], k.month - 12])).to_numpy()
    k["actual"] = (now / ly - 1) * 100
    k = k.dropna(subset=["actual"])
    rows = []
    for (item, kk), g in [*k.groupby(["item", "k"]), *[(("전체", kk), g) for kk, g in k.groupby("k")]]:
        if len(g) >= 8:
            big = g[g.f.abs() >= 3]
            rows.append({"item": item, "k": kk, "n": len(g), "corr": g.f.corr(g.actual, method="spearman"), "hit": (np.sign(big.f) == np.sign(big.actual)).mean() * 100, "n_big": len(big),
                         "mae_outlook": (g.f - g.actual).abs().mean(), "mae_same_as_ly": g.actual.abs().mean(), "up_rate": (g.actual > 0).mean() * 100})
    return pd.DataFrame(rows), k


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    d = load(a.work)
    d.to_parquet(a.work / "volume9.parquet")
    m = monthly(d)
    t, rows = outlook_check(m, pd.read_csv(a.work / "krei9.csv"))
    t.round(3).to_csv(a.work / "outlook_check.csv", index=False)
    rows[["item", "issue", "goal", "k", "src", "f", "actual"]].to_csv(a.work / "outlook_rows.csv", index=False)
    print(t.round(2).to_string())
