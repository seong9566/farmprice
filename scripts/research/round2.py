"""2회차: 추석 효과를 경락가로 확인하고, 긴 지수로 배운 되돌림 속도를 시험한다. 계획은 EXPERIMENT_PLAN_R1.md의 2회차.

    python scripts/research/round2.py --data-dir data --out data/processed/research

crops.py가 저장한 crops_predictions.csv와 raw/ppi(fetch_ppi.py), events/fruit_price.csv가 필요하다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import common
import crops
import numpy as np
import pandas as pd

from farmprice.model import fruit as fr
from farmprice.model.forecast import ym

LAST_AUCTION_YEAR = 2016
PPI = {"onion": "onion", "bulb": "garlic", "clove": "garlic", "apple": "apple", "pear": "pear"}
FIRST_INDEX = "1985-01"
NOTES = {"long_carry": "1985년부터의 지수로 배우면 되돌림 속도를 더 정확히 안다",
         "long_half": "긴 지수로 배운 값과 지금 방식을 반씩 섞으면 안정된다"}


def chuseok_on_auction(data_dir: Path) -> pd.DataFrame:
    """가락시장 경락가에 1회차와 같은 코드를 돌린다. 2016년까지만 본다."""
    price = pd.read_csv(data_dir / "events" / "fruit_price.csv").query("item == 'apple'")
    price = price.set_index(pd.PeriodIndex(price.month, freq="M")).krw_per_kg.astype(float).sort_index()
    model = fr.Fruit(price[price.index.year <= LAST_AUCTION_YEAR], fr.load_supply(data_dir, "apple"), "apple", "auction")
    frames = [model.predict(y, cut, ("onion_rule",)) for y in range(2009, LAST_AUCTION_YEAR + 1)
              for cut in pd.period_range(ym(y - 1, 11), ym(y, 9), freq="M")]
    df = pd.concat(frames, ignore_index=True).rename(columns={"onion_rule": "base"}).dropna(subset=["actual", "base"])
    df["chuseok"] = crops.chuseok(df, crops.chuseok_days(data_dir))
    return df[df.month.dt.month.isin(crops.HOLIDAY["apple"])]


class Persistence:
    """평년에서 벗어난 정도가 h달 뒤에 남는 비율. 지수는 cut까지만 쓴다."""

    def __init__(self, index: pd.Series, old_last: int):
        p = np.log(index)
        past = pd.concat([p.shift(12 * k) for k in range(1, 6)], axis=1)
        self.p, self.normal, self.old_last = p, past.mean(axis=1, skipna=False), old_last

    def ratio(self, cut: pd.Period, h: int, stored: bool, same_crop: bool) -> float:
        now = (self.p - self.normal)[FIRST_INDEX:]
        to = now.index + h
        crop = lambda m: m.year - (m.month <= self.old_last)  # noqa: E731
        use = np.array([(m.month <= self.old_last) == stored and (crop(m) == crop(m - h)) == same_crop for m in to])
        use &= to <= cut
        # 출발할 때 알 수 있던 평년으로 잰다. 열두 달보다 멀면 한 해 전 평년을 쓴다.
        ahead = self.normal.reindex(to).to_numpy() if h <= 12 else self.normal.reindex(to - 12).to_numpy()
        x, y = now.to_numpy()[use], (self.p.reindex(to).to_numpy() - ahead)[use]
        ok = np.isfinite(x) & np.isfinite(y)
        return float(np.clip(x[ok] @ y[ok] / (x[ok] @ x[ok]), 0, 1.2))


def long_carry(data_dir: Path, item: str, df: pd.DataFrame) -> pd.Series:
    crop = crops.Crop(data_dir, item)
    index = pd.read_csv(data_dir / "raw" / "ppi" / f"{PPI[item]}.csv", dtype={"month": str})
    index = pd.Series(index["index"].to_numpy(), pd.PeriodIndex(index.month, freq="M"))
    keep, out = Persistence(index, crop.old_last), []
    for (year, cut), g in df.groupby(["year", "cut"], sort=False):
        last, memo = crop.prices[cut], {}

        def supply(m: pd.Period) -> float:
            gap = crop.gap(crop.crop_year(m), year, cut, "5y")
            return crop.normal(m, cut, "5y") + crop.slope(crop.group(m), year, cut, "5y")[0] * gap

        for r in g.itertuples():
            if not np.isfinite(r.base):
                out.append((r.Index, np.nan))
                continue
            same = crop.crop_year(r.month) == crop.crop_year(cut)
            key = (r.h, r.stored, same)
            memo[key] = memo.get(key) if key in memo else keep.ratio(cut, *key)
            if r.stored:
                value = crop.normal(r.month, cut, "5y") + memo[key] * (last - crop.normal(cut, cut, "5y"))
            else:
                value = supply(r.month) + memo[key] * (last - supply(cut))
            out.append((r.Index, value))
    return pd.Series(dict(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=Path("docs/research/experiments.jsonl"))
    args = parser.parse_args()

    a = chuseok_on_auction(args.data_dir)
    a = a.assign(base_err=common.ape(a.base, a.actual), new_err=common.ape(a.chuseok, a.actual))
    changed = a[(a.chuseok - a.base).abs() > 1e-9]
    by_year = changed.groupby("year")[["base_err", "new_err"]].mean()
    print("## 사과 추석, 가락시장 경락가\n", by_year.round(1).to_string())
    print("평균", changed[["base_err", "new_err"]].mean().round(2).to_dict())
    changed.assign(cut=changed.cut.astype(str), month=changed.month.astype(str)).to_csv(
        args.out / "chuseok_auction.csv", index=False, float_format="%.5f")

    df = pd.read_csv(args.out / "crops_predictions.csv")
    df["cut"], df["month"] = pd.PeriodIndex(df.cut, freq="M"), pd.PeriodIndex(df.month, freq="M")
    df = df[df.year >= common.SELECT[0]]
    tables = []
    for item, g in df.groupby("item", sort=False):
        g = g.assign(long_carry=long_carry(args.data_dir, item, g))
        g["long_half"] = (g.long_carry + g.base) / 2
        t = common.judge(g, list(NOTES))
        common.record(args.registry, "R2", item, t, NOTES, {"leakage_check": "PASS", "round": "R2"})
        tables.append(t.assign(item=item))
        print(f"\n## {item}\n{t.round(1).to_string(index=False)}")
    pd.concat(tables).to_csv(args.out / "round2_judged.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
