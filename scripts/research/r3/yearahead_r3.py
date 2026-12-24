"""R3-POOL, R3-ONION: 연말 고정·매달 예측(1차와 같은 틀)에서 탄력성 나눠 쓰기와 양파 저장 기간 되돌림을 채점한다.

    python scripts/research/r3/yearahead_r3.py --data-dir data --out data/processed/research-r3   # 약 5분

기준(base)은 운영 코드의 예측이다. 판정은 1차 기준(common.judge의 조건)이고 통과할 수 있는 것은 계획에 적은 주 후보뿐이다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
import common  # noqa: E402
import crops as C  # noqa: E402

from farmprice.model import forecast as fc  # noqa: E402
from farmprice.model import fruit as fr  # noqa: E402
from farmprice.model.forecast import ym  # noqa: E402
from farmprice.model.panel import build_panel  # noqa: E402

GROUPS = {"A": (("onion",), ("bulb", "clove")), "B": (("apple",), ("pear",))}  # 통마늘과 깐마늘은 같은 원료라 하나로 센다
PRIMARY = {"onion": ("partial", "revert_thr"), "bulb": ("partial",), "clove": ("partial",), "apple": ("partial",), "pear": ("partial",)}
STORAGE_CUTS, REVERT_MONTHS = (11, 12, 1, 2), (1, 2, 3, 4, 5, 6)


def through_origin(x: list[float], y: list[float]) -> tuple[float, float]:
    """원점을 지나는 기울기와 그 분산. 자료가 둘 못 되면 분산은 무한대."""
    x, y = np.array(x), np.array(y)
    if len(x) == 0 or not x @ x:
        return 0.0, np.inf
    b = float(x @ y / (x @ x))
    v = float(((y - b * x) ** 2).sum() / (len(x) - 1) / (x @ x)) if len(x) > 1 else np.inf
    return b, v


def crop_slope(m: fc.CropModel, known: pd.Series, name: str, year: int) -> tuple[float, float]:
    """CropModel.elasticity와 같은 자료로 구한, 자르기 전의 기울기와 분산."""
    gaps, moves = [], []
    first_gap = m.supply.production.index.min() + fc.MIN_NORMAL_YEARS
    for month, price in known.items():
        in_old = month.month <= fc.OLD_LAST[m.item]
        if name == "next":
            if not in_old:
                continue
            crop_year = month.year - 1
        else:
            if month.year >= year or fc.season(m.item, month.month) != name:
                continue
            crop_year = month.year
        normal = fc._normal_price(known[known.index < month], month)
        if not np.isnan(normal) and crop_year >= first_gap:
            gaps.append(m.supply.actual_gap(crop_year))
            moves.append(price - normal)
    return through_origin(gaps, moves)


def fruit_slope(f: fr.Fruit, cut: pd.Period, old: bool) -> tuple[float, float]:
    x, y = [], []
    for month, price in f.prices[f.prices.index <= cut].items():
        if (month.month <= fr.OLD_LAST) != old:
            continue
        crop = month.year - old
        if crop < 2008 or ym(crop + 1, 1) > cut + 1:
            continue
        normal = fc._normal_price(f.prices[f.prices.index < month], month)
        if np.isfinite(normal):
            x.append(f.gap(crop, ym(crop + 1, 1)))
            y.append(price - normal)
    return through_origin(x, y)


def combine(parts: list[tuple[float, float]]) -> tuple[float, float]:
    """정밀도(분산의 역수)로 가중한 평균과 그 분산."""
    parts = [(b, v) for b, v in parts if np.isfinite(v) and v > 0]
    if not parts:
        return 0.0, np.inf
    w = np.array([1 / v for _, v in parts])
    return float(w @ np.array([b for b, _ in parts]) / w.sum()), float(1 / w.sum())


def shrink(own: tuple[float, float], units: list[tuple[float, float]], mode: str) -> float:
    """경험적 베이즈: 품목 추정 분산 ÷ (품목 추정 분산 + 품목 사이 분산)만큼 묶음 평균 쪽으로 당긴다."""
    units = [u for u in units if np.isfinite(u[1])]
    if len(units) < 2 or not np.isfinite(own[1]):
        return min(0.0, own[0])
    mean, _ = combine(units)
    if mode == "pooled":
        return min(0.0, mean)
    between = max(0.0, float(np.var([b for b, _ in units], ddof=1) - np.mean([v for _, v in units])))
    weight = own[1] / (own[1] + between) if own[1] + between > 0 else 1.0
    return min(0.0, own[0] + weight * (mean - own[0]))


class Pool:
    """운영 모델의 elasticity를 묶음 안에서 나눠 쓰는 값으로 바꿔 끼운다. 예측 계산은 운영 코드 그대로다."""

    def __init__(self, crops: dict[str, C.Crop]):
        self.crops, self.mode, self.cache, self.log = crops, None, {}, []
        self.original = {i: c.model.elasticity for i, c in crops.items()}
        for item, c in crops.items():
            c.model.elasticity = (lambda cut, old, item=item: self.fruit(item, cut, old)) if c.is_fruit else \
                (lambda known, name, year, item=item: self.crop(item, known, name, year))

    def slope(self, item: str, stored: bool, name: str | None, year: int, cut: pd.Period) -> tuple[float, float]:
        """품목 하나의 저장분 또는 햇작물 기울기. name이 없으면(짝 품목) 햇작물 구간들을 정밀도로 평균한다."""
        key = (item, stored, name, year, cut)
        if key not in self.cache:
            c = self.crops[item]
            if c.is_fruit:
                out = fruit_slope(c.model, cut, stored)
            else:
                known = c.prices[c.prices.index <= cut]
                names = ["next"] if stored else [name] if name else [n for n, _ in fc.SEASONS[c.crop][1:]] or ["new"]
                out = combine([crop_slope(c.model, known, n, year) for n in names]) if len(names) > 1 else crop_slope(c.model, known, names[0], year)
            self.cache[key] = out
        return self.cache[key]

    def pooled(self, item: str, stored: bool, name: str | None, year: int, cut: pd.Period) -> float:
        own = self.slope(item, stored, name, year, cut)
        group = next(g for g in GROUPS.values() if any(item in unit for unit in g))
        units = []
        for unit in group:
            parts = [own if i == item else self.slope(i, stored, None, year, cut) for i in unit]
            parts = [p for p in parts if np.isfinite(p[1])]
            if parts:
                units.append((float(np.mean([b for b, _ in parts])), float(np.mean([v for _, v in parts]))))
        out = shrink(own, units, self.mode)
        self.log.append({"item": item, "stored": stored, "segment": name, "year": year, "cut": str(cut), "mode": self.mode,
                         "own": min(0.0, own[0]), "used": out})
        return out

    def crop(self, item: str, known: pd.Series, name: str, year: int) -> float:
        if self.mode is None:
            return self.original[item](known, name, year)
        return self.pooled(item, name == "next", None if name == "next" else name, year, known.index[-1])

    def fruit(self, item: str, cut: pd.Period, old: bool) -> float:
        if self.mode is None:
            return self.original[item](cut, old)
        return self.pooled(item, old, None, 0, cut)


def predictions(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = build_panel(data_dir, weather=False)
    crops = {i: C.Crop(data_dir, i, panel) for i in C.ITEMS}
    pool, frames = Pool(crops), []
    for item, crop in crops.items():
        for year in range(C.FIRST_YEAR, C.LAST_YEAR + 1):
            for cut in pd.period_range(ym(year - 1, 11), ym(year, 10), freq="M"):
                if cut not in crop.prices.index:
                    continue
                try:
                    out = {}
                    for mode in (None, "partial", "pooled"):
                        pool.mode = mode
                        out[mode or "base"] = crop.production(year, cut)
                except (ValueError, KeyError):
                    continue
                finally:
                    pool.mode = None
                m = out["base"][["month", "h", "stored"]].assign(base=out["base"].value, partial=out["partial"].value, pooled=out["pooled"].value,
                                                                 item=item, year=year, cut=cut, now=crop.prices[cut])
                m["normal"] = [crop.normal(x, cut, "5y") for x in m.month]
                m["now_dev"] = crop.prices[cut] - crop.normal(cut, cut - 1, "5y")
                m["last_year"] = [crop.prices.get(x - 12, crop.prices[cut]) if x - 12 <= cut else crop.prices[cut] for x in m.month]
                m["actual"] = m.month.map(crop.actual).astype(float)
                frames.append(m)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(pool.log).drop_duplicates()


def revert(d: pd.DataFrame, use_threshold: bool) -> np.ndarray:
    """양파: 저장 기간(11~2월)에 본 1~6월 예측을 평년 쪽으로 되돌린다. 문턱과 비율은 앞선 해들만으로 정한다."""
    out = d.base.to_numpy().copy()
    applies = d.cut.dt.month.isin(STORAGE_CUTS) & d.month.dt.month.isin(REVERT_MONTHS) & d.normal.notna()
    for year in sorted(d.year.unique()):
        past = d[(d.year < year) & applies & d.actual.notna()]
        nov = past[past.cut.dt.month == 11].drop_duplicates("year")
        if len(nov) < 3:
            continue
        threshold = nov.now_dev.abs().median() if use_threshold else 0.0
        far = past[past.now_dev.abs() >= threshold]
        for month in REVERT_MONTHS:
            p = far[far.month.dt.month == month]
            if len(p) < 3:
                continue
            x, y = (p.normal - p.base).to_numpy(), (p.actual - p.base).to_numpy()
            rate = float(np.clip(x @ y / (x @ x), 0, 1)) if x @ x else 0.0
            now = (d.year == year) & applies & (d.month.dt.month == month) & (d.now_dev.abs() >= threshold)
            out[now.to_numpy()] = (d.base + rate * (d.normal - d.base))[now].to_numpy()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    p, slopes = predictions(args.data_dir)
    onion = p["item"] == "onion"
    p.loc[onion, "revert_thr"], p.loc[onion, "revert_all"] = revert(p[onion], True), revert(p[onion], False)
    p.to_parquet(args.out / "yearahead_r3.parquet", index=False)
    slopes.round(4).to_csv(args.out / "pooled_slopes.csv", index=False)
    rows = []
    for item, g in p.groupby("item", sort=False):
        names = ["partial", "pooled"] + (["revert_thr", "revert_all"] if item == "onion" else [])
        t = common.judge(g, names).assign(item=item)
        t["primary"] = t.candidate.isin(PRIMARY[item])
        t["decision"] = np.where(t.meets_all, np.where(t.primary, "BACKTEST_PASSED", "EXPERIMENTAL"), "REJECTED")
        rows.append(t)
    j = pd.concat(rows, ignore_index=True)
    j.round(4).to_csv(args.out / "yearahead_r3_judge.csv", index=False)
    # 양파 12월 초 예측의 오차를 목표 달 묶음과 해마다 나눈다(설명)
    o = p[onion & (p.cut.dt.month == 11) & p.actual.notna() & (p.year >= 2017)].copy()
    o["bucket"] = pd.cut(o.month.dt.month, [0, 2, 4, 6, 10, 12], labels=["1-2월", "3-4월", "5-6월", "7-10월", "11-12월"])
    for m in ("base", "now", "normal", "last_year", "revert_thr"):
        o[m + "_ape"] = common.ape(o[m], o.actual)
    cols = [c for c in o.columns if c.endswith("_ape")]
    o.groupby("bucket", observed=True)[cols].mean().round(2).to_csv(args.out / "onion_storage_buckets.csv")
    o.pivot_table(index="year", columns="bucket", values="base_ape", observed=True).round(1).to_csv(args.out / "onion_storage_by_year.csv")
    pd.set_option("display.width", 250)
    print(j[["item", "candidate", "select_base", "select", "confirm_base", "confirm", "better_years", "december_base", "december", "gain_low",
             "gain_high", "meets_all", "decision"]].round(2).to_string())
    print(o.groupby("bucket", observed=True)[cols].mean().round(2))


if __name__ == "__main__":
    main()
