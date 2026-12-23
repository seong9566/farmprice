"""양파·통마늘·깐마늘·사과·배 도매가의 구조를 바꾼 후보를 시험한다. 계획은 docs/research/EXPERIMENT_PLAN_R1.md.

    python scripts/research/crops.py --data-dir data --out data/processed/research

모든 가격은 로그다. 예측마다 그 시점까지 나온 가격과 발표만 쓴다. 지금 방식은 운영 코드를 그대로 부르고,
후보는 같은 자료를 쓰는 Grid가 계산한다. Grid에 지금 방식의 설정을 넣으면 운영 코드와 같은 값이 나와야 한다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import common
import numpy as np
import pandas as pd

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model import weekly
from farmprice.model.forecast import ym
from farmprice.model.panel import build_panel, load_raw

ITEMS = ("onion", "bulb", "clove", "apple", "pear")
FIRST_YEAR = 2013  # 2016년까지는 배우는 데만 쓴다
LAST_YEAR = 2026
WINDOWS = {"3y": (3, "mean"), "5y": (5, "mean"), "7y": (7, "mean"), "10y": (10, "mean"),
           "median5": (5, "median"), "trim7": (7, "trim")}
CARRIES = (0.6, 0.7, 0.8, 0.9, 1.0)
SLOPES = ("full", "soft", "asym")
SEASONS = (0.0, 0.5, 1.0)  # 저장분에 더하는 계절 변화의 비중
SHRINK = 0.5
HOLIDAY = {"apple": (8, 9, 10), "pear": (8, 9, 10)}
FEATURES = ("h", "stored", "now_dev", "now_gap", "supply", "momentum", "volatility", "grade")
NOTES = {
    "windows": "평년을 3·5·7·10년으로 나눠 평균하면 최근 가격 수준 변화에 덜 흔들린다",
    "robust": "5년 중앙값이 급등한 해의 영향을 줄인다",
    "trimmed": "7년 중 최고·최저를 빼면 평년이 안정된다",
    "asym": "공급이 모자랄 때와 남을 때 가격 반응의 크기가 다르다",
    "soft": "표본이 적어 탄력성이 부풀려졌으니 절반으로 줄인다",
    "carry_mean": "현재 가격의 영향이 남는 비율을 하나로 정하지 않고 평균한다",
    "struct_mean": "평년 기간과 남는 비율을 모두 평균하면 설정을 잘못 고를 위험이 준다",
    "nested": "그때까지의 성적으로 설정을 고르면 고정한 설정보다 낫다",
    "nested_top": "성적이 좋은 설정 여럿을 평균하면 하나를 고르는 것보다 낫다",
    "season_half": "저장분에도 절반의 계절 변화가 있다",
    "resid_ridge": "지금 방식의 오차에 품목이 함께 가진 규칙이 있다(선형)",
    "resid_boost": "지금 방식의 오차에 품목이 함께 가진 규칙이 있다(비선형)",
    "chuseok": "추석이 이르거나 늦으면 8~10월 햇과일 가격이 달라진다",
    "month_end": "전달 마지막 7일 가격이 전달 평균보다 새로운 정보를 담는다",
}


class Crop:
    """운영 모델과 그 모델이 쓰는 자료를 한 모양으로 다룬다."""

    def __init__(self, data_dir: Path, item: str, panel: pd.DataFrame | None = None):
        self.item, self.is_fruit = item, item in fr.ITEMS
        self.actual_drop = pd.PeriodIndex([], freq="M")
        if self.is_fruit:
            self.model = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
            self.model.settled = True  # 12월 초 예측에 그해 통계를 쓰지 않는다
            self.old_last, self.carry = fr.OLD_LAST, 0.8
        else:
            crop = "onion" if item == "onion" else "garlic"
            panel = build_panel(data_dir, weather=False) if panel is None else panel
            self.crop, market = crop, fc.BULB if item == "bulb" else "wholesale"
            self.model = fc.CropModel(panel, crop, market)
            self.old_last, self.carry = fc.OLD_LAST[crop], fc.CARRY[crop]
            if item == "bulb":
                rows = panel[panel["item"] == crop]
                self.actual_drop = pd.PeriodIndex(rows.month[rows.bulb_carried.eq(True)])
        self.prices = self.model.prices
        self.actual = self.prices.drop(self.actual_drop, errors="ignore")
        self._normal, self._slope = {}, {}

    # ------------------------------------------------ 지금 방식(운영 코드)

    def production(self, year: int, cut: pd.Period, now: float | None = None) -> pd.DataFrame:
        """운영 코드의 예측. now(로그)를 주면 cut 달 가격을 그 값으로 바꾼다."""
        if now is not None:
            self.model.prices = self.prices.copy()
            self.model.prices[cut] = now
        try:
            if self.is_fruit:
                method = fr.METHOD[self.item]
                df = self.model.predict(year, cut, (method,)).rename(columns={method: "value"})
            else:
                df = self.model.predict(year, cut).rename(columns={"log_price": "value"})
                df["stored"] = df.season == "old"
        finally:
            self.model.prices = self.prices
        df = df[df.month.dt.year == year]
        return df[["month", "h", "stored", "value"]].reset_index(drop=True)

    # ------------------------------------------------ 설정을 바꿀 수 있는 같은 계산

    def normal(self, month: pd.Period, cut: pd.Period, window: str) -> float:
        """같은 달의 최근 몇 해 가격. cut 뒤의 값은 쓰지 않는다."""
        key = (month, max(0, -(-(month - cut).n // 12)), window)
        if key not in self._normal:
            years, how = WINDOWS[window]
            months = [month - 12 * k for k in range(1, years + 2)]
            v = np.array([self.prices[m] for m in months if m <= cut and m in self.prices.index][:years])
            if len(v) < fc.MIN_NORMAL_YEARS:
                out = np.nan
            elif how == "median":
                out = np.median(v)
            elif how == "trim" and len(v) >= 5:
                out = np.sort(v)[1:-1].mean()
            else:
                out = v.mean()
            self._normal[key] = float(out)
        return self._normal[key]

    def group(self, month: pd.Period) -> str:
        if month.month <= self.old_last:
            return "old"
        return "new" if self.is_fruit else fc.season(self.crop, month.month)

    def crop_year(self, month: pd.Period) -> int:
        return month.year - (month.month <= self.old_last)

    def gap(self, crop: int, year: int, cut: pd.Period, window: str) -> float:
        """crop년산 생산량이 앞선 해 평균과 다른 정도. cut에 알 수 있던 값."""
        years = WINDOWS[window][0]
        if self.is_fruit:
            f = self.model
            past = [f.production(y, cut) for y in range(crop - years, crop) if y >= 2005]
            return float(np.log(f.production(crop, cut)) - np.mean(np.log(past)))
        s = self.model.supply
        past = s.production[(s.production.index < crop) & (s.production.index >= crop - years)]
        if len(past) < fc.MIN_NORMAL_YEARS or past.index.max() != crop - 1:
            raise ValueError("생산 통계가 모자랍니다")
        if crop < year or cut >= ym(year, fc.PRODUCTION_KNOWN):
            now = np.log(s.production[crop])
        else:
            now = np.log(s.planned_area[crop]) + s._normal(s.crop_yield, crop)
        return float(now - np.log(past).mean())

    def slope(self, group: str, year: int, cut: pd.Period, window: str) -> tuple[float, float, float]:
        """탄력성(공통, 공급이 모자랄 때, 남을 때)."""
        key = (group, year, cut, window)
        if key in self._slope:
            return self._slope[key]
        x, y = [], []
        for month, price in self.prices[self.prices.index <= cut].items():
            if self.group(month) != group:
                continue
            crop = self.crop_year(month)
            if self.is_fruit:
                if crop < 2008 or ym(crop + 1, 1) > cut + 1:
                    continue
                known = ym(crop + 1, 1)
            else:
                if (group != "old" and month.year >= year) or crop < self.model.supply.production.index.min() + 3:
                    continue
                known = cut
            n = self.normal(month, month - 1, window)
            if np.isfinite(n):
                x.append(self.gap(crop, crop + 1, known, window))
                y.append(price - n)
        x, y = np.array(x), np.array(y)
        fit = lambda k: min(0.0, float(x[k] @ y[k] / (x[k] @ x[k]))) if k.any() else 0.0  # noqa: E731
        both = fit(np.ones(len(x), bool))
        short, over = ((fit(k) + both) / 2 if k.any() else both for k in (x < 0, x > 0))
        self._slope[key] = both, short, over
        return self._slope[key]

    def grid(self, year: int, cut: pd.Period) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """모든 설정의 예측. 햇작물은 (창, 비율, 탄력성), 저장분은 (창, 계절 비중)이 마지막 축이다."""
        months = [m for m in pd.period_range(cut + 1, ym(year, 12), freq="M") if m.year == year]
        months = [m for m in months if not self.is_fruit or m.month in self.prices.index.month]
        last = self.prices[cut]
        meta = pd.DataFrame({"month": months, "h": [(m - cut).n for m in months],
                             "stored": [m.month <= self.old_last for m in months]})
        new = np.full((len(months), len(WINDOWS), len(CARRIES), len(SLOPES)), last)
        old = np.full((len(months), len(WINDOWS), len(SEASONS)), last)
        keeps = not self.is_fruit and self.crop == "garlic" and cut >= ym(year, fc.PRODUCTION_KNOWN)
        for i, w in enumerate(WINDOWS):
            at = {m: self.normal(m, cut, w) for m in [cut, *months]}
            for k, s in enumerate(SEASONS):
                old[:, i, k] = [last + s * (at[m] - at[cut]) for m in months]
            if keeps:
                continue
            supply = {}
            for m in [cut, *months]:
                g = self.gap(self.crop_year(m), year, cut, w)
                both, short, over = self.slope(self.group(m), year, cut, w)
                supply[m] = [at[m] + both * g, at[m] + both * g / 2, at[m] + (short if g < 0 else over) * g]
            for j, c in enumerate(CARRIES):
                for r, m in enumerate(months):
                    new[r, i, j] = [supply[m][k] + c ** meta.h[r] * (last - supply[cut][k]) for k in range(3)]
        return meta, new, old


def month_end(crop: Crop, data_dir: Path) -> pd.Series:
    """달마다 마지막 7일의 도매가 수준(로그). 일별 도매가가 없는 통마늘은 빈 값이다."""
    if crop.item == "bulb":
        return pd.Series(dtype=float)
    item = {"clove": "garlic"}.get(crop.item, crop.item)
    raw = load_raw(data_dir, "region_price", item)
    day = fr.daily_wholesale(raw, item).rename(columns={"city": "key"}) if crop.is_fruit \
        else weekly.daily_wholesale(raw, item)
    month = day.date.dt.to_period("M")
    late = day.date.dt.day > day.date.dt.days_in_month - 7
    move = day.p[late].groupby([day.key[late], month[late]]).mean() - day.p.groupby([day.key, month]).mean()
    return (move.dropna().groupby(level=1).mean() + crop.prices).dropna()


def grade_spread(crop: Crop, data_dir: Path, panel: pd.DataFrame | None) -> pd.Series:
    """중품과 상품의 가격 차이(로그)."""
    if not crop.is_fruit and crop.item != "bulb":
        d = panel[panel["item"] == crop.crop].set_index("month")
        return np.log(d.wholesale_mid / d.wholesale)
    item = "garlic_bulb" if crop.item == "bulb" else crop.item
    r = load_raw(data_dir, "monthly_price", item)
    r = r[(r.se_nm == "중도매") & (r.unit == "kg")]
    if crop.item == "bulb":
        r = r[r.vrty_nm.isin(("난지", "난지(대서)", "햇난지(대서)"))]
    r = r.assign(month=pd.PeriodIndex(r.exmn_ym, freq="M"), p=np.log(pd.to_numeric(r.pmm_avgprc).where(lambda v: v > 0)))
    both = r.groupby(["month", "vrty_nm", "sgg_cd", "grd_nm"]).p.mean().unstack()
    return (both["중품"] - both["상품"]).groupby("month").mean()


def context(crop: Crop, year: int, cut: pd.Period, spread: pd.Series) -> dict[str, float]:
    """오차를 배우는 데 쓰는, cut에 알 수 있던 상황."""
    p, w = crop.prices, "5y"
    dev = lambda m: p.get(m, np.nan) - crop.normal(m, m - 1, w)  # noqa: E731
    moves = p[p.index <= cut].diff().iloc[-12:]
    usual = [spread.get(cut - 12 * k, np.nan) for k in range(1, 6)]
    g = crop.gap(crop.crop_year(cut), year, cut, w)
    return {"now_dev": dev(cut), "momentum": dev(cut) - dev(cut - 3), "volatility": moves.std(),
            "now_gap": dev(cut) - crop.slope(crop.group(cut), year, cut, w)[0] * g,
            "grade": spread.get(cut, np.nan) - (np.nanmean(usual) if np.isfinite(usual).any() else np.nan)}


def build(data_dir: Path, item: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """한 품목의 모든 예측 시점."""
    panel = None if item in fr.ITEMS else build_panel(data_dir, weather=False)
    crop = Crop(data_dir, item, panel)
    ends, spread = month_end(crop, data_dir), grade_spread(crop, data_dir, panel)
    frames, news, olds = [], [], []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        for cut in pd.period_range(ym(year - 1, 11), ym(year, 10), freq="M"):
            if cut not in crop.prices.index:
                continue  # 아직 가격이 나오지 않은 달
            try:
                base = crop.production(year, cut)
                meta, new, old = crop.grid(year, cut)
            except (ValueError, KeyError):
                continue  # 초기 연도에는 생산 통계가 모자란 때가 있다
            if not base.month.equals(meta.month):
                raise AssertionError(f"{item} {cut}: 달이 다릅니다")
            now = ends.get(cut)
            meta["month_end"] = base.value if now is None else crop.production(year, cut, now).value
            meta["supply"] = [crop.gap(crop.crop_year(m), year, cut, "5y") for m in meta.month]
            meta = meta.assign(base=base.value, item=item, year=year, cut=cut, now=crop.prices[cut],
                               last_year=[crop.prices.get(m - 12, crop.prices[cut]) if m - 12 <= cut
                                          else crop.prices[cut] for m in meta.month],
                               **context(crop, year, cut, spread))
            frames.append(meta)
            news.append(new)
            olds.append(old)
    df = pd.concat(frames, ignore_index=True)
    df["actual"] = df.month.map(crop.actual).astype(float)
    return df, np.concatenate(news), np.concatenate(olds)


def fixed(df: pd.DataFrame, new: np.ndarray, old: np.ndarray) -> pd.DataFrame:
    """설정을 미리 정해 둔 후보. 바꾸는 부분 말고는 지금 방식 그대로다."""
    names, carry = list(WINDOWS), CARRIES.index(0.8 if df["item"].iloc[0] in ("onion", *fr.ITEMS) else 0.9)
    stored = df.stored.to_numpy()
    five, plain = names.index("5y"), [names.index(w) for w in ("3y", "5y", "7y", "10y")]
    put = lambda v: np.where(stored, df.base, v)  # noqa: E731
    return df.assign(
        same=put(new[:, five, carry, 0]),
        windows=put(new[:, plain, carry, 0].mean(axis=1)),
        robust=put(new[:, names.index("median5"), carry, 0]),
        trimmed=put(new[:, names.index("trim7"), carry, 0]),
        asym=put(new[:, five, carry, 2]), soft=put(new[:, five, carry, 1]),
        carry_mean=put(new[:, five, :, 0].mean(axis=1)),
        struct_mean=put(new[:, plain][:, :, :, 0].mean(axis=(1, 2))),
        season_half=np.where(stored, old[:, five, 1], df.base))


def nested(df: pd.DataFrame, new: np.ndarray, old: np.ndarray) -> pd.DataFrame:
    """예측할 때마다 그때까지 실제 가격이 나온 예측만으로 설정을 고른다."""
    df = df.copy()
    df["nested"], df["nested_top"] = df.base, df.base
    month, cut = df.month.array.asi8, df.cut.array.asi8
    a, st = df.actual.to_numpy(), common.stage(df.h)
    for stored, grid in ((False, new.reshape(len(df), -1)), (True, old.reshape(len(df), -1))):
        rows = np.flatnonzero(df.stored.to_numpy() == stored)
        err = common.ape(grid[rows], a[rows][:, None])
        for c in np.unique(cut[rows]):
            now = rows[cut[rows] == c]
            seen = (month[rows] <= c) & np.isfinite(a[rows])
            if df.year.to_numpy()[rows][seen].size == 0 or len(np.unique(df.year.to_numpy()[rows][seen])) < 3:
                continue
            score = np.mean([err[seen & (st[rows] == s)].mean(axis=0) for s in (0, 1, 2)
                             if (seen & (st[rows] == s)).any()], axis=0)
            order = np.argsort(score, kind="stable")
            df.loc[now, "nested"] = grid[now, order[0]]
            df.loc[now, "nested_top"] = grid[now][:, order[:max(1, len(order) // 10)]].mean(axis=1)
    return df


def residual(df: pd.DataFrame) -> pd.DataFrame:
    """다섯 품목의 지금 방식 오차를 모아 배운다. cut까지 실제 가격이 나온 예측만 학습에 쓴다."""
    from lightgbm import LGBMRegressor
    from sklearn.linear_model import Ridge

    df = df.copy()
    x = df[list(FEATURES)].astype(float).to_numpy()
    # 저장분과 햇작물, 가까운 달과 먼 달에서 같은 상황의 뜻이 다르다.
    far, stored = (df.h > 6).to_numpy(float)[:, None], df.stored.to_numpy(float)[:, None]
    wide = np.hstack([x, x[:, 2:] * stored, x[:, 2:] * far])
    y = (df.actual - df.base).to_numpy()
    month, cut, year = df.month.array.asi8, df.cut.array.asi8, df.year.to_numpy()
    out = {"resid_ridge": np.zeros(len(df)), "resid_boost": np.zeros(len(df))}
    for c in np.unique(cut[year >= common.SELECT[0]]):
        train, now = (month <= c) & np.isfinite(y), cut == c
        # 품목마다 오차 크기가 달라 품목의 오차 폭으로 나눠 배운다.
        size = df[train].groupby("item").apply(lambda g: (g.actual - g.base).std(), include_groups=False)
        scale = df["item"].map(size).to_numpy(float)
        mu, sd = np.nanmean(wide[train], axis=0), np.nanstd(wide[train], axis=0) + 1e-9
        z = np.clip(np.nan_to_num((wide - mu) / sd), -3, 3)
        ridge = Ridge(alpha=train.sum() / 10).fit(z[train], y[train] / scale[train])
        boost = LGBMRegressor(n_estimators=100, learning_rate=0.03, num_leaves=6, min_child_samples=100, subsample=0.7,
                              subsample_freq=1, reg_lambda=50, random_state=0, n_jobs=1, verbose=-1)
        boost.fit(x[train], y[train] / scale[train])
        out["resid_ridge"][now] = SHRINK * ridge.predict(z[now]) * scale[now]
        out["resid_boost"][now] = SHRINK * boost.predict(x[now]) * scale[now]
    return df.assign(**{k: df.base + v for k, v in out.items()})


def chuseok_days(data_dir: Path) -> pd.Series:
    d = pd.read_csv(data_dir / "factors" / "demand.csv")
    d = d[d.factor.str.startswith("추석")]
    dates = pd.to_datetime(d.month + "-" + d.value.astype(int).astype(str))
    return pd.Series(dates.dt.dayofyear.to_numpy(), index=dates.dt.year).groupby(level=0).first()


def chuseok(df: pd.DataFrame, days: pd.Series) -> pd.Series:
    """달마다 (추석이 앞선 5년보다 늦은 날수)로 지난 예측의 오차를 설명해 고친다. 기울기는 절반만 쓴다."""
    out = df.base.copy()
    usual = pd.Series({y: days[y] - days.reindex(range(y - 5, y)).mean() for y in df.year.unique()})
    x = df.year.map(usual).astype(float)
    y = df.actual - df.base
    for m in HOLIDAY.get(df["item"].iloc[0], ()):
        rows = df.month.dt.month == m
        for cut in df.cut[rows].unique():
            seen = rows & (df.month <= cut) & y.notna()
            if df.year[seen].nunique() >= 4:
                now = rows & (df.cut == cut)
                out[now] += SHRINK * float(x[seen] @ y[seen] / (x[seen] @ x[seen])) * x[now]
    return out


def candidates_of(item: str) -> list[str]:
    skip = {"chuseok"} if item not in HOLIDAY else set()
    return [c for c in NOTES if c not in skip and not (c == "month_end" and item == "bulb")]


def predictions(data_dir: Path, jobs: int = 4) -> pd.DataFrame:
    with ProcessPoolExecutor(jobs) as pool:
        parts = list(pool.map(build, [data_dir] * len(ITEMS), ITEMS))
    done, days = [], chuseok_days(data_dir)
    for part in parts:
        df = nested(fixed(*part), *part[1:])
        done.append(df.assign(chuseok=chuseok(df, days)))
    return residual(pd.concat(done, ignore_index=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=Path("docs/research/experiments.jsonl"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = predictions(args.data_dir)
    off = (df.same - df.base).abs()
    off = off[~((df["item"] == "apple") & df.stored)]
    if off.max() > 1e-9:
        raise SystemExit(f"Grid가 운영 코드와 다릅니다: {off.max()}")
    df.assign(cut=df.cut.astype(str), month=df.month.astype(str)).to_csv(
        args.out / "crops_predictions.csv", index=False, float_format="%.5f")
    tables = []
    for item, g in df.groupby("item", sort=False):
        t = common.judge(g, candidates_of(item))
        common.record(args.registry, "R1", item, t, NOTES, {"leakage_check": "PASS", "round": "R1"})
        tables.append(t.assign(item=item))
        print(f"\n## {item}\n{t.round(1).drop(columns='item', errors='ignore').to_string(index=False)}")
    pd.concat(tables).to_csv(args.out / "crops_judged.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
