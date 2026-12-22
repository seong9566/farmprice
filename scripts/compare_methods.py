"""여러 예측 방식을 같은 (예측 시점, 예측할 달) 짝으로 시험한다. 규칙은 docs/method-comparison.md.

    python scripts/compare_methods.py --data-dir data --out data/processed/comparison run rules
    python scripts/compare_methods.py --data-dir data --out data/processed/comparison run stats
    python scripts/compare_methods.py --data-dir data --out data/processed/comparison run ml
    python scripts/compare_methods.py --data-dir data --out data/processed/comparison run chronos --model <폴더>
    python scripts/compare_methods.py --data-dir data --out data/processed/comparison run tuned --model <폴더>
    python scripts/compare_methods.py --data-dir data --out data/processed/comparison run chronos3 --model <폴더>
    python scripts/compare_methods.py --data-dir data --out data/processed/comparison score

`run`은 방식 묶음마다 예측값을 저장하고, `score`가 합쳐서 채점한다. 묶음끼리는 따로 동시에 돌려도 된다.
모든 가격은 로그로 다룬다. 필요한 패키지는 `pip install -e ".[compare]"`.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import validate_algorithm as va

from farmprice.model import forecast as fc
from farmprice.model import livestock as ls
from farmprice.model.forecast import ym
from farmprice.model.panel import build_panel, load_raw

KEYS = ["item", "market", "cut", "month"]
SELECT, CONFIRM = (2017, 2021), (2022, 2026)
FIRST_CUT = pd.Period("2015-11", "M")  # 저장하는 첫 예측. 2016년은 섞는 비중을 배우는 데만 쓴다.
SERIES = [("onion", "wholesale"), ("onion", "retail"), ("garlic", "wholesale"), ("garlic", "retail"),
          ("beef", "retail"), ("pork", "retail"), ("beef", "wholesale"), ("pork", "wholesale")]
RETRAIN_MONTHS = 3
CARRIES = (0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SEASON_WEIGHTS = (0, 0.25, 0.5, 0.75, 1.0)


def pct(pred, actual):
    return (np.exp(pred - actual) - 1).abs() * 100


# ---------------------------------------------------------------- 자료와 특징

class Data:
    def __init__(self, data_dir: Path):
        self.dir = data_dir
        self.panel = build_panel(data_dir)
        self.animals = {i: va.livestock(data_dir, i) for i in ("beef", "pork")}
        self.crops = {(i, m): fc.CropModel(self.panel, i, m) for i in fc.ITEMS for m in fc.MARKETS}
        self.prices = {(i, m): self.crops[i, m].prices if i in fc.ITEMS else self.animals[i][m]
                       for i, m in SERIES}
        self.events = pd.read_csv(data_dir / "events" / "events.csv")
        self.late = {i: self._late(i) for i in ("onion", "garlic", "beef", "pork")}
        self.solar = {i: self._field(i) for i in fc.ITEMS}
        self.frozen = {i: self._frozen(i) for i in ("beef", "pork")}

    def _late(self, item: str) -> pd.Series:
        """소매가의 21일 이후 평균이 그달 평균보다 얼마나 높은지(로그)."""
        r = load_raw(self.dir, "retail_price", item)
        r = r[r.se_nm == "소매"].assign(p=va.number(r.exmn_dd_prc) / va.number(r.unit_sz))
        r = r[r.p > 0]
        day = np.log(r.p).groupby([r.vrty_nm, r.grd_nm, r.sgg_cd, r.exmn_ymd]).mean().reset_index()
        day["m"], day["late"] = day.exmn_ymd.str[:6], day.exmn_ymd.str[6:].astype(int) >= 21
        by = ["vrty_nm", "grd_nm", "sgg_cd", "m"]
        gap = day[day.late].groupby(by).p.mean() - day.groupby(by).p.mean()
        out = gap.groupby("m").mean()
        return out.set_axis(pd.PeriodIndex(out.index, freq="M"))

    def _field(self, item: str) -> pd.DataFrame:
        """농업기상 관측의 일사량과 토양수분 월평균(2015~2024년)."""
        r = load_raw(self.dir, "agri_weather", item)
        m = pd.PeriodIndex(r.date.str[:7], freq="M")
        return pd.DataFrame({"solar": va.number(r.srqty), "soil": va.number(r.soil_Wt)}).groupby(m).mean()

    def _frozen(self, item: str) -> pd.Series:
        r = load_raw(self.dir, "ekape_stock", item)
        m = pd.PeriodIndex(r.standYm.str.replace("년", "-").str.replace("월", ""), freq="M")
        return np.log(va.number(r.totStock)).set_axis(m).groupby(level=0).mean()


def vs_past(s: pd.Series, cut: pd.Period, years: int = 5) -> float:
    past = [s.get(cut - 12 * k, np.nan) for k in range(1, years + 1)]
    return s.get(cut, np.nan) - (np.nanmean(past) if np.isfinite(past).any() else np.nan)


def pairs(data: Data, item: str, market: str) -> pd.DataFrame:
    """지금 방식이 값을 내는 모든 (cut, month) 짝. 학습에 쓰도록 채점 기간 앞쪽도 만든다."""
    prices, rows = data.prices[item, market], []
    for cut in prices.index:
        if item in fc.ITEMS:
            year = cut.year + (cut.month >= 11)
            try:
                df = data.crops[item, market].predict(year, cut)
            except (ValueError, KeyError):
                continue
            df = df[df.month > cut].rename(columns={"log_price": "design"})
            df = df[["month", "h", "season", "design", "supply_only", "now_gap"]]
        else:
            if cut < prices.index[0] + 35:
                continue
            s = ls.seasonal(prices[prices.index <= cut])
            df = pd.DataFrame({"h": range(1, 13)})
            df["month"] = [cut + h for h in df.h]
            df["season"] = "all"
            df["season_move"] = [s[m.month] - s[cut.month] for m in df.month]
            df["design"] = prices[cut] + ls.SEASON_WEIGHT[item] * df.season_move
        rows.append(df.assign(cut=cut))
    df = pd.concat(rows, ignore_index=True)
    return df.assign(item=item, market=market, actual=df.month.map(prices).astype(float),
                     year=df.month.dt.year)


GROUPS = ("price", "supply", "imports", "weather", "daily", "cross", "herd", "events")


def features(data: Data, item: str, market: str, df: pd.DataFrame) -> dict[str, list[str]]:
    """df에 특징 열을 더하고 묶음별 열 이름을 돌려준다. 발표가 늦은 자료는 그만큼 늦춰 쓴다."""
    prices = data.prices[item, market]
    crop = item in fc.ITEMS
    other_market = data.prices[item, "retail" if market == "wholesale" else "wholesale"]
    partner = {"onion": "garlic", "garlic": "onion", "beef": "pork", "pork": "beef"}[item]
    cross = data.prices[partner, "retail"]
    if crop:
        p = data.panel[data.panel["item"] == item].set_index("month")
        volume = np.log(p[[c for c in p if c.startswith("import_") and c.endswith("_t")]].sum(axis=1)
                        .rolling(3).sum() + 50)
        unit = np.log(p.import_fresh_usd_kg.ffill().rolling(3).mean())
        krei = fc.krei_december().query("item == @item").set_index("target_year")
        kr = pd.read_csv(data.dir / "events" / "krei_outlook.csv").query("item == @item and metric == 'stock'")
        kr = kr[kr.report_date.str.endswith("-12")].drop_duplicates("crop_year").set_index("crop_year")
    else:
        a = data.animals[item]
        volume, unit = a["volume"].rolling(3).mean(), a["unit"].rolling(3).mean()
        kr = pd.read_csv(data.dir / "events" / "krei_livestock_outlook.csv").query(
            "item == @item and metric == 'wholesale_price'").drop_duplicates("target_year").set_index("target_year")
    ev = data.events[data.events["item"].str.contains(item)]
    ev = pd.PeriodIndex(ev.date.str[:7].where(ev.date.str.len() >= 7, ev.date.str[:4] + "-12"), freq="M")

    by_cut = {}
    for cut in df.cut.unique():
        known = prices[prices.index <= cut]
        x = {f"price_chg{k}": known.iloc[-1] - known.get(cut - k, np.nan) for k in (1, 3, 6, 12)}
        x["price_level"] = known.iloc[-1] - known.iloc[-60:].mean()
        x["price_vol"] = known.diff().iloc[-12:].std()
        x["price_now_vs_5y"] = known.iloc[-1] - fc._normal_price(known, cut)
        x["imports_volume"] = vs_past(volume, cut - 1)
        x["imports_unit"] = vs_past(unit, cut - 1)
        x["imports_volume_yoy"] = volume.get(cut - 1, np.nan) - volume.get(cut - 13, np.nan)
        x["daily_late"] = data.late[item].get(cut, np.nan)
        x["cross_market_gap"] = vs_past(other_market - prices, cut)
        x["cross_partner_chg3"] = cross.get(cut, np.nan) - cross.get(cut - 3, np.nan)
        x["cross_partner_vs_5y"] = vs_past(cross, cut)
        x["events_6m"] = int(((ev <= cut) & (ev > cut - 6)).sum())
        x["events_24m"] = int(((ev <= cut) & (ev > cut - 24)).sum())
        if crop:
            year = cut.year + (cut.month >= 11)
            for c in ("temp_avg_c", "rain_mm", "sunshine_h"):
                x[f"weather_{c}"] = vs_past(p[c].rolling(3).mean(), cut)
            for c in data.solar[item]:
                x[f"weather_{c}"] = vs_past(data.solar[item][c].rolling(3).mean(), cut, 3)
            mid = np.log(p[f"{market}_mid"] / p[market])
            x["cross_mid_grade"] = vs_past(mid, cut)
            now = krei.loc[year] if year in krei.index else {}
            x["supply_area_yoy"] = now.get("area_yoy_pct", np.nan)
            x["supply_stock_yoy"] = now.get("stock_yoy_pct", np.nan)
            x["supply_stock_vs_avg"] = kr.vs_avg_pct.get(year - 1, np.nan)
        else:
            for key in ("head", "farms"):
                q = a[key][a[key].index <= cut - 2]
                for years in (1, 2):
                    x[f"herd_{key}_{years}y"] = (q.iloc[-1] - a[key].get(q.index[-1] - 12 * years, np.nan)
                                                if len(q) else np.nan)
            f = data.frozen[item]
            x["herd_frozen_yoy"] = f.get(cut - 2, np.nan) - f.get(cut - 14, np.nan)
            x["herd_krei_price_yoy"] = kr.yoy_pct.get(cut.year, np.nan) if len(kr) else np.nan
        by_cut[cut] = x
    x = pd.DataFrame.from_dict(by_cut, orient="index")
    df[x.columns] = x.loc[df.cut].to_numpy()
    last = df.cut.map(prices).astype(float)
    df["price_h"] = df.h
    df["price_sin"], df["price_cos"] = (f(2 * np.pi * df.month.dt.month / 12) for f in (np.sin, np.cos))
    df["price_5y_move"] = df.five_year_mean - last
    df["price_ly_move"] = df.last_year - last
    if crop:
        df["supply_move"] = df.supply_only - last
        df["supply_vs_5y"] = df.supply_only - df.five_year_mean
    else:
        df["price_season_move"] = df.season_move
    cols = [c for c in df if c.split("_")[0] in GROUPS and c not in ("supply_only",)]
    return {g: [c for c in cols if c.split("_")[0] == g] for g in GROUPS}


def add_simple(data: Data, item: str, market: str, df: pd.DataFrame) -> pd.DataFrame:
    prices = data.prices[item, market]
    df["current"] = df.cut.map(prices).astype(float)

    def known_at(m, cut):
        while m > cut:
            m -= 12
        return prices.get(m, np.nan)

    df["last_year"] = [known_at(m - 12, c) for m, c in zip(df.month, df.cut)]
    df["five_year_mean"] = [fc._normal_price(prices[prices.index <= c], m) for m, c in zip(df.month, df.cut)]
    return df


# ---------------------------------------------------------------- 규칙과 단순 계산

def best_on_selection(df: pd.DataFrame, choices: dict) -> object:
    use = df.year.between(*SELECT) & df.actual.notna()
    return min(choices, key=lambda k: pct(choices[k][use], df.actual[use]).mean())


def run_rules(data: Data, args) -> pd.DataFrame:
    out = []
    for item, market in SERIES:
        df = add_simple(data, item, market, pairs(data, item, market))
        prices = data.prices[item, market]
        seasons = {c: ls.seasonal(prices[prices.index <= c]) for c in df.cut.unique()}
        move = np.array([seasons[c].get(m.month, np.nan) - seasons[c].get(c.month, np.nan)
                         for m, c in zip(df.month, df.cut)])
        df["season_full"], df["season_half"] = df.current + move, df.current + move / 2
        year_ago = np.array([prices.get(c - 12, np.nan) for c in df.cut])
        df["last_year_trend"] = df.last_year + df.current - year_ago
        df["mean_now_5y"] = (df.current + df.five_year_mean) / 2
        df["design_late"] = df.design + df.cut.map(data.late[item]).fillna(0).to_numpy()
        if item in fc.ITEMS:
            df["supply_calc"] = df.supply_only  # 생산량 계산만
            parts, picked = [], {}
            harvested = df.cut.dt.month.between(fc.PRODUCTION_KNOWN, 10)
            for key, part in df.groupby([df.season, harvested]):
                picks = {c: part.supply_only + c ** part.h * part.now_gap for c in CARRIES}
                best = best_on_selection(part, picks)
                picked[key] = best
                parts.append(picks[best])
            df["design_2021"] = pd.concat(parts)
            # 처음 만든 모델: 전년 12월에 한 번 계산하고 그대로 둔다.
            first = df[df.cut.dt.month == 11].set_index("month")
            first = first.supply_only.where(first.season != "old", first.current)
            df["first_model"] = df.month.map(first[~first.index.duplicated()])
        else:
            picks = {w: df.current + w * move for w in SEASON_WEIGHTS}
            picked = best_on_selection(df, picks)
            df["design_2021"] = picks[picked]
        print(item, market, "2021년까지로 다시 고른 계수:", picked, flush=True)
        df["design_factor"] = with_factor(data, item, df)
        out.append(df)
    keep = ["h", "season", "year", "actual", "current", "last_year", "five_year_mean", "season_full", "season_half",
            "last_year_trend", "mean_now_5y", "supply_calc", "first_model", "design", "design_2021", "design_late",
            "design_factor"]
    out = pd.concat(out, ignore_index=True)
    return out[[c for c in KEYS + keep if c in out]]


def with_factor(data: Data, item: str, df: pd.DataFrame) -> pd.Series:
    """앞선 시험을 통과한 요인만 더한다: 돼지 수입량(6개월 이상), 마늘 수입단가(4·5월 가격까지 아는 예측)."""
    out = df.design.copy()
    if item == "pork":
        v = data.animals["pork"]["volume"]
        x = {c: v[c - 12:c - 1].mean() - v[c - 24:c - 13].mean() for c in df.cut.unique()}
        use = df.h >= 6
    elif item == "garlic":
        p = data.panel[data.panel["item"] == item].set_index("month")
        unit = np.log(p.import_fresh_usd_kg.ffill().rolling(3).mean())
        x = {c: vs_past(unit, c - 1) for c in df.cut.unique()}
        use = df.cut.dt.month.isin([4, 5])
    else:
        return out
    d = df[use].assign(x=df.cut.map(x)).dropna(subset=["x", "actual"])
    target = df[use].assign(x=df.cut.map(x)).dropna(subset=["x"])
    for (cut, h), test in target.groupby(["cut", "h"]):
        train = d[(d.month <= cut) & (d.h == h)]
        if train.year.nunique() >= va.FACTOR_MIN_YEARS:
            shrink = 24 if item == "pork" else 4
            out[test.index] = va.corrected(train, test, "x", "design", shrink)
    return out


# ---------------------------------------------------------------- 통계 모형

def stats_one(series: pd.Series, item: str, market: str, cut: pd.Period, steps: int) -> pd.DataFrame:
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    from statsmodels.tsa.forecasting.theta import ThetaModel
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    warnings.filterwarnings("ignore")
    y = series[series.index <= cut].asfreq("M").interpolate()
    ets = ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=12)
    theta = ThetaModel(y, period=12, deseasonalize=True, method="additive")
    fits = [SARIMAX(y, order=o, seasonal_order=(0, 1, 1, 12), trend=t).fit(disp=False, maxiter=60)
            for o, t in (((1, 1, 1), "n"), ((1, 0, 0), "c"))]
    # 차분 횟수가 다른 두 모형은 AIC로 견줄 수 없어 최근 5년의 한 달 앞 오차로 고른다.
    arima = min(fits, key=lambda f: float((f.resid.iloc[-60:] ** 2).mean()))
    out = {"ets": ets.fit(disp=False).forecast(steps), "sarima": arima.forecast(steps),
           "theta": theta.fit().forecast(steps)}
    out = pd.DataFrame({k: np.asarray(v) for k, v in out.items()})
    return out.assign(item=item, market=market, cut=cut, month=[cut + h for h in range(1, steps + 1)])


def run_stats(data: Data, args) -> pd.DataFrame:
    from joblib import Parallel, delayed

    jobs = []
    for item, market in SERIES:
        s = data.prices[item, market]
        jobs += [(s, item, market, c, 13) for c in s.index[35:] if c >= FIRST_CUT]
    return pd.concat(Parallel(n_jobs=args.jobs)(delayed(stats_one)(*j) for j in jobs), ignore_index=True)


# ---------------------------------------------------------------- 기계학습

def learners() -> dict:
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    def scaled(m):
        # 학습 기간에 거의 변하지 않던 자료가 갑자기 움직이면 표준화한 값이 끝없이 커지므로 ±3에서 자른다.
        return make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                             FunctionTransformer(np.clip, kw_args={"a_min": -3, "a_max": 3}), m)

    return {
        "ridge": lambda: scaled(RidgeCV(np.logspace(1, 5, 9))),
        "forest": lambda: make_pipeline(SimpleImputer(keep_empty_features=True), RandomForestRegressor(
            200, min_samples_leaf=10, max_features=0.4, random_state=0, n_jobs=1)),
        "boost": lambda: LGBMRegressor(
            n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=30, subsample=0.7,
            subsample_freq=1, colsample_bytree=0.5, reg_lambda=10, random_state=0, n_jobs=1, verbose=-1),
        "neural": lambda: scaled(MLPRegressor(hidden_layer_sizes=(16,), alpha=10, max_iter=300, early_stopping=True, random_state=0)),
    }


def walk(df: pd.DataFrame, cols: list[str], make, base: str) -> pd.Series:
    """석 달마다, 그때까지 실제 가격이 나온 짝으로만 다시 학습하면서 base와의 차이를 예측한다."""
    out = pd.Series(np.nan, df.index)
    cuts = pd.period_range(FIRST_CUT, df.cut.max(), freq="M")
    for i in range(0, len(cuts), RETRAIN_MONTHS):
        train = df[(df.month <= cuts[i]) & df.actual.notna() & df[base].notna()]
        test = df[df.cut.isin(cuts[i:i + RETRAIN_MONTHS]) & df[base].notna()]
        if len(train) < 100 or test.empty:
            continue
        model = make().fit(train[cols].to_numpy(float), (train.actual - train[base]).to_numpy(float))
        out[test.index] = test[base] + model.predict(test[cols].to_numpy(float))
    return out


def run_ml(data: Data, args) -> pd.DataFrame:
    from joblib import Parallel, delayed

    warnings.filterwarnings("ignore")
    frames, jobs, make = [], [], learners()
    for item, market in SERIES:
        df = add_simple(data, item, market, pairs(data, item, market))
        groups = features(data, item, market, df)
        every = [c for g in GROUPS for c in groups[g]]
        frames.append((df, groups))
        for name in make:
            jobs.append((len(frames) - 1, f"{name}_price", groups["price"], name, "current"))
            jobs.append((len(frames) - 1, f"{name}_all", every, name, "current"))
        jobs += [(len(frames) - 1, f"fix_{name}", every, name, "design") for name in ("ridge", "boost")]
        for g in GROUPS[1:]:
            if groups[g]:
                jobs += [(len(frames) - 1, f"{name}+{g}", groups["price"] + groups[g], name, "current")
                         for name in ("ridge", "boost")]
    done = Parallel(n_jobs=args.jobs)(
        delayed(walk)(frames[i][0], cols, make[name], base) for i, _, cols, name, base in jobs)
    for (i, label, *_), pred in zip(jobs, done):
        frames[i][0][label] = pred
    # 네 품목을 한 모델로 함께 학습
    pooled = pd.concat([f for f, _ in frames], ignore_index=True)
    pooled["price_item"] = pooled.groupby(["item", "market"]).ngroup()
    cols = [c for c in pooled if c.split("_")[0] in GROUPS and c != "supply_only" and "+" not in c]
    pooled["boost_together"] = walk(pooled, cols, make["boost"], "current")
    labels = list(dict.fromkeys(j[1] for j in jobs)) + ["boost_together"]
    pooled = pooled[pooled.cut >= FIRST_CUT]
    return pooled[KEYS + labels]


# ---------------------------------------------------------------- 시계열 AI

def chronos_covariates(data: Data, item: str, market: str, cut: pd.Period, steps: int) -> tuple[dict, dict]:
    index = data.prices[item, market].index
    index = index[index <= cut]
    ahead = pd.period_range(cut + 1, periods=steps, freq="M")

    def past(s):
        return s.reindex(index).to_numpy(np.float32)

    other = data.prices[item, "retail" if market == "wholesale" else "wholesale"]
    partner = {"onion": "garlic", "garlic": "onion", "beef": "pork", "pork": "beef"}[item]
    p = {"other_market": past(other), "partner": past(data.prices[partner, "retail"])}
    f = {}
    for name, fn in (("sin", np.sin), ("cos", np.cos)):
        p[name] = fn(2 * np.pi * index.month / 12).to_numpy(np.float32)
        f[name] = fn(2 * np.pi * ahead.month / 12).to_numpy(np.float32)
    if item in fc.ITEMS:
        d = data.panel[data.panel["item"] == item].set_index("month")
        volume = np.log(d[[c for c in d if c.startswith("import_") and c.endswith("_t")]].sum(axis=1) + 50)
        p |= {"import": past(volume.shift(1)), "temp": past(d.temp_avg_c), "rain": past(d.rain_mm)}
        supply = data.crops[item, market].supply

        def gap(m):
            """그 달에 팔리는 작물의 생산량이 평균과 다른 정도. 발표 전이면 예상치."""
            crop = m.year - (m.month <= fc.OLD_LAST[item])
            try:
                return supply.actual_gap(crop) if cut >= ym(crop, fc.PRODUCTION_KNOWN) else supply.expected_gap(crop)
            except (ValueError, KeyError):
                return np.nan

        p["gap"] = np.array([gap(m) for m in index], np.float32)
        f["gap"] = np.array([gap(m) for m in ahead], np.float32)
    else:
        a = data.animals[item]
        p |= {"import": past(a["volume"].shift(1)), "unit": past(a["unit"].shift(1))}
        head = a["head"].copy()
        head.index = head.index + 2
        p["head"] = head.reindex(index, method="ffill").to_numpy(np.float32)
    return p, f


def run_chronos(data: Data, args) -> pd.DataFrame:
    import torch
    from chronos import BaseChronosPipeline

    torch.set_num_threads(args.jobs)
    pipe = BaseChronosPipeline.from_pretrained(args.model, device_map="cpu")
    steps = 13
    meta, plain, rich = [], [], []
    for item, market in SERIES:
        s = np.exp(data.prices[item, market])
        for cut in s.index[35:]:
            if cut < FIRST_CUT:
                continue
            y = s[s.index <= cut].to_numpy(np.float32)
            p, f = chronos_covariates(data, item, market, cut, steps)
            meta.append((item, market, cut))
            plain.append({"target": y})
            rich.append({"target": y, "past_covariates": p, "future_covariates": f})

    def predict(model, inputs):
        # cross_learning을 켜면 한 묶음의 다른 예측 시점(미래 가격)을 서로 본다. Chronos-3는 기본이 켜짐이라 꼭 끈다.
        done = []
        for i in range(0, len(inputs), 100):
            q, _ = model.predict_quantiles(inputs[i:i + 100], prediction_length=steps, cross_learning=False,
                                           quantile_levels=[0.1, 0.5, 0.9])
            done += [np.asarray(x)[0] for x in q]
            print(f"{args.group} {len(done)}/{len(inputs)}", flush=True)
        return np.log(np.stack(done))

    if args.group != "tuned":
        # 농산물과 축산은 함께 넣는 자료가 달라 따로 예측한다.
        parts = [[x for m, x in zip(meta, rich) if (m[0] in fc.ITEMS) == crop] for crop in (True, False)]
        rich_parts = [predict(pipe, p) for p in parts if p]
        result = {args.group: predict(pipe, plain), f"{args.group}_all": np.concatenate(rich_parts)}
    else:
        tuned = np.full((len(meta), steps, 3), np.nan)
        for year in range(FIRST_CUT.year, 2027):  # 해마다 전년 말까지의 가격으로 다시 학습
            use = [i for i, m in enumerate(meta) if m[2].year == year]
            known = [np.exp(s[s.index < ym(year, 1)]).to_numpy(np.float32) for s in data.prices.values()]
            known = [{"target": y} for y in known if len(y) >= 36]
            model = pipe.fit(known, prediction_length=steps, num_steps=args.steps, learning_rate=1e-5,
                             batch_size=16, finetune_mode="lora", output_dir=args.out / f"tuned/{year}",
                             remove_printer_callback=True, report_to="none")
            tuned[use] = predict(model, [plain[i] for i in use])
            print("추가 학습", year, flush=True)
        result = {"chronos_tuned": tuned}
    rows = []
    for i, (item, market, cut) in enumerate(meta):
        rows.append(pd.DataFrame({"item": item, "market": market, "cut": cut,
                                  "month": [cut + h for h in range(1, steps + 1)]}
                                 | {k: v[i][:, 1] for k, v in result.items()}
                                 | {f"{k}_{b}": v[i][:, j] for k, v in result.items() for b, j in (("low", 0), ("high", 2))}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- 섞기와 채점

MEMBERS = ["design", "ets", "sarima", "theta", "ridge_all", "forest_all", "boost_all", "chronos"]


def add_blends(df: pd.DataFrame) -> pd.DataFrame:
    df["blend_simple"] = df[["current", "last_year", "five_year_mean"]].mean(axis=1, skipna=False)
    df["blend_stats"] = df[["ets", "sarima", "theta"]].mean(axis=1, skipna=False)
    df["blend_design_ml"] = df[["design", "boost_all"]].mean(axis=1, skipna=False)
    df["blend_design_ai"] = df[["design", "chronos"]].mean(axis=1, skipna=False)
    df["blend_design_ai3"] = df[["design", "chronos3_all"]].mean(axis=1, skipna=False)
    df["blend_mean"] = df[MEMBERS].mean(axis=1, skipna=False)
    df["blend_median"] = df[MEMBERS].median(axis=1, skipna=False)
    df["blend_weighted"] = np.nan
    for _, d in df.groupby(["item", "market"]):
        err = pd.DataFrame({m: pct(d[m], d.actual) for m in MEMBERS})
        for cut in d.cut.unique():
            past = err[d.month <= cut].dropna()
            weight = 1 / past.mean() ** 2 if len(past) >= 50 else pd.Series(1.0, MEMBERS)
            row = d.index[d.cut == cut]
            df.loc[row, "blend_weighted"] = (d.loc[row, MEMBERS] * (weight / weight.sum())).sum(axis=1, skipna=False)
    return df


def lead(h: pd.Series) -> pd.Series:
    return pd.cut(h, [0, 3, 6, 99], labels=["1~3개월", "4~6개월", "7개월 이상"]).astype(str)


def score(out: Path) -> None:
    df = pd.read_pickle(out / "rules.pkl")
    for name in ("stats", "ml", "chronos", "tuned", "chronos3"):
        df = df.merge(pd.read_pickle(out / f"{name}.pkl"), on=KEYS, how="left", validate="one_to_one")
    df = add_blends(df[(df.cut >= FIRST_CUT) & df.actual.notna()].reset_index(drop=True))
    skip = set(KEYS) | {"h", "season", "year", "actual"}
    methods = [c for c in df if c not in skip and not c.endswith(("_low", "_high"))]
    df = df[df.year >= SELECT[0]]
    long, counts = [], []
    for (item, market), d in df.groupby(["item", "market"], sort=False):
        have = [m for m in methods if d[m].notna().any()]
        full = d.dropna(subset=have)
        counts.append({"item": item, "market": market, "pairs": len(d), "scored": len(full),
                       "first": full.month.min(), "last": full.month.max()})
        e = full[have].apply(lambda s: pct(s, full.actual))
        e = pd.concat([full[["item", "market", "cut", "month", "h", "year"]], e], axis=1)
        long.append(e.melt(["item", "market", "cut", "month", "h", "year"], var_name="method", value_name="error"))
    long = pd.concat(long, ignore_index=True)
    long["lead"] = lead(long.h)
    long["period"] = np.where(long.year <= SELECT[1], "select", "confirm")
    keys = ["item", "market", "method"]
    by_lead = long.groupby([*keys, "period", "lead"], sort=False).error.mean().rename("error").reset_index()
    total = by_lead.groupby([*keys, "period"], sort=False).error.mean().unstack("period").reset_index()
    by_year = (long.groupby([*keys, "year", "lead"]).error.mean().groupby([*keys, "year"]).mean().reset_index())
    compare = against_design(by_year)
    results = {"counts": pd.DataFrame(counts), "by_lead": by_lead, "total": total, "by_year": by_year,
               "against_design": compare, "chosen": choose(total, by_year)}
    for name, t in results.items():
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.3f")
    df.to_pickle(out / "scored.pkl")
    print(results["counts"].to_string())
    print(total.pivot(index="method", columns=["item", "market"], values=["select", "confirm"]).round(1).to_string())
    print(results["chosen"].round(2).to_string())


def against_design(by_year: pd.DataFrame, base: str = "design") -> pd.DataFrame:
    """해를 통째로 다시 뽑아 지금 방식과의 오차 차이(음수면 더 좋음)가 우연으로 어디까지 움직이는지 본다."""
    rng = np.random.default_rng(0)
    rows = []
    for (item, market), d in by_year.groupby(["item", "market"], sort=False):
        t = d.pivot(index="year", columns="method", values="error")
        for method in t.columns.drop(base):
            for period, (a, b) in (("select", SELECT), ("confirm", CONFIRM), ("all", (SELECT[0], CONFIRM[1]))):
                gap = (t[method] - t[base]).loc[a:b].dropna().to_numpy()
                if len(gap) == 0:
                    continue
                means = gap[rng.integers(0, len(gap), (4000, len(gap)))].mean(axis=1)
                rows.append({"item": item, "market": market, "method": method, "period": period, "diff": gap.mean(),
                             "low90": np.quantile(means, 0.05), "high90": np.quantile(means, 0.95),
                             "better_years": int((gap < 0).sum()), "years": len(gap)})
    return pd.DataFrame(rows)


def choose(total: pd.DataFrame, by_year: pd.DataFrame) -> pd.DataFrame:
    """고르는 기간 1등을 도전자로 정하고, 확인 기간에서 바꿀 만큼 좋은지 본다."""
    rows = []
    groups = [(i, ["wholesale", "retail"]) for i in fc.ITEMS] + [
        (i, [m]) for i in ("beef", "pork") for m in ("retail", "wholesale")]
    for item, markets in groups:
        if not ((total["item"] == item) & total.market.isin(markets)).any():
            continue
        d = total[(total["item"] == item) & total.market.isin(markets)]
        s = d.groupby("method")[["select", "confirm"]].mean()
        best = s["select"].idxmin()
        y = by_year[(by_year["item"] == item) & by_year.market.isin(markets) & (by_year.year >= CONFIRM[0])]
        y = y.groupby(["method", "year"]).error.mean().unstack("method")
        wins = int((y[best] < y["design"]).sum())
        gain = s.confirm["design"] - s.confirm[best]
        rows.append({"item": item, "market": "+".join(markets), "challenger": best,
                     "select": s["select"][best], "select_design": s["select"]["design"],
                     "confirm": s.confirm[best], "confirm_design": s.confirm["design"], "better_years": wins,
                     "years": len(y), "adopt": bool(gain >= 0.3 and wins >= 4),
                     "confirm_best": s.confirm.idxmin(), "confirm_best_error": s.confirm.min()})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--series", nargs="+", metavar="ITEM:MARKET", help="예: beef:wholesale (기본: 모두)")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("group", choices=["rules", "stats", "ml", "chronos", "chronos3", "tuned"])
    run.add_argument("--model", help="Chronos-2(chronos, tuned) 또는 Chronos-3(chronos3) 폴더")
    run.add_argument("--steps", type=int, default=60, help="tuned: 해마다 추가 학습하는 횟수")
    sub.add_parser("score")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "score":
        score(args.out)
        return
    data = Data(args.data_dir)
    if args.series:
        SERIES[:] = [tuple(s.split(":")) for s in args.series]
    runner = {"rules": run_rules, "stats": run_stats, "ml": run_ml, "chronos": run_chronos,
              "chronos3": run_chronos, "tuned": run_chronos}[args.group]
    runner(data, args).to_pickle(args.out / f"{args.group}.pkl")


if __name__ == "__main__":
    main()
