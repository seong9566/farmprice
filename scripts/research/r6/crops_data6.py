"""R6-WX, R6-KREI: 기상으로 고친 생산 기대, 월보 사건, 정산정보로 만든 햇상품 비율을 채점한다.

    python scripts/research/r6/weather6.py fetch|build ...        # 먼저 weather_features.csv를 만든다
    python scripts/research/r6/crops_data6.py --data-dir data --ext <받은 폴더> --settlement <정산정보 폴더> --out out/r6      # 약 7분, 누수 검사까지 하면 12분. 검사를 빼려면 --skip-leak

주 후보 `wx_adj`, `krei_event`의 정의는 notes_E.md 0절에 채점 전에 적었다. 예측은 모두 로그 원/kg이다.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r4")]
import judge6 as J
import revision as R
import weather6 as W

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model.panel import build_panel, load_raw, yearly_supply

PRIMARY = {"onion": ("winter_tmin", "bulb_tmax", "harvest_rain"), "garlic": ("winter_tmin", "bulb_tmax", "harvest_rain"),
           "apple": ("mar_warm", "bloom_frost", "set_temp"), "pear": ("mar_warm", "bloom_frost", "set_temp")}
SERIES = {"onion": ("onion", "wholesale"), "bulb": ("garlic", fc.BULB), "clove": ("garlic", "wholesale"), "apple": ("apple", ""), "pear": ("pear", "")}
CUTS = range(4, 11)  # 이 달 가격까지 안다. 예측하는 달은 5~11월
PULL_YEARS, PULL_MONTHS, LAG = 10.0, 24.0, 6
SIMPLE_WX, SIMPLE_KREI = ("last", "normal", "last_year"), ("last", "stack")
RELEASE = 3  # 월 가격(정답)이 나오는 날. 목표 달 다음 달 3일


def known_at(goal: pd.Series) -> pd.Series:
    return (pd.PeriodIndex(goal, freq="M") + 1).to_timestamp() + pd.Timedelta(days=RELEASE - 1)


# 기상 -------------------------------------------------------------------------------------------------------

class Yield:
    """앞선 해의 단수로만 배운 단수 이탈 식."""

    def __init__(self, data_dir: Path, item: str, feature: pd.DataFrame):
        raw = load_raw(data_dir, "kosis_area", item)
        s = yearly_supply(raw[raw.TBL_ID.isin(["DT_1ET0291", "DT_1ET0292"])])
        self.crop = np.log(s.production_t / s.area_ha)
        self.y = self.crop - self.crop.shift(1).rolling(5).mean()
        f = feature[feature["item"] == item]
        self.z = f.pivot(index="crop_year", columns="feature", values="z")
        self.known = f.assign(known_at=pd.to_datetime(f.known_at)).pivot(index="crop_year", columns="feature", values="known_at")
        self.sign, self.memo = f.groupby("feature").sign.first(), {}

    def fit(self, year: int, names: list[str], first: int = 1995) -> np.ndarray:
        """전년까지의 단수. 방향이 정해진 변수는 그 방향으로만, 모르는 변수는 양쪽으로 둔다."""
        if (key := (year, first, *names)) in self.memo:
            return self.memo[key]
        z = self.z.reindex(columns=names)
        know = [y for y in z.index if first <= y < year and np.isfinite(self.y.get(y, np.nan)) and z.loc[y].notna().all()]
        if len(know) < 5:
            return np.zeros(len(names))
        x, y = z.loc[know].to_numpy(), self.y.loc[know].to_numpy()
        s = self.sign.reindex(names).to_numpy(float)
        both = np.hstack([x * np.where(s == 0, 1, s), -x[:, s == 0]])  # 0 이상인 계수로 바꿔 푼다
        k = both.shape[1]
        b = nnls(np.vstack([both, np.sqrt(PULL_YEARS) * np.eye(k)]), np.append(y, np.zeros(k)))[0]
        out = b[:len(names)] * np.where(s == 0, 1, s)
        out[s == 0] -= b[len(names):]
        self.memo[key] = out
        return out

    def effect(self, year: int, on: pd.Timestamp, names: tuple[str, ...], after: pd.Timestamp | None = None) -> float:
        """on까지 끝난 단계만으로 본 그해 단수의 이탈(로그). after가 있으면 그 뒤에 끝난 단계만."""
        if year not in self.z.index:
            return 0.0
        ok = [n for n in names if n in self.z and self.known.loc[year, n] <= on and np.isfinite(self.z.loc[year, n])]
        if not ok:
            return 0.0
        part = self.z.loc[year, ok].to_numpy() * self.fit(year, ok)
        return float(part[[after is None or self.known.loc[year, n] > after for n in ok]].sum())


class WeatherFruit(fr.Fruit):
    """7월호 월보 전망이 나오기 전의 생산 기대에만 기상 효과를 곱한다."""

    shift, late = 0.0, 0.0

    def production(self, year: int, cut: pd.Period) -> float:
        value, now = super().production(year, cut), cut + 1
        if year != self.target or now >= fc.ym(year + 1, 1):
            return value
        return value * np.exp(self.shift if now < fc.ym(year, 7) else self.late)


def krei_gap(reports: pd.DataFrame, m: fc.CropModel, item: str, year: int, cut: pd.Period) -> tuple[float, pd.Timestamp] | None:
    """월보 생산 전망의 평년 이탈과 그 월보가 나온 날. 양파는 조생종과 중만생종이 다 나온 뒤에만."""
    on = (cut + 1).to_timestamp() + pd.Timedelta(days=RELEASE - 1)
    reports = reports[pd.to_datetime(reports.published_at) <= on]  # 4차 기본값은 5일까지다. 여기서는 예측하는 3일까지 나온 것만 쓴다
    got = R.production(reports, m.supply, item, year, cut)
    if got is None:
        return None
    kinds = ("onion_early", "onion_main", "onion_total") if item == "onion" else ("garlic",)
    days = [k.published_at for x in kinds if (k := R.known(reports, x, year, cut)) is not None]
    return got[0] - m.supply._normal(m.supply.production, year), pd.Timestamp(max(days))


def crop_price(model: fc.CropModel, year: int, cut: pd.Period, gap: float | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    p = model.predict(year, cut, gap=gap)
    return p, fc.keep_near(p, p.log_price, p.log_current.iloc[0]).to_numpy()


def weather_rows(data_dir: Path, feature: pd.DataFrame, sets: dict[str, dict[str, tuple[str, ...]]], reports: pd.DataFrame, years: range = range(2013, 2027)) -> pd.DataFrame:
    """해 × 예측 달 × 목표 달. sets는 방법 이름 → 품목 → 쓰는 변수."""
    panel, out, made = build_panel(data_dir, weather=False), [], {i: Yield(data_dir, i, feature) for i in PRIMARY}
    for name, (item, market) in SERIES.items():
        crop = item in ("onion", "garlic")
        yields, all_ = made[item], tuple(n for n, *_ in W.STAGES[item])
        if crop:
            model = fc.CropModel(panel, item, market)
        else:
            model = WeatherFruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
            model.settled, method = True, fr.METHOD[item]
        for year in years:
            model.target = year
            for month in CUTS:
                cut = fc.ym(year, month)
                on = (cut + 1).to_timestamp() + pd.Timedelta(days=RELEASE - 1)
                if cut not in model.prices.index:
                    continue
                effect = {k: yields.effect(year, on, v[item]) for k, v in sets.items()}
                row: dict = {}
                try:
                    if crop:
                        price = partial(crop_price, model, year, cut)
                        p, row["oper"] = price()
                        early = month < fc.PRODUCTION_KNOWN
                        expected = model.supply.expected_gap(year) if early else 0.0
                        for k, e in effect.items():
                            row[k] = price(expected + e)[1] if early else row["oper"]
                        got = krei_gap(reports, model, item, year, cut) if early else None
                        row["krei_prod"] = price(got[0])[1] if got else row["oper"]
                        row["wx_krei"] = price(got[0] + yields.effect(year, on, PRIMARY[item], got[1]))[1] if got else row["wx_adj"]
                        row["ORACLE_DIAGNOSTIC"] = price(model.supply.actual_gap(year))[1] if year in model.supply.production else np.full(len(p), np.nan)
                        last, stored = p.log_current, p.season.eq("old").to_numpy()
                        has = got is not None
                    else:
                        model.shift = model.late = 0.0
                        p = model.predict(year, cut, (method, "current"))
                        row["oper"] = p[method].to_numpy()
                        early = month + 1 < 7
                        for k, e in effect.items():
                            model.shift = e
                            row[k] = model.predict(year, cut, (method,))[method].to_numpy() if early else row["oper"]
                        model.shift = effect["wx_adj"]
                        has = not early and np.isfinite(model.supply.loc[year, [f"est_{m}_kt" for m in range(7, month + 2)]].astype(float)).any()
                        # 월보가 나온 뒤에는 '실제 ÷ 월보'의 남은 차이를 기상으로 배운다
                        model.late = left_over(model, yields, year, on, all_, month + 1) if has else 0.0
                        row["wx_krei"] = model.predict(year, cut, (method,))[method].to_numpy()
                        row["krei_prod"] = row["oper"]
                        now = model.supply.production_kt.get(year, np.nan)
                        model.shift = model.late = np.log(now / fr.Fruit.production(model, year, cut)) if np.isfinite(now) else np.nan
                        row["ORACLE_DIAGNOSTIC"] = model.predict(year, cut, (method,))[method].to_numpy()
                        model.shift = model.late = 0.0
                        last, stored = p.current, p.stored.to_numpy()
                except (ValueError, KeyError):
                    continue
                active = early and np.logical_not(stored)
                out.append(pd.DataFrame({"item": name, "month": str(cut + 1), "cut": str(cut), "goal": p.month.astype(str), "last": last, "stored": stored, "active": active, "has_report": has,
                                         "wx_effect": effect["wx_adj"], **row}))
    d = pd.concat(out, ignore_index=True)
    d = d[d.goal.str[:4] == d.month.str[:4]]
    return d.assign(known_at=known_at(d.goal), on=pd.to_datetime(d.month + "-01") + pd.Timedelta(days=RELEASE - 1))


def left_over(model: WeatherFruit, yields: Yield, year: int, on: pd.Timestamp, names: tuple[str, ...], month: int) -> float:
    """과일: log(실제 생산 ÷ 같은 달까지 나온 월보 전망)을 그때까지 끝난 여름 단계로 설명한다. 앞선 해가 다섯보다 적으면 0."""
    ok = [n for n in names if n in ("swell_rain", "hot_days", "harvest_rain") and n in yields.z and yields.known.loc[year, n] <= on and np.isfinite(yields.z.loc[year, n])]
    s = model.supply
    est = s[[f"est_{m}_kt" for m in range(7, month + 1)]].astype(float).ffill(axis=1).iloc[:, -1]
    y = np.log(s.production_kt / est).dropna()
    y = y[y.index < year]
    x = yields.z.reindex(y.index)[ok].dropna()
    if not ok or len(x) < 5:
        return 0.0
    a, b = -x.to_numpy(), y.loc[x.index].to_numpy()  # 셋 다 많을수록 생산이 준다
    c = nnls(np.vstack([a, np.sqrt(PULL_YEARS) * np.eye(len(ok))]), np.append(b, np.zeros(len(ok))))[0]
    return float(-yields.z.loc[year, ok].to_numpy() @ c)


def attach(d: pd.DataFrame, r4: Path) -> pd.DataFrame:
    """정답, 평년, 지난해를 붙이고 운영 식을 다시 계산한 값이 4차 복원과 같은지 본다."""
    b = pd.read_parquet(r4 / "base_monthly.parquet")
    b = b.rename(columns={"series": "item", "month": "goal", "oper": "oper_r4"})[["item", "cut", "goal", "oper_r4", "normal", "last_year", "actual"]]
    d = d.merge(b, on=["item", "cut", "goal"], how="left")
    gap = (d.oper - d.oper_r4).abs().max()
    if not gap < 1e-9:
        raise ValueError(f"운영 복원이 4차와 다릅니다: {gap}")
    return d.drop(columns="oper_r4")


def yield_skill(data_dir: Path, feature: pd.DataFrame) -> pd.DataFrame:
    """변수마다 단수 이탈과의 상관(모든 해)과, 앞선 해로만 배운 예측이 '5년 평균 그대로'보다 나은지(2010년부터)."""
    rows = []
    for item, primary in PRIMARY.items():
        q = Yield(data_dir, item, feature)
        names = list(q.z)
        groups = {n: (n,) for n in names} | {"주 후보 셋": primary, "모든 단계(1995~)": tuple(n for n in names if n not in ("bulb_sun", "swell_sun", "orchard_frost"))}
        for label, use in groups.items():
            use = list(use)
            years = [y for y in q.z.index if y >= 2010 and np.isfinite(q.y.get(y, np.nan)) and q.z.loc[y, use].notna().all()]
            p = np.array([q.z.loc[y, use].to_numpy() @ q.fit(y, use) for y in years])
            a = q.y.loc[years].to_numpy()
            both = pd.concat([q.z[use[0]], q.y], axis=1).dropna()
            one = len(use) == 1
            loo = [both.drop(y).corr().iloc[0, 1] for y in both.index] if one and len(both) > 5 else [np.nan]
            rows.append({"item": item, "feature": label, "sign": q.sign.get(use[0], np.nan) if one else np.nan, "n_corr": len(both) if one else np.nan,
                         "corr": both.corr().iloc[0, 1] if one else np.nan, "corr_min": min(loo), "corr_max": max(loo),
                         "n_test": len(years), "mae_5y_mean": np.abs(a).mean() * 100, "mae_weather": np.abs(a - p).mean() * 100,
                         "better_years": int((np.abs(a - p) < np.abs(a)).sum()), "moved_years": int((np.abs(p) > 0.002).sum())})
    return pd.DataFrame(rows).assign(gain_pp=lambda d: d.mae_5y_mean - d.mae_weather)


# 월보 사건 --------------------------------------------------------------------------------------------------

def sign_of(v: float, cut: float) -> int:
    return 0 if not np.isfinite(v) or abs(v) < cut else int(np.sign(v))


def events(data_dir: Path) -> pd.DataFrame:
    """발표일 × 품목 × 종류. direction은 공급이 늘면 +1, 줄면 −1(가격 말은 오르면 +1)."""
    k = pd.read_csv(data_dir / "processed/research-r2/krei_reports.csv")
    rows = []
    def add(day, item, kind, size, cut, text, page=np.nan, period="", source="krei_reports.csv"):
        if np.isfinite(size):
            rows.append({"published_at": str(day)[:10], "known_at": str((pd.Timestamp(day) + pd.Timedelta(days=1)).date()), "item": item, "kind": kind, "period": period,
                         "size": size, "direction": sign_of(size, cut), "source": source, "page": page, "text": text})
    for r in k.itertuples():
        add(r.published_at, r.item, "stock", r.stock_yoy, 5, r.stock_text, r.stock_page, "전년비 %")
        add(r.published_at, r.item, "ship_now", r.ship_now, 5, r.ship_text, r.ship_page, r.target_month)
        add(r.published_at, r.item, "ship_later", r.ship_later, 5, r.ship_text, r.ship_page, r.target_month + " 다음 달 이후")
        add(r.published_at, r.item, "price_word", r.price_trend, 0.25, r.trend_text, np.nan, r.target_month)
    panel = build_panel(data_dir, weather=False)
    q = pd.read_csv(data_dir / "processed/research-r4/krei_production_forecasts.csv").sort_values("published_at")
    for item in ("onion", "garlic"):
        supply = fc.Supply.from_panel(panel, item)
        kinds = ("onion_early", "onion_main", "onion_total") if item == "onion" else ("garlic",)
        for day in sorted(q[q.kind.isin(kinds)].published_at.unique()):
            year = int(day[:4])
            g = q[q.kind.isin(kinds) & (q.crop_year == year) & (q.published_at <= day)].groupby("kind").last()
            whole = "onion_total" in g.index and ("onion_main" not in g.index or g.loc["onion_total", "published_at"] >= g.loc["onion_main", "published_at"])
            if item == "onion" and not whole and not {"onion_early", "onion_main"} <= set(g.index):
                continue
            ton = g.production_t["onion_total"] if whole else g.production_t[[x for x in g.index if x != "onion_total"]].sum()
            try:
                expected = np.exp(supply.expected_gap(year) + supply._normal(supply.production, year))
            except (ValueError, KeyError):
                continue
            add(day, item, "production", (ton / expected - 1) * 100, 3, f"월보 {ton:,.0f}톤, 면적 전망 × 5년 단수 {expected:,.0f}톤", period=f"{year}년산", source="krei_production_forecasts.csv")
    reports = k[k["item"].isin(fr.ITEMS)].assign(d=lambda x: pd.to_datetime(x.published_at))
    for item in fr.ITEMS:
        s = fr.load_supply(data_dir, item)
        for year in s.index:
            past = s.loc[year - 5:year - 1]
            before = s.planned_area_ha.get(year, np.nan) * (past.production_kt / past.area_ha).mean()
            for month in range(7, 13):
                now = s.loc[year].get(f"est_{month}_kt", np.nan)
                if not np.isfinite(now):
                    continue
                # 그 달 관측을 실은 호의 발표일(월말에 나오기도 한다)
                day = reports[(reports["item"] == item) & (reports.target_month == f"{year}-{month:02d}")].published_at
                if len(day):
                    add(day.iloc[0], item, "production", (now / before - 1) * 100, 2, f"{month}월호 {now}천톤, 직전 전망 {before:.1f}천톤", period=f"{year}년산", source="fruit_supply.csv")
                before = now
    pol = pd.read_csv(data_dir / "events/events.csv")
    way = {"stock_purchase": -1, "market_isolation": -1, "stock_release": 1, "stock_release_plan": 1, "tariff_quota": 1, "import": 1, "subsidy": -1}
    for r in pol[pol.domain.eq("crop")].itertuples():
        for item in str(r.item).split(";"):
            if len(str(r.date)) == 10:  # 날짜를 모르면(달만 적힘) 발표일을 알 수 없어 뺀다
                rows.append({"published_at": r.date, "known_at": str((pd.Timestamp(r.date) + pd.Timedelta(days=1)).date()), "item": item, "kind": "policy", "period": r.type, "size": r.magnitude,
                             "direction": way.get(r.type, 0), "source": "events.csv", "page": np.nan, "text": r.note})
    return pd.DataFrame(rows).drop_duplicates(["published_at", "item", "kind", "period", "size"]).sort_values(["item", "published_at", "kind"], ignore_index=True)


def active_events(d: pd.DataFrame, e: pd.DataFrame, hold: int = 45) -> pd.DataFrame:
    """예측일마다 그날 유효한 사건. 발표 다음 날부터 다음 호까지, 길어도 45일."""
    e = e.assign(at=pd.to_datetime(e.published_at), known=pd.to_datetime(e.known_at))
    out = pd.DataFrame(0.0, index=d.index, columns=["stock", "ship", "prod", "word", "policy", "stock_size", "ship_size", "prod_size"])
    out["report"] = pd.NaT
    for item, g in d.groupby("item"):
        x = e[(e["item"] == item) & (e.kind != "policy")]
        policy = e[(e["item"] == item) & (e.kind == "policy")]
        for i, on, goal in zip(g.index, pd.to_datetime(g.date), g.goal):
            seen = x[x.known <= on]
            if len(seen) and (on - seen["at"].max()).days <= hold:
                now = seen[seen["at"] == seen["at"].max()].set_index("kind")
                out.loc[i, "report"] = seen["at"].max()
                target = str(now.period.get("ship_now", ""))[:7] or str(now.period.get("ship_later", ""))[:7]
                for kind, to in (("stock", "stock"), ("ship_now" if target == goal else "ship_later", "ship"), ("production", "prod"), ("price_word", "word")):
                    if kind in now.index:
                        out.loc[i, to] = now.loc[kind, "direction"]
                        if f"{to}_size" in out:
                            out.loc[i, f"{to}_size"] = np.clip(now.loc[kind, "size"] / 10, -3, 3)
            p = policy[(policy.known <= on) & (on - policy["at"] <= pd.Timedelta(days=60))]
            out.loc[i, "policy"] = np.sign(p.direction.sum())
    return out


def learn(d: pd.DataFrame, x: np.ndarray, base: str) -> np.ndarray:
    """기준일마다 정답이 공개된 앞선 예측만으로 배운 릿지. 목표 달마다 무게 1, 0 쪽으로 24달치."""
    y, on, known = (d.actual - d[base]).to_numpy(), pd.to_datetime(d.date).to_numpy(), known_at(d.goal).to_numpy()
    weight = 1 / d.groupby("goal").goal.transform("size").to_numpy()
    out, ok = np.full(len(d), np.nan), np.isfinite(y) & np.isfinite(x).all(axis=1)
    for t in np.unique(on):
        now, past = on == t, ok & (known <= t)
        a, w = x[past], weight[past]
        b = np.linalg.solve((a * w[:, None]).T @ a + PULL_MONTHS * np.eye(x.shape[1]), (a * w[:, None]).T @ y[past])
        out[now] = d[base].to_numpy()[now] + x[now] @ b
    return out


KREI_SETS = {"krei_event": ["stock", "ship", "prod"], "krei_size": ["stock_size", "ship_size", "prod_size"], "krei_trend": ["stock", "ship", "prod", "word"],
             "krei_policy": ["stock", "ship", "prod", "policy"], "no_stock": ["ship", "prod"], "no_ship": ["stock", "prod"], "no_prod": ["stock", "ship"]}


def krei_rows(r4: Path, e: pd.DataFrame, short: pd.DataFrame | None = None) -> pd.DataFrame:
    s = pd.read_parquet(r4 / "short.parquet") if short is None else short
    s = s[(s.target == "next_calendar_month") & s.refresh.astype(bool)].dropna(subset=["oper"])[["item", "date", "goal", "actual", "oper", "last", "stack", "now"]].reset_index(drop=True)
    x = active_events(s, e)
    parts = []
    for _, g in s.join(x).groupby("item", sort=False):
        for name, cols in KREI_SETS.items():
            g[name] = learn(g, g[cols].to_numpy(float), "oper")
        g["stack_event"] = learn(g, g[KREI_SETS["krei_event"]].to_numpy(float), "stack")
        parts.append(g)
    d = pd.concat(parts, ignore_index=True)
    return d.assign(month=pd.to_datetime(d.date).dt.strftime("%Y-%m"), known_at=known_at(d.goal))


# 정산정보로 만든 햇상품 비율 ---------------------------------------------------------------------------------------

def settlement(folder: Path, item: str) -> pd.DataFrame:
    """날짜마다 국산 거래량(kg)과 햇상품 몫. 앞 28일을 더한다."""
    rows = {}
    for f in sorted(folder.rglob("*.jsonl")):
        if f.parent.name != item:
            continue
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            rows[(r["SALEDATE"], r["CMPCD"], r["SMALL"], r["DANQ"], r["POJCD"], r["SIZECD"], r["LVCD"], r["SANCD"], r["TOTQTY"], r["TOTAMT"])] = (r["SALEDATE"], r["SMALLNAME"], r["SANNAME"], r["TOTQTY"])
    d = pd.DataFrame(rows.values(), columns=["date", "kind", "origin", "kg"]).assign(date=lambda x: pd.to_datetime(x.date), kg=lambda x: pd.to_numeric(x.kg, errors="coerce"))
    home = d.origin.str.contains(r"특별시|광역시|도 |도$|특별자치", regex=True, na=False)
    d = d[home & (d.kg > 0)]
    fresh = d.origin.str.contains("제주|전라남도|전남") if item == "onion" else ~d.kind.str.contains("후지|부사")
    g = pd.DataFrame({"all": d.groupby("date").kg.sum(), "fresh": d[fresh].groupby("date").kg.sum()}).fillna(0).asfreq("D", fill_value=0).rolling(28, min_periods=20).sum()
    return g.assign(share=g.fresh / g["all"])


def fresh_rows(folder: Path, krei: pd.DataFrame) -> pd.DataFrame:
    """양파 3~6월, 사과 7~10월의 다음 달 예측을 햇상품 비율의 지난해들 대비 차이로 고친다."""
    parts = []
    for item, months in (("onion", (3, 6)), ("apple", (7, 10))):
        s = settlement(folder, item).share
        g = krei[krei["item"] == item].copy()
        day = pd.DatetimeIndex(g.date)
        at = lambda k: s.reindex(day - pd.Timedelta(days=1) - pd.DateOffset(years=k)).to_numpy()  # noqa: B023
        past = np.array([at(k) for k in range(1, 6)])
        n = np.isfinite(past).sum(axis=0)
        g["fresh_gap"] = np.where(n >= 1, at(0) - np.nansum(past, axis=0) / np.maximum(n, 1), np.nan) * 5  # 20%p가 1
        g = g[day.month.isin(range(months[0], months[1] + 1))].dropna(subset=["fresh_gap"])
        for base in ("oper", "stack"):
            g[f"fresh_{base}"] = learn(g, g[["fresh_gap"]].to_numpy(), base)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def shipping_links(folder: Path, feature: pd.DataFrame, reports: pd.DataFrame) -> pd.DataFrame:
    """기상과 출하 시기·저장분의 관계. 표본이 6~14해라 상관만 적고 예측에 쓰지 않는다."""
    z = feature.pivot_table(index=["item", "crop_year"], columns="feature", values="z")
    target = {}
    for item, first, last in (("onion", 5, 6), ("apple", 9, 10), ("pear", 9, 10), ("garlic", 6, 7)):
        kg = settlement(folder, item)["all"]
        q = lambda y, a, b: sum(kg.get(pd.Timestamp(y, m, 28), np.nan) for m in range(a, b + 1))  # noqa: B023
        target[item, "수확 첫 두 달 거래 몫(출하 빠르기)"] = pd.Series({y: q(y, first, last) / q(y, first, 12) for y in range(2020, 2027)})
        target[item, "이듬해 1~4월 ÷ 수확 첫 두 달 거래(저장성)"] = pd.Series({y: q(y + 1, 1, 4) / q(y, first, last) for y in range(2020, 2026)})
    k = reports.assign(y=reports.published_at.str[:4].astype(int), m=reports.target_month.str[5:].astype(int))
    for item in fr.ITEMS:
        g = k[(k["item"] == item) & k.m.between(9, 10)]
        target[item, "월보 9·10월 출하 전년비"] = g.groupby("y").ship_now.mean()
        g = k[(k["item"] == item) & (k.m == 12)]
        target[item, "12월호 뒤 저장 출하 전년비"] = g.groupby("y").ship_later.mean()
    for item in ("onion", "garlic"):
        g = k[(k["item"] == item) & (k.m == 12)]
        target[item, "12월호 재고 전년비"] = g.groupby("y").stock_yoy.mean()
    rows = []
    for (item, what), y in target.items():
        for f in z.loc[item].columns:
            x = pd.concat([z.loc[item][f], y.rename("y")], axis=1).dropna()
            if len(x) >= 5:
                r = x[f].rank().corr(x.y.rank())
                rows.append({"item": item, "target": what, "feature": f, "n": len(x), "rank_corr": r, "t": r * np.sqrt((len(x) - 2) / max(1 - r * r, 1e-9))})
    return pd.DataFrame(rows)


# 점수와 검사 ------------------------------------------------------------------------------------------------

def leak_check(data_dir: Path, ext: Path, feature: pd.DataFrame, reports: pd.DataFrame, e: pd.DataFrame, sets: dict) -> pd.DataFrame:
    """기준일 뒤의 기상·가격·사건을 엉뚱한 값으로 바꾸고 다시 계산한다. 기준일의 예측이 하나도 바뀌지 않아야 한다."""
    rows, rng = [], np.random.default_rng(6)
    day = W.daily(data_dir, ext)
    keep_prices, keep_fruit = fc._log_prices, fr.load_prices
    base = weather_rows(data_dir, feature, sets, reports)
    for year, month in ((2018, 5), (2022, 6), (2023, 5), (2025, 7), (2026, 6)):
        on, cut = pd.Timestamp(year, month, RELEASE), fc.ym(year, month - 1)
        bad = day.copy()
        late = bad.date >= on  # 기준일 당일 값도 모른다
        for c in ("mean", "max", "min", "rain", "sun"):
            bad.loc[late, c] = rng.normal(15, 20, late.sum())
        fake = lambda s, cut=cut: s.where(s.index <= cut, 5 + rng.random(len(s)) * 5)
        fc._log_prices = lambda *a, f=keep_prices, fake=fake: fake(f(*a))
        fr.load_prices = lambda *a, f=keep_fruit, fake=fake: np.exp(fake(np.log(f(*a))))
        try:
            new = weather_rows(data_dir, W.features(data_dir, ext, ("agri",), bad), sets, reports[reports.published_at <= str(on.date())], range(year, year + 1))
        finally:
            fc._log_prices, fr.load_prices = keep_prices, keep_fruit
        cols = ["oper", *sets, "krei_prod", "wx_krei"]
        a, b = (q[q.cut == str(cut)].set_index(["item", "goal"])[cols] for q in (base, new))
        rows.append({"part": "WX", "on": str(on.date()), "n": len(a), "max_change": float((a - b).abs().max().max()), "changed": ",".join(cols[i] for i, x in enumerate((a - b).abs().max()) if x > 0),
                     "weather_days_changed": int(late.sum())})
    s = pd.read_parquet(data_dir / "processed/research-r4/short.parquet")
    s = s[(s.target == "next_calendar_month") & s.refresh.astype(bool)]
    full = krei_rows(data_dir, e, s)
    for on in map(pd.Timestamp, ("2019-05-15", "2022-08-22", "2024-11-08", "2026-10-15")):
        bad = s.copy()
        late = known_at(bad.goal) > on
        bad.loc[late, "actual"] = rng.normal(8, 3, late.sum())
        ev = e.copy()
        ahead = pd.to_datetime(ev.known_at) > on
        ev.loc[ahead, "direction"], ev.loc[ahead, "size"] = rng.choice([-1, 1], ahead.sum()), rng.normal(0, 50, ahead.sum())
        new = krei_rows(data_dir, ev, bad)
        a, b = (q[pd.to_datetime(q.date) <= on].set_index(["item", "date"])[[*KREI_SETS, "stack_event"]] for q in (full, new))
        rows.append({"part": "KREI", "on": str(on.date()), "n": len(a), "max_change": float((a - b).abs().max().max()), "weather_days_changed": 0})
    return pd.DataFrame(rows)


def ablation(d: pd.DataFrame, methods: list[str], base: str, bundle: str) -> pd.DataFrame:
    rows = []
    for item, g in d.groupby("item"):
        for period, span in J.CROPS.items():
            q = g[g.goal.between(*span)].dropna(subset=["actual", base, *methods])
            if len(q):
                rows += [{"bundle": bundle, "item": item, "period": period, "method": m, "n": len(q), "goals": q.goal.nunique(), "base": J.mape(q, base), "mape": J.mape(q, m),
                          "gain_pp": J.mape(q, base) - J.mape(q, m)} for m in methods]
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--data-dir", "--ext", "--settlement", "--out"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--skip-leak", action="store_true")
    args = parser.parse_args()
    data, out, r4 = args.data_dir, args.out, args.data_dir / "processed/research-r4"
    build = partial(W.features, data, args.ext)
    feature, reports = build(("asos", "noaa", "agri")), pd.read_csv(r4 / "krei_production_forecasts.csv")
    drop = {f"no_{k}": {i: tuple(n for j, n in enumerate(v) if j != k) for i, v in PRIMARY.items()} for k in range(3)}
    every = {i: tuple(n for n, *_ in W.STAGES[i] if not n.endswith("_sun")) for i in PRIMARY}
    sets = {"wx_adj": PRIMARY, "wx_all": every, "wx_orchard": {i: ("orchard_frost",) if i in fr.ITEMS else v for i, v in PRIMARY.items()}, **drop,
            "plus_sun": {i: (*v, "bulb_sun" if i in ("onion", "garlic") else "swell_sun") for i, v in PRIMARY.items()}}
    wx = weather_rows(data, feature, sets, reports)
    for name, use in (("only_noaa", ("noaa",)), ("only_asos", ("asos",))):  # 관측소 자료 하나 빼기
        q = weather_rows(data, build(use), {"wx_adj": PRIMARY}, reports)
        wx = wx.merge(q[["item", "cut", "goal", "wx_adj"]].rename(columns={"wx_adj": name}), on=["item", "cut", "goal"], how="left")
    wx = attach(wx, r4)
    extra = [m for m in wx if m in (*sets, "only_noaa", "only_asos", "krei_prod", "wx_krei")]
    yield_skill(data, feature).to_csv(out / "weather_yield.csv", index=False, float_format="%.4f")
    wx.to_csv(out / "wx_predictions.csv", index=False, float_format="%.6f")

    e = events(data)
    e.to_csv(out / "krei_events.csv", index=False, float_format="%.4f")
    kr = krei_rows(r4, e)
    kr.to_csv(out / "krei_predictions.csv", index=False, float_format="%.6f")
    fresh = fresh_rows(args.settlement, kr)
    fresh.to_csv(out / "fresh_predictions.csv", index=False, float_format="%.6f")
    shipping_links(args.settlement, feature, pd.read_csv(data / "processed/research-r2/krei_reports.csv")).to_csv(out / "weather_shipping.csv", index=False, float_format="%.4f")

    parts = []
    for item, g in wx.groupby("item", sort=False):
        parts.append(J.judge(g, extra, "oper", SIMPLE_WX, ("wx_adj",), J.CROPS, LAG, bundle="WX", item=item, target="may_nov"))
        parts.append(J.judge(g[g.active], extra, "oper", SIMPLE_WX, (), J.CROPS, LAG, bundle="WX", item=item, target="active"))
        with_report = g[g.active & g.has_report] if item in ("onion", "bulb", "clove") else g[g.has_report & ~g.stored]
        parts.append(J.judge(with_report, ["wx_adj", "wx_krei"], "krei_prod", SIMPLE_WX, (), J.CROPS, LAG, bundle="WX", item=item, target="vs_krei_report"))
    for item, g in kr.groupby("item", sort=False):
        parts.append(J.judge(g, [*KREI_SETS, "stack_event"], "oper", SIMPLE_KREI, ("krei_event",), J.CROPS, bundle="KREI", item=item, target="next_month"))
        parts.append(J.judge(g, ["stack_event"], "stack", ("last",), (), J.CROPS, bundle="KREI", item=item, target="next_month_vs_stack"))
        seen = g[(g[["stock", "ship", "prod"]] != 0).any(axis=1)]
        parts.append(J.judge(seen, ["krei_event", "stack_event"], "oper", SIMPLE_KREI, (), J.CROPS, bundle="KREI", item=item, target="next_month_event_on"))
    for item, g in fresh.groupby("item", sort=False):
        for base in ("oper", "stack"):
            parts.append(J.judge(g, [f"fresh_{base}"], base, ("last",), (), J.CROPS, bundle="KREI", item=item, target=f"fresh_share_vs_{base}"))
    judged = J.correct_many(pd.concat([p for p in parts if len(p)], ignore_index=True))
    judged.to_csv(out / "judge_E.csv", index=False, float_format="%.4f")
    pd.concat([ablation(wx, [m for m in extra if m != "ORACLE_DIAGNOSTIC"], "oper", "WX"), ablation(wx[wx.active], [*extra, "ORACLE_DIAGNOSTIC"], "oper", "WX_active"),
               ablation(kr, [*KREI_SETS], "oper", "KREI")]).to_csv(out / "ablation_E.csv", index=False, float_format="%.4f")
    if not args.skip_leak:
        leak = leak_check(data, args.ext, feature, reports, e, sets)
        leak.to_csv(out / "leak_E.csv", index=False)
        print(leak.to_string())
    pd.set_option("display.width", 250)
    print(judged[judged.primary][["bundle", "item", "n", "goals", "base_mape", "mape", "best_simple", "best_simple_mape", "better_years", "years", "ci_low", "ci_high", "dm_p", "holm_p", "other_base", "other", "decision", "why"]].round(2).to_string())


if __name__ == "__main__":
    main()
