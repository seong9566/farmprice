"""지금 방식에 시장 영향 요인을 하나씩, 분야별로, 모두 더해 비교한다. 규칙은 docs/method-comparison.md.

    python scripts/compare_factors.py --data-dir data --out data/processed/comparison_factors

요인은 이미 모은 원본에서 만들고, data/factors/*.csv(item, factor, month, value, known)가 있으면 함께 넣는다.
known은 그 값이 발표된 날이다. 예측 시점(cut 다음 달 5일)까지 발표된 값만 쓴다.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import compare_methods as cm
import numpy as np
import pandas as pd
import validate_algorithm as va

from farmprice.model import forecast as fc
from farmprice.model.panel import load_raw

SERIES = [("onion", "wholesale"), ("onion", "retail"), ("garlic", "wholesale"), ("garlic", "retail"),
          ("beef", "retail"), ("pork", "retail")]
CATEGORY = {"supply": "생산·면적", "imports": "수입", "weather": "날씨", "daily": "월말 가격", "cross": "다른 가격",
            "herd": "사육·재고", "events": "질병·정책 사건"}
FILE_CATEGORY = {"disease": "질병", "policy": "정책·지원", "cost": "생산 비용", "demand": "소비·물가",
                 "import": "수입 여건", "substitute": "대체재"}
EVENT_RECORDS = "2005-01"  # 기록 시작이 적혀 있지 않은 질병·정책 자료의 시작(KAHIS 목록)
FORECAST_DAY = 5  # 다음 달 5일에 예측한다고 본다
DRAWS = 500
SHRINK_YEARS = 4
MIN_YEARS = 5
MIN_EVENTS = 4  # 이보다 적게 일어난 사건은 하나씩 시험하지 않고 "모두"와 분야별에만 넣는다
HOLIDAY_DAYS = 21  # 명절 앞 이만큼을 대목으로 본다


# ---------------------------------------------------------------- 요인 값

def closure_rate(data: cm.Data, item: str) -> pd.Series:
    """2018년까지 허가받은 한우 농장 가운데 최근 12개월에 문을 닫은 비율. 돼지는 아직 원본이 없다."""
    r = load_raw(data.dir, "livestock_farms", item)
    r = r[r.PRMN_LSFBIZ_SPECS.str.contains("한우", na=False)].drop_duplicates("MNG_NO")
    start = pd.to_datetime(r.LCPMT_YMD, errors="coerce").dt.to_period("M")
    end = pd.to_datetime(r.CLSBIZ_YMD.where(r.CLSBIZ_YMD.str.len() > 0, r.LCPMT_RTRCN_YMD), errors="coerce")
    end = end.dt.to_period("M")
    months = pd.period_range("2009-01", "2026-11", freq="M")
    opened, closed = (s.dropna().value_counts().reindex(pd.period_range("1960-01", "2026-11", freq="M"),
                                                        fill_value=0) for s in (start, end))
    active = (opened.cumsum() - closed.cumsum()).shift(12)
    return (closed.rolling(12).sum() / active).reindex(months)


def big_farm_share(data: cm.Data, item: str) -> pd.Series:
    """큰 농장(한우 100두, 돼지 2,000두 이상)이 기르는 비율. 그해 4월부터 안다고 본다."""
    path = next((data.dir / "raw" / "farm_scale" / item).glob("*utf8*.csv"))
    d = pd.read_csv(path)
    big = next(c for c in d if c.endswith("이상(두수)"))
    y = d.groupby("년도")[[big, "전체두수"]].sum()
    share = y[big] / y["전체두수"]
    return pd.Series({cut: share.get(cut.year if cut.month >= 3 else cut.year - 1, np.nan)
                      for cut in pd.period_range("2010-01", "2026-11", freq="M")})


def holidays(data: cm.Data) -> dict[str, pd.Series]:
    """예측할 달에 명절 대목이 예년보다 얼마나 많이 들었는지. 달력은 미리 알 수 있다."""
    path, out = data.dir / "factors" / "demand.csv", {}
    if not path.exists():
        return out
    d = pd.read_csv(path)
    months = pd.period_range("2010-01", "2027-12", freq="M")
    for word in ("설날", "추석"):
        g = d[d.factor.str.startswith(word)]
        if g.empty:
            continue
        share = pd.Series(0.0, pd.period_range("2004-12", "2028-12", freq="M"))
        for month, day in zip(g.month, g.value):
            before = pd.date_range(end=pd.Timestamp(f"{month}-{int(day):02d}"), periods=HOLIDAY_DAYS)
            for m, n in before.to_period("M").value_counts().items():
                if m in share.index:
                    share[m] += n / HOLIDAY_DAYS
        out[f"{word} 대목"] = pd.Series({m: share[m] - np.mean([share[m - 12 * k] for k in range(1, 6)
                                                             if m - 12 * k in share.index]) for m in months})
    return out


def from_files(data: cm.Data, item: str, cuts) -> tuple[pd.DataFrame, dict[str, str], set[str]]:
    """새로 모은 요인. 예측하는 날까지 발표된 가장 최근 값의 전년 대비 변화나 최근 6개월 합.

    세 번째 값은 일어난 횟수가 적어 하나씩은 시험할 수 없는 사건이다.
    """
    out, category, rare = {}, {}, set()
    for path in sorted((data.dir / "factors").glob("*.csv")):
        d = pd.read_csv(path)
        # item에는 "beef;pork"처럼 여러 품목이 올 수 있다.
        d = d[d["item"].map(lambda i: bool({item, "all"} & set(i.split(";"))))]
        d["m"], d["known"] = pd.PeriodIndex(d.month, freq="M"), pd.to_datetime(d.known)
        for name, g in d.groupby("factor"):
            if name.startswith(("설날", "추석")):
                continue  # holidays()가 예측할 달 기준으로 만든다
            g = g.sort_values("known")
            note = g.note.astype(str).str.extract(r"기록 시작 (\d{4}-\d{2})")[0].dropna() if "note" in g else []
            event = len(note) > 0 or path.stem in ("disease", "policy")
            if event and g.value.isna().any():
                g = g.assign(value=1.0)  # 크기를 모르는 건이 섞이면 일어났는지만 쓴다
            g = g[g.value.notna()]
            if g.empty:
                continue
            start = pd.Period(min(note) if len(note) else EVENT_RECORDS, "M") if event else None
            if event and g.m.nunique() < MIN_EVENTS:
                rare.add(name)
            values = {}
            for cut in cuts:
                day = (cut + 1).to_timestamp() + pd.Timedelta(days=FORECAST_DAY - 1)
                seen = g[g.known <= day].drop_duplicates("m", keep="last").set_index("m").value
                if event:
                    # 사건은 일어난 달만 적혀 있다. 기록이 시작된 달부터 빈 달은 0건이다.
                    first = start
                    values[cut] = (np.log1p(seen[(seen.index <= cut) & (seen.index > cut - 6)].clip(lower=0).sum())
                                   if cut >= first + 5 else np.nan)
                else:
                    last = seen.index.max() if len(seen) else None
                    # 연 자료가 1년 넘게 묵는 것까지는 쓰고, 더 오래되면 끊긴 자료로 본다.
                    fresh = last is not None and (cut - last).n <= 18
                    before = seen.get(last - 12, np.nan) if fresh else np.nan
                    values[cut] = np.log(seen[last] / before) if fresh and min(seen[last], before) > 0 else np.nan
            out[name], category[name] = values, FILE_CATEGORY.get(path.stem, path.stem)
    return pd.DataFrame(out, index=cuts), category, rare


def factor_table(data: cm.Data, item: str, market: str, df: pd.DataFrame):
    """cut별 요인 값, 요인의 분야, 달마다 달라지는 가격 특징의 열 이름."""
    groups = cm.features(data, item, market, df)
    # 품목과 시장에 관계없이 요인 하나는 cut마다 값 하나여야 한다.
    names = [c for g in groups for c in groups[g] if g != "price" and c not in ("supply_move", "supply_vs_5y")]
    table = df.drop_duplicates("cut").set_index("cut")[names].astype(float)
    category = {c: CATEGORY[c.split("_")[0]] for c in names}
    ev = data.events[data.events["item"].str.contains(item)]
    month = pd.PeriodIndex(ev.date.str[:7].where(ev.date.str.len() >= 7, ev.date.str[:4] + "-12"), freq="M")
    for label, mask in (("질병 사건(6개월)", ev.type.str.startswith("disease")),
                        ("정책 사건(6개월)", ~ev.type.str.startswith("disease"))):
        m = month[mask.to_numpy()]
        table[label] = [((m <= c) & (m > c - 6)).sum() for c in table.index]
        category[label] = CATEGORY["events"]
    if item in ("beef", "pork"):
        table["큰 농장 비율"] = big_farm_share(data, item).reindex(table.index)
        category["큰 농장 비율"] = CATEGORY["herd"]
    if item == "beef":
        table["농장 폐업률"] = closure_rate(data, item).shift(1).reindex(table.index)
        category["농장 폐업률"] = CATEGORY["herd"]
    extra, more, rare = from_files(data, item, table.index)
    table = table.join(extra)
    category |= more
    table = table.loc[:, table.nunique() > 1]
    return table, {c: category[c] for c in table}, rare, groups["price"]


# ---------------------------------------------------------------- 요인 하나로 고치기

class Single:
    """한 시장에서 요인 하나의 보정을 빠르게 되풀이해 계산한다."""

    def __init__(self, df: pd.DataFrame):
        d = df[df.actual.notna()].sort_values("month").reset_index(drop=True)
        self.d, self.parts = d, []
        self.cuts = np.sort(d.cut.unique())
        self.where = np.searchsorted(self.cuts, d.cut)
        self.months = np.sort(d.month.unique())
        self.where_month = np.searchsorted(self.months, d.month)
        lead = cm.lead(d.h)
        for name in lead.unique():
            rows = np.flatnonzero(lead == name)
            known = np.searchsorted(d.month.iloc[rows].array.asi8, d.cut.iloc[rows].array.asi8, side="right")
            self.parts.append((rows, known))
        self.residual = (d.actual - d.design).to_numpy()
        self.year = d.month.dt.year.to_numpy()

    def align(self, s: pd.Series, ahead: bool) -> np.ndarray:
        """ahead면 예측할 달, 아니면 예측 시점 순서로 요인 값을 맞춘다."""
        return s.reindex(pd.PeriodIndex(self.months if ahead else self.cuts, freq="M")).to_numpy(float)

    def predict(self, values: np.ndarray, ahead: bool = False) -> np.ndarray:
        """values는 align이 돌려준 요인 값. 배울 수 없으면 0(지금 방식 그대로)."""
        x_all, out = values[self.where_month if ahead else self.where], np.zeros(len(self.d))
        for rows, known in self.parts:
            x, r = x_all[rows], self.residual[rows]
            ok = np.isfinite(x)
            x0 = np.where(ok, x, 0.0)
            zero = np.zeros(1)
            n, sx, sxx, sr, sxr = (np.concatenate([zero, np.cumsum(v)])[known] for v in (
                ok.astype(float), x0, x0 * x0, np.where(ok, r, 0), x0 * r))
            first_year = self.year[rows][np.argmax(ok)] if ok.any() else 9999
            enough = (self.year[rows] - first_year >= MIN_YEARS) & (n > 60)
            with np.errstate(all="ignore"):
                mu = sx / n
                sd = np.sqrt(np.maximum(sxx - n * mu**2, 0) / (n - 1))
                per_year = n / np.maximum(self.year[rows] - first_year, 1)
                slope = ((sxr - mu * sr) / sd) / (n - 1 + SHRINK_YEARS * per_year)
                fix = slope * np.clip((x - mu) / sd, -2, 2)
            out[rows] = np.where(enough & ok & (sd > 1e-9), np.nan_to_num(fix), 0.0)
        return out


def gains(single: Single, fix: np.ndarray) -> dict[str, np.ndarray]:
    """지금 방식보다 오차가 얼마나 줄었는지(%p, 음수면 좋아짐)를 기간·해별로."""
    d = single.d
    change = (np.exp(-(single.residual - fix)) - 1).__abs__() * 100 - np.abs(np.exp(-single.residual) - 1) * 100
    g = pd.Series(change).groupby([d.year.to_numpy(), cm.lead(d.h).to_numpy()]).mean().unstack().mean(axis=1)
    return g


def period_mean(g: pd.Series, period) -> float:
    return float(g.loc[period[0]:period[1]].mean())


def fake_like(x: np.ndarray, rng) -> np.ndarray:
    """x와 같은 자리에 값이 있고 한 달 전과의 닮음이 같은 무작위 수열."""
    phi = pd.Series(x).autocorr(1)
    phi = 0.8 if np.isnan(phi) else float(np.clip(phi, 0, 0.98))
    e = rng.normal(size=len(x) + 60)
    for i in range(1, len(e)):
        e[i] += phi * e[i - 1]
    return np.where(np.isfinite(x), e[60:], np.nan)


def test_singles(item: str, singles: list[Single], tables: list[pd.DataFrame], calendar: dict[str, pd.Series],
                 category: dict, draws: int):
    both = (cm.SELECT[0], cm.CONFIRM[1])
    # 이름 -> (예측할 달 기준인지, 시장마다 맞춘 값)
    values = {n: (False, [s.align(t[n], False) for s, t in zip(singles, tables)]) for n in tables[0]}
    values |= {n: (True, [s.align(x, True) for s in singles]) for n, x in calendar.items()}

    def score(columns, ahead):
        parts = [gains(s, s.predict(c, ahead)) for s, c in zip(singles, columns)]
        return pd.concat(parts, axis=1).mean(axis=1)

    rows = []
    for name, (ahead, columns) in values.items():
        g = score(columns, ahead)
        c = g.loc[cm.CONFIRM[0]:cm.CONFIRM[1]]
        first = "2010-01" if ahead else str(tables[0][name].first_valid_index())
        rows.append({"item": item, "category": category.get(name, FILE_CATEGORY["demand"]), "factor": name,
                     "select": period_mean(g, cm.SELECT), "confirm": float(c.mean()), "all": period_mean(g, both),
                     "better_years": int((c < 0).sum()), "years": len(c), "from": first})
    rng = np.random.default_rng(0)
    best = np.zeros(draws)
    for i in range(draws):
        for ahead, columns in values.values():
            k = rng.integers(2**32)  # 같은 가짜 수열을 도매·소매에 함께 쓴다
            fakes = [fake_like(c, np.random.default_rng(k)) for c in columns]
            best[i] = min(best[i], period_mean(score(fakes, ahead), both))
    out = pd.DataFrame(rows)
    out["fake_beats"] = [(best <= v).mean() for v in out["all"]]
    out["pass"] = ((out["select"] < 0) & (out.confirm <= -0.3) & (out.better_years >= 4) & (out.fake_beats < 0.1))
    return out.sort_values("all"), np.quantile(best, 0.1)


# ---------------------------------------------------------------- 분야별, 모두

def grouped(df: pd.DataFrame, table: pd.DataFrame, calendar: dict[str, pd.Series], category: dict,
            price: list[str], jobs: int) -> pd.DataFrame:
    from joblib import Parallel, delayed

    warnings.filterwarnings("ignore")
    names = {c: f"f{i}" for i, c in enumerate(table)}
    x = df.join(table.rename(columns=names), on="cut")
    for name, s in calendar.items():
        names[name] = f"f{len(names)}"
        x[names[name]] = x.month.map(s).astype(float)
    category = category | {n: FILE_CATEGORY["demand"] for n in calendar}
    make = cm.learners()
    shape = ["price_h", "price_sin", "price_cos"]
    todo = []
    for g in dict.fromkeys(category.values()):
        cols = [names[c] for c in names if category[c] == g]
        todo += [(f"분야 {g} ({label})", shape + cols, k, "design") for k, label in (("ridge", "선형"), ("boost", "부스팅"))]
    every = list(names.values())
    supply = [c for c in ("supply_move", "supply_vs_5y") if c in x]
    todo += [(f"모두, 지금 방식 고치기 ({label})", shape + every, k, "design")
             for k, label in (("ridge", "선형"), ("boost", "부스팅"), ("forest", "랜덤포레스트"))]
    todo += [(f"모두, 지금 방식 없이 ({label})", price + supply + every, k, "current")
             for k, label in (("ridge", "선형"), ("boost", "부스팅"), ("forest", "랜덤포레스트"), ("neural", "신경망"))]
    done = Parallel(n_jobs=jobs)(delayed(cm.walk)(x, cols, make[k], base) for _, cols, k, base in todo)
    for (label, *_), pred in zip(todo, done):
        x[label] = pred
    return x[["cut", "month", "h", "year", "actual", "design", *[t[0] for t in todo]]]


def summarize(item: str, frames: list[pd.DataFrame]) -> pd.DataFrame:
    yearly = []
    for d in frames:
        d = d[d.year.between(cm.SELECT[0], cm.CONFIRM[1]) & d.actual.notna()].dropna()
        methods = list(d.columns[5:])
        e = d[methods].apply(lambda s: cm.pct(s, d.actual))
        yearly.append(e.groupby([d.year, cm.lead(d.h)]).mean().groupby(level=0).mean())
    y = sum(yearly) / len(yearly)
    c = y.loc[cm.CONFIRM[0]:]
    return pd.DataFrame({"item": item, "method": y.columns, "select": y.loc[:cm.SELECT[1]].mean().to_numpy(),
                         "confirm": c.mean().to_numpy(), "all": y.mean().to_numpy(),
                         "better_years": [(c[m] < c.design).sum() for m in y]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--items", nargs="*", default=["onion", "garlic", "beef", "pork"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = cm.Data(args.data_dir)
    for item in args.items:
        singles, tables, frames, calendar = [], [], [], holidays(data)
        for it, market in SERIES:
            if it != item:
                continue
            df = cm.add_simple(data, item, market, cm.pairs(data, item, market))
            table, category, rare, price = factor_table(data, item, market, df)
            singles.append(Single(df))
            tables.append(table.drop(columns=[c for c in table if c in rare]))
            frames.append(grouped(df, table, calendar, category, price, args.jobs))
        one, line = test_singles(item, singles, tables, calendar, category, args.draws)
        print(f"{item}: 기록이 적어 하나씩 시험하지 못한 사건: {', '.join(sorted(rare)) or '없음'}")
        many = summarize(item, frames)
        one.to_csv(args.out / f"single_{item}.csv", index=False, float_format="%.3f")
        many.to_csv(args.out / f"group_{item}.csv", index=False, float_format="%.3f")
        print(f"\n== {item}: 가짜 요인 상위 10% 기준 {line:.2f}%p\n{one.round(2).to_string()}\n{many.round(1).to_string()}",
              flush=True)


if __name__ == "__main__":
    main()
