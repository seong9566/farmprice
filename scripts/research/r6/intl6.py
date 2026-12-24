"""6차 FX: 국제 가격과 환율로 돼지·한우 1~6달 앞 운영 예측을 고친다.

    python scripts/research/r6/intl6.py get --new new6                                         # FRED·세계은행·EU 받기
    python scripts/research/r6/intl6.py run --data-dir data --new new6 --out out/r6             # 표, 예측, 판정, 전달률 (약 1분)

기준일은 마지막으로 아는 월 가격(cut) 다음 달 3일이다. 자료마다 그날까지 발표된 값만 쓴다(ready). 관세청 수입액은 CIF라 운임·보험이 이미 들어 있어
더하지 않고, 통관한 달의 환율로 한 번만 원화로 바꾼다. 주 후보 fx_adj의 정의는 out/r6/notes_F.md 0절에 점수를 보기 전에 적었다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

FRED = ("PPORKUSDM", "PBEEFUSDM", "PMAIZMTUSDM", "PSMEAUSDM", "DEXKOUS", "DEXUSEU", "DEXUSAL", "DEXBZUS", "EXKOUS", "PCU483111483111")
PINK = "https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx"
EU = "https://api.tech.ec.europa.eu/agrifood/api/{}/prices"
COUNTRY = {"US": "미국", "ES": "스페인", "BR": "브라질", "AU": "호주", "CA": "캐나다", "DE": "독일", "CL": "칠레", "NL": "네덜란드", "NZ": "뉴질랜드"}
H, GROUPS = 6, ((1, 3), (4, 6))
PRIOR_MONTHS, MIN_GOALS, CAP = 48, 36, 0.10
FX_LATE, EU_LATE, MONTH_LATE = 7, 10, 1  # 환율은 7일, 유럽 주별은 끝난 뒤 10일, 달 통계는 한 달 늦게 안다
VARIANTS = {"fx_adj": ("usd", "fx", "gap"), "usd_only": ("usd",), "fx_only": ("fx",), "krw_only": ("krw",), "gap_only": ("gap",), "cost_only": ("cost",),
            "feed_only": ("feed",), "usd_fx": ("usd", "fx"), "drop_usd": ("fx", "gap"), "drop_fx": ("usd", "gap"), "with_feed": ("usd", "fx", "gap", "feed"),
            "all": ("usd", "fx", "gap", "cost", "feed")}


# 받기 --------------------------------------------------------------------------------------------------------

def get(new: Path) -> None:
    import requests

    for name in ("fred", "pinksheet", "eu"):
        (new / name).mkdir(parents=True, exist_ok=True)
    jobs = [(new / f"fred/{s}.csv", "https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": s}) for s in FRED] + [(new / "pinksheet/monthly.xlsx", PINK, {})]
    for kind, more, states, span in (("pigmeat", {"pigClasses": "E"}, "EU,DE,ES,DK,NL", 4), ("beef", {}, "EU", 2)):
        jobs += [(new / f"eu/{kind}_{y}.json", EU.format(kind), {"memberStateCodes": states, **more, "beginDate": f"01/01/{y}", "endDate": f"31/12/{y + span - 1}"})
                 for y in range(2004, pd.Timestamp.now().year + 1, span)]
    for file, url, params in jobs:
        if file.exists():
            continue
        for n in range(5):
            r = requests.get(url, params=params, timeout=120)
            if r.status_code != 429:
                break
            time.sleep(30 * (n + 1))
        r.raise_for_status()
        file.write_bytes(r.content)
        time.sleep(8 if "/eu/" in str(file) else 1)


# 읽기 --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Sources:
    """로그 값. day_fx는 날짜, eu는 주가 끝난 날(달러 환산), 나머지는 달(Period)이 색인이다. 앞의 셋을 뺀 dict의 열쇠는 품목."""

    day_fx: pd.Series
    eu: pd.Series
    fx: pd.Series
    world: dict
    feed: pd.Series
    cost: dict
    price: dict


def fred(new: Path, name: str) -> pd.Series:
    d = pd.read_csv(new / f"fred/{name}.csv")
    s = pd.to_numeric(d[name], errors="coerce").set_axis(pd.to_datetime(d.observation_date)).dropna()
    return s if name.startswith("DEX") else s.set_axis(s.index.to_period("M"))


def eu_week(new: Path, kind: str) -> pd.DataFrame:
    d = pd.DataFrame([r for f in sorted((new / "eu").glob(f"{kind}_*.json")) for r in json.loads(f.read_text())])
    d["end"] = pd.to_datetime(d.endDate, format="%d/%m/%Y")
    d["price"] = pd.to_numeric(d.price.str.replace("[€,]", "", regex=True), errors="coerce")
    return d[d.price > 0].drop_duplicates([c for c in ("memberStateCode", "end", "productCode", "pigClass") if c in d])


def customs(data_dir: Path, item: str) -> pd.DataFrame:
    r = pd.DataFrame([json.loads(x) for f in sorted((data_dir / f"raw/customs_trade/{item}").glob("*.jsonl")) for x in f.open(encoding="utf-8")])
    r = pd.DataFrame({"month": pd.PeriodIndex(r.year.str.replace(".", "-", regex=False), freq="M"), "country": r.statCd, "kg": pd.to_numeric(r.impWgt),
                      "usd": pd.to_numeric(r.impDlr)})
    return r.groupby(["month", "country"], as_index=False)[["kg", "usd"]].sum()


def pink(new: Path) -> pd.DataFrame:
    d = pd.read_excel(new / "pinksheet/monthly.xlsx", sheet_name="Monthly Prices", header=None)
    names = d.iloc[4].astype(str).str.replace("*", "", regex=False).str.strip()
    return d.iloc[6:].set_axis(names, axis=1).set_index(pd.PeriodIndex(d.iloc[6:, 0].str.replace("M", "-"), freq="M"))[["Beef", "Maize", "Soybean meal"]].apply(pd.to_numeric, errors="coerce")


def won_cost(trade: pd.DataFrame, fx: pd.Series) -> pd.Series:
    """석 달 합으로 낸 원화 수입 단가(원/kg, 로그)."""
    t = trade.groupby("month")[["kg", "usd"]].sum()
    t["krw"] = t.usd * np.exp(fx.reindex(t.index))
    t = t.rolling(3).sum()
    return np.log(t.krw / t.kg)


def base(data_dir: Path) -> pd.DataFrame:
    b = pd.read_parquet(data_dir / "processed/research-r4/base_monthly.parquet")
    b = b[b.series.isin(["pork", "beef"]) & b.h.between(1, H)].rename(columns={"series": "item", "month": "goal"})
    return b.assign(cut=pd.PeriodIndex(b.cut, freq="M"), goal=pd.PeriodIndex(b.goal, freq="M"))[["item", "cut", "goal", "h", "actual", "oper", "last", "normal"]]


def load(data_dir: Path, new: Path, b: pd.DataFrame) -> Sources:
    fx = np.log(fred(new, "EXKOUS"))
    week = eu_week(new, "pigmeat")
    week = week[week.memberStateCode == "EU"].set_index("end").price.sort_index()
    euro = fred(new, "DEXUSEU").rolling(5).mean()
    ps, trade = np.log(pink(new)), {i: customs(data_dir, i) for i in ("pork", "beef")}
    return Sources(day_fx=np.log(fred(new, "DEXKOUS")), eu=np.log(week * euro.reindex(week.index, method="ffill")), fx=fx,
                   world={"pork": np.log(fred(new, "PPORKUSDM")), "beef": ps.Beef.dropna()},
                   feed=np.log(0.7 * np.exp(ps.Maize) + 0.3 * np.exp(ps["Soybean meal"])).dropna(), cost={i: won_cost(t, fx).dropna() for i, t in trade.items()},
                   price={i: g.drop_duplicates("cut").set_index("cut")["last"].sort_index() for i, g in b.groupby("item")})


# 변수와 예측 -------------------------------------------------------------------------------------------------

def ready(src: Sources, item: str, cut: pd.Period) -> dict:
    """기준일(cut 다음 달 3일)에 아는 값만으로 만든 변수."""
    on, late = (cut + 1).to_timestamp() + pd.Timedelta(days=2), cut - MONTH_LATE
    day = src.day_fx[:on - pd.Timedelta(days=FX_LATE)].to_numpy()
    fx = day[-20:].mean() - day[-83:-63].mean()
    move = lambda s: s.get(late, np.nan) - s.get(late - 3, np.nan)  # noqa: E731

    def apart(cost: pd.Series) -> float:
        """국산가 − 원가가 앞선 36달 평균에서 벗어난 만큼."""
        months = pd.period_range(late - 36, late, freq="M")
        d = src.price[item].reindex(months + MONTH_LATE).to_numpy() - cost.reindex(months).to_numpy()
        return d[-1] - np.nanmean(d[:-1]) if np.isfinite(d[:-1]).sum() >= 24 else np.nan

    usd = move(src.world[item])
    if item == "pork":
        week = src.eu[:on - pd.Timedelta(days=EU_LATE)].to_numpy()
        usd = (usd + week[-4:].mean() - week[-17:-13].mean()) / 2
    cost = src.cost[item]
    return {"usd": usd, "fx": fx, "krw": usd + fx, "gap": apart(cost), "cost": move(cost), "feed": apart((src.feed + src.fx).dropna())}


def shrink(x: np.ndarray, y: np.ndarray, months: int) -> np.ndarray:
    """절편 없는 능형 회귀. 변수마다 48달치 0짜리 표본을 더한 것과 같다."""
    lam = PRIOR_MONTHS / months * np.diag((x**2).sum(axis=0))
    return np.linalg.solve(x.T @ x + lam, x.T @ y)


def walk(d: pd.DataFrame, names: tuple[str, ...]) -> tuple[np.ndarray, pd.DataFrame]:
    """달마다 정답이 공개된(goal <= cut) 앞선 예측으로만 배운 보정."""
    out, log = np.full(len(d), np.nan), []
    x, y = d[list(names)].to_numpy(float), (d.actual - d.oper).to_numpy()
    good, cut, goal = np.isfinite(x).all(axis=1), d.cut.astype("int64").to_numpy(), d.goal.astype("int64").to_numpy()
    for item in d["item"].unique():
        for low, high in GROUPS:
            mine = good & (d["item"] == item).to_numpy() & d.h.between(low, high).to_numpy()
            for c in np.unique(cut[mine]):
                know, now = mine & np.isfinite(y) & (goal <= c), mine & (cut == c)
                months = len(np.unique(goal[know]))
                if months < MIN_GOALS:
                    continue
                b = shrink(x[know], y[know], months)
                out[now] = d.oper[now] + np.clip(x[now] @ b, -CAP, CAP)
                log.append({"item": item, "h": f"{low}-{high}", "cut": str(pd.Period(ordinal=c, freq="M")), "months": months, **dict(zip(names, b))})
    return out, pd.DataFrame(log)


def predict(b: pd.DataFrame, src: Sources, variants: dict = VARIANTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = b[["item", "cut"]].drop_duplicates()
    f = pd.DataFrame([{"item": i, "cut": c, **ready(src, i, c)} for i, c in keys.itertuples(index=False)])
    d, log = b.merge(f, on=["item", "cut"]).sort_values(["item", "cut", "h"]).reset_index(drop=True), None
    for name, cols in variants.items():
        d[name], fitted = walk(d, cols)
        log = fitted if name == "fx_adj" else log
    return d, log


def spoil(src: Sources, b: pd.DataFrame, cut: pd.Period) -> tuple[Sources, pd.DataFrame]:
    """기준일에 아직 모르는 값을 모두 엉뚱한 값으로 바꾼다. 유출 검사에 쓴다."""
    on, rng = (cut + 1).to_timestamp() + pd.Timedelta(days=2), np.random.default_rng(6)
    bad = lambda s, last: s.where(s.index <= last, s + rng.normal(0, 1, len(s)))  # noqa: E731
    each = lambda box, last: {k: bad(v, last) for k, v in box.items()}  # noqa: E731
    late = cut - MONTH_LATE
    s = replace(src, day_fx=bad(src.day_fx, on - pd.Timedelta(days=FX_LATE)), eu=bad(src.eu, on - pd.Timedelta(days=EU_LATE)), fx=bad(src.fx, late),
                world=each(src.world, late), feed=bad(src.feed, late), cost=each(src.cost, late), price=each(src.price, cut))
    return s, b.assign(actual=b.actual.where(b.goal <= cut, b.actual + rng.normal(0, 1, len(b))))


def leak_check(b: pd.DataFrame, src: Sources, d: pd.DataFrame, cuts: list[str]) -> float:
    worst = 0.0
    for c in cuts:
        cut = pd.Period(c, freq="M")
        s, spoiled = spoil(src, b[b.cut <= cut], cut)
        again = predict(spoiled, s)[0]
        names = list(VARIANTS)
        old, new = (t[t.cut == cut][names].to_numpy(float) for t in (d, again))
        if (np.isnan(old) != np.isnan(new)).any():
            return np.inf
        worst = max(worst, float(np.nanmax(np.abs(old - new))))
    return worst


# 전달률 ------------------------------------------------------------------------------------------------------

def hac(y: np.ndarray, x: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """최소제곱 계수와 Newey-West 공분산."""
    inv = np.linalg.inv(x.T @ x)
    b = inv @ x.T @ y
    u = x * (y - x @ b)[:, None]
    s = u.T @ u
    for k in range(1, lag + 1):
        g = u[k:].T @ u[:-k]
        s += (1 - k / (lag + 1)) * (g + g.T)
    return b, inv @ s @ inv * len(y) / (len(y) - x.shape[1])


def official(data_dir: Path, item: str) -> pd.Series:
    """공식 월 가격(돼지 탕박·제주 제외, 한우 거세, 등외 제외). 로그."""
    pattern, col = ("*_skinYnY.jsonl", "c_1101eTotAmt") if item == "pork" else ("*_sexCd025003.jsonl", "CTotAmt")
    rows = [json.loads(x) for f in sorted((data_dir / f"raw/ekape_auction_month/{item}").glob(pattern)) for x in f.open(encoding="utf-8")]
    s = {r["reqStartYmd"][:6]: float(r[col]) for r in rows if r["gradeNm"] == "등외제외" and r.get(col)}
    s = pd.Series(s).sort_index()
    return np.log(s.set_axis(pd.PeriodIndex(s.index, freq="M")))


PERIODS = {"all": ("2005-01", "2026-11"), "to_2016": ("2005-01", "2016-12"), "from_2017": ("2017-01", "2026-11")}


def exchange(data_dir: Path, src: Sources, d: pd.DataFrame) -> pd.DataFrame:
    """단계마다 (1) 시차별 석 달 변화의 상관, (2) 환율 5% 변화 뒤 누적 변화(국소 투영, 90% 구간)."""
    rows = []
    cpi = pd.read_csv(data_dir / "factors/import.csv")
    cpi = cpi[cpi.factor == "소비자물가 수입쇠고기"]
    for item in ("pork", "beef"):
        usd = customs(data_dir, item).groupby("month")[["kg", "usd"]].sum()
        steps = {"통관 단가(달러)": np.log(usd.usd / usd.kg), "통관 단가(원화)": np.log(usd.usd / usd.kg) + src.fx, "국산 도매가": official(data_dir, item)}
        if item == "beef":
            steps["수입쇠고기 소비자물가"] = np.log(pd.Series(cpi.value.to_numpy(float), pd.PeriodIndex(cpi.month, freq="M")))
        error = d[(d["item"] == item) & (d.h == 2)].set_index("cut")
        for stage, s in steps.items():
            s = s.dropna()
            for driver, z in (("환율", src.fx), ("달러 국제 가격", src.world[item])):
                for period, (first, last) in PERIODS.items():
                    for lag in range(13):
                        t = pd.concat([s.diff(3), z.diff(3).shift(lag)], axis=1).sort_index().loc[first:last].dropna()
                        t = t - t.groupby(t.index.month).transform("mean")  # 돼지는 국내외가 함께 여름에 올라 계절을 빼지 않으면 상관이 부푼다
                        rows.append({"item": item, "stage": stage, "driver": driver, "period": period, "kind": "상관(계절을 뺀 석 달 변화)", "lag": lag, "n": len(t), "value": t.iloc[:, 0].corr(t.iloc[:, 1])})
                    dz, ds = z.diff(), s.diff()
                    other = src.world[item].diff() if driver == "환율" else src.fx.diff()
                    x = pd.DataFrame({"z": dz, "other": other} | {f"z{k}": dz.shift(k) for k in (1, 2, 3)} | {f"s{k}": ds.shift(k) for k in (1, 2, 3)})
                    season = pd.get_dummies(x.index.month, drop_first=True, dtype=float).set_axis(x.index)
                    for m in (0, 1, 3, 6, 12):
                        t = pd.concat([(s.shift(-m) - s.shift(1)).rename("y"), x, season], axis=1).sort_index().loc[first:last].dropna()
                        if len(t) < 48:
                            continue
                        b, v = hac(t.y.to_numpy(), np.column_stack([t.drop(columns="y"), np.ones(len(t))]), m + 3)
                        size, se = np.log(1.05) * b[0] * 100, np.log(1.05) * np.sqrt(v[0, 0]) * 100
                        rows.append({"item": item, "stage": stage, "driver": driver, "period": period, "kind": "5% 오른 뒤 누적 변화(%)", "lag": m, "n": len(t), "value": size,
                                     "low": size - 1.645 * se, "high": size + 1.645 * se, "elasticity": b[0], "reliable": bool(abs(size) > 1.645 * se)})
        for name in ("usd", "fx", "krw", "gap", "cost", "feed"):  # 상관이 있다고 예측이 나아지는 것은 아니다. 운영 오차와의 상관을 따로 본다
            for period, (first, last) in PERIODS.items():
                t = pd.concat([error.actual - error.oper, error[name]], axis=1).loc[first:last].dropna()
                rows.append({"item": item, "stage": "운영 오차(다음 달, h=2)", "driver": name, "period": period, "kind": "상관(기준일에 아는 값)", "lag": 0, "n": len(t), "value": t.iloc[:, 0].corr(t.iloc[:, 1])})
    return pd.DataFrame(rows)


# 표와 판정 ---------------------------------------------------------------------------------------------------

def monthly_table(data_dir: Path, new: Path) -> pd.DataFrame:
    """달마다의 원자료. value는 원 단위, known은 예측에 쓸 수 있다고 보는 날."""
    parts = []

    def add(name, s, unit, source, late):
        s = s.dropna()
        known = [(m + 1).to_timestamp() + pd.Timedelta(days=late) for m in s.index]
        parts.append(pd.DataFrame({"month": s.index.astype(str), "series": name, "value": s.to_numpy(float), "unit": unit, "source": source, "known": [str(k.date()) for k in known]}))

    for name, unit in (("PPORKUSDM", "센트/파운드"), ("PBEEFUSDM", "센트/파운드"), ("PMAIZMTUSDM", "달러/톤"), ("PSMEAUSDM", "달러/톤"), ("PCU483111483111", "지수(1988-06=100)")):
        add(name, fred(new, name), unit, "FRED", 33)
    for name in ("DEXKOUS", "DEXUSEU", "DEXUSAL", "DEXBZUS"):
        s = fred(new, name)
        add(f"{name}(월평균)", s.groupby(s.index.to_period("M")).mean(), "환율", "FRED", FX_LATE)
    for name, s in pink(new).items():
        add(f"WB {name}", s, "달러/kg" if name == "Beef" else "달러/톤", "세계은행 Pink Sheet", 2)
    pig, cow = eu_week(new, "pigmeat"), eu_week(new, "beef")
    mid = lambda t: (t.end - pd.Timedelta(days=3)).dt.to_period("M")  # noqa: E731
    for state, g in pig.groupby("memberStateCode"):
        add(f"{state} 돼지 E등급", g.price.groupby(mid(g)).mean(), "유로/100kg", "EU agridata", EU_LATE)
    for code, g in cow[cow.productCode.isin(["AR3", "DO3"])].groupby("productCode"):
        add(f"EU 소 {code}", g.price.groupby(mid(g)).mean(), "유로/100kg", "EU agridata", EU_LATE)
    for item in ("pork", "beef"):
        t = customs(data_dir, item)
        every = t.groupby("month")[["kg", "usd"]].sum().assign(country="전체").reset_index()
        for country, g in pd.concat([every, t[t.country.isin(COUNTRY)]]).groupby("country"):
            g = g[g.kg >= 20_000].set_index("month")  # 한 달 20톤이 안 되면 단가가 튄다
            if len(g) >= 24:
                add(f"{item} 수입 {COUNTRY.get(country, country)} 중량", g.kg / 1000, "톤", "관세청", 33)
                add(f"{item} 수입 {COUNTRY.get(country, country)} CIF 단가", g.usd / g.kg, "달러/kg", "관세청", 33)
    return pd.concat(parts, ignore_index=True)


def run(args) -> None:
    import judge6 as J

    b = base(args.data_dir)
    src = load(args.data_dir, args.new, b)
    d, coef = predict(b, src)
    out, names = args.out, list(VARIANTS)
    out.mkdir(parents=True, exist_ok=True)
    monthly_table(args.data_dir, args.new).to_csv(out / "intl_monthly.csv", index=False)
    d["month"], d["known_at"] = (d.cut + 1).astype(str), [str((g + 1).to_timestamp().date() + pd.Timedelta(days=2)) for g in d.goal]
    e = d.assign(goal=d.goal.astype(str))
    e[["item", "month", "goal", "h", "known_at", "actual", "oper", "last", "normal", *names, "usd", "fx", "gap", "cost", "feed"]].to_csv(out / "fx_predictions.csv", index=False)
    coef.to_csv(out / "fx_coefficients.csv", index=False)
    # 판정: 품목마다 h1~6 한 줄. 같은 표본(모든 후보가 있는 줄)과 전체 서비스 표본
    rows, simple = [], ("last", "normal")
    for item, g in e.groupby("item"):
        common = g.dropna(subset=names)
        rows.append(J.judge(common, names, "oper", simple, ("fx_adj",), J.LIVESTOCK, lag=H, bundle="FX", item=item, target="h1_6", sample="common"))
        rows.append(J.judge(J.served(g, names, "oper"), ["fx_adj"], "oper", simple, ("fx_adj",), J.LIVESTOCK, lag=H, bundle="FX", item=item, target="h1_6", sample="served"))
        for h, q in common.groupby("h"):
            rows.append(J.judge(q, ["fx_adj"], "oper", simple, (), J.LIVESTOCK, lag=h, bundle="FX", item=item, target=f"h{h}", sample="common"))
    t = pd.concat(rows, ignore_index=True)
    main = t["sample"] == "common"
    t = pd.concat([J.correct_many(t[main]), t[~main]], ignore_index=True)
    t[(t.method == "fx_adj")].to_csv(out / "judge_F.csv", index=False)
    a = t[(t.target == "h1_6") & (t["sample"] == "common")].copy()
    a["inputs"] = a.method.map(lambda m: "+".join(VARIANTS[m]))
    full = a[a.method == "fx_adj"].set_index("item").mape
    a["vs_fx_adj_pp"] = a.mape - a["item"].map(full)
    a.to_csv(out / "ablation_F.csv", index=False)
    exchange(args.data_dir, src, d).to_csv(out / "exchange_rate_analysis.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    show = ["item", "target", "sample", "method", "n", "goals", "first", "last_goal", "base_mape", "mape", "gain_pp", "better_years", "years", "ci_low", "ci_high", "dm_p", "other_base", "other", "best_simple", "best_simple_mape", "decision", "why"]
    print(t[show].round(3).to_string())
    print("유출 검사(가장 큰 차이):", leak_check(b, src, d, ["2015-06", "2019-01", "2022-03", "2026-05"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["get", "run"])
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    get(args.new) if args.step == "get" else run(args)


if __name__ == "__main__":
    main()
