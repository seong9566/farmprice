"""8차 7.5절: 축산물 부위별 가격의 시차·전가율, 환율과 수입산 소매가, 수입산과 국내산의 선후, 부위별 가격 예측 채점.

    python scripts/research/r8/cuts8.py --data-dir /mnt/project-files/data --out /home/user/work/out/r8/cuts

만드는 파일: stage_map.csv(가격 단계 구분), pass_through.csv(경락가 → 부위별 가격), fx_import.csv(환율·통관단가 → 수입산 소매가),
granger.csv(수입산 ↔ 국내산), forecast_scores.csv, forecast_predictions.csv.

규칙
- 월 자료는 다음 달 초에 알려진다고 본다. 기준 달 c의 예측은 c까지의 가격·환율과 c-1까지의 통관 자료만 쓴다(통관은 다음 달 중순 공표).
- 구간은 달(주) 블록 부트스트랩. 같은 달의 여러 부위를 묶을 때는 달 단위로 평균한 뒤 달 블록을 뽑는다.
- 돼지 부분육 도매가(다봄 자료)는 가격을 싣지 않고 2020-01=100 지수로만 적는다.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(8)
BOOT = 2000
BLOCK = 6  # 달
LAST = pd.Period("2026-11", freq="M")
WINDOWS = {"2022-01~2026-11": ("2022-01", "2026-11"), "2017-01~2021-12": ("2017-01", "2021-12")}
LEADS = (1, 3)
MIN_ROWS = 24
PORK_PARTS = ["삼겹살", "목심", "앞다리", "뒷다리", "등심"]
BEEF_PARTS = ["등심", "안심", "채끝", "갈비", "양지"]


# ---------------------------------------------------------------- 읽기
def months(index) -> pd.PeriodIndex:
    return pd.PeriodIndex(index, freq="M")


def full(s: pd.Series) -> pd.Series:
    s = s.sort_index()
    return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))


def load_auction(data: Path) -> dict[str, pd.Series]:
    d = pd.read_csv(data / "processed/livestock_panel.csv")
    return {k: full(pd.Series(np.log(g.wholesale.to_numpy(float)), months(g.month)))[:LAST] for k, g in d.groupby("item")}


def load_pork_wholesale(data: Path) -> dict[str, pd.Series]:
    d = pd.read_csv(data / "raw/ekape_part_price/pork_part_price_month.csv", index_col="month")
    d.index = months(d.index)
    return {p: full(np.log(d[p]))[:LAST] for p in PORK_PARTS}


def load_consumer(data: Path, item: str) -> pd.DataFrame:
    f = next((data / f"raw/ekape_consumer/{item}").glob("*.jsonl"))
    d = pd.read_json(f, lines=True, dtype=str)
    d["month"] = months(d.standYm.str[:4] + "-" + d.standYm.str[4:])
    d["price"] = pd.to_numeric(d.ntslPrc, errors="coerce")
    return d[d.price > 0]


def load_retail(data: Path, item: str) -> pd.DataFrame:
    """aT 소매가 전국 줄만. 날짜 × (품목코드, 부위, 등급) 원/100g."""
    rows = []
    for f in sorted((data / f"raw/retail_price/{item}").glob("*.jsonl")):
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if '"전국"' not in line:
                    continue
                r = json.loads(line)
                if r["sgg_nm"] == "전국" and r["se_nm"] == "소매" and r["exmn_dd_prc"]:
                    rows.append((r["exmn_ymd"], r["item_cd"], r["vrty_nm"], r["grd_nm"], float(r["exmn_dd_prc"])))
    d = pd.DataFrame(rows, columns=["day", "item_cd", "part", "grade", "price"])
    d["day"] = pd.to_datetime(d.day)
    return d[d.price > 0].groupby(["day", "item_cd", "part", "grade"], as_index=False).price.mean()


def retail_series(d: pd.DataFrame, item_cd: str, part: str, grade: str) -> tuple[pd.Series, pd.Series]:
    """(월 평균 로그, 일별 값). 한 달에 조사일이 10일 미만이면 그 달은 비운다."""
    g = d[(d.item_cd == item_cd) & (d.part == part) & (d.grade == grade)].set_index("day").price.sort_index()
    by = g.groupby(g.index.to_period("M"))
    m = np.log(by.mean()[by.size() >= 10])
    return (full(m)[:LAST] if len(m) else m), g


def load_fx(data: Path) -> tuple[pd.Series, pd.Series]:
    d = pd.read_csv(data / "raw/fred/EXKOUS.csv")
    m = pd.Series(np.log(d.EXKOUS.to_numpy(float)), months(d.observation_date.str[:7]))[:LAST]
    dd = pd.read_csv(data / "raw/intl6/fred/DEXKOUS.csv")
    day = pd.Series(pd.to_numeric(dd.iloc[:, 1], errors="coerce").to_numpy(), pd.to_datetime(dd.iloc[:, 0])).dropna()
    return m, day


def load_customs(data: Path, item: str) -> pd.DataFrame:
    d = pd.concat(pd.read_json(f, lines=True, dtype=str) for f in sorted((data / f"raw/customs_trade/{item}").glob("*.jsonl")))
    d["month"] = months(d.year.str.replace(".", "-"))
    d["usd"], d["kg"] = d.impDlr.astype(float), d.impWgt.astype(float)
    return d[d.kg > 0]


def unit_value(c: pd.DataFrame, codes: list[str] | None = None, nation: str | None = None) -> tuple[pd.Series, pd.Series]:
    """통관 단가(달러/kg, 로그)와 물량(kg, 로그)."""
    if codes:
        c = c[c.hsCd.isin(codes)]
    if nation:
        c = c[c.statCdCntnKor1 == nation]
    g = c.groupby("month")[["usd", "kg"]].sum()
    return full(np.log(g.usd / g.kg))[:LAST], full(np.log(g.kg))[:LAST]


def load_daily_auction(data: Path, item: str) -> pd.Series:
    """축평원 일별 경락가. 돼지는 탕박 등외제외(제주 제외 값이 있으면 그 값), 한우는 거세 평균."""
    rows = {}
    for f in sorted((data / f"raw/ekape_auction_recent/{item}").glob("*-*-*_*-*-*.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if item == "pork" and r.get("gradeNm") == "등외제외" and r.get("skinNm") == "탕박":
                v = r.get("c_1101eTotAmt") or r.get("CTotAmt")
            elif item == "beef" and r.get("gradeNm") == "평균" and r.get("judgeBreedNm") == "한우":
                v = r.get("CTotAmt")
            else:
                continue
            if v and float(v) > 0:
                rows[r["auctYmd"]] = float(v)
    s = pd.Series(rows)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


# ---------------------------------------------------------------- 통계 도구
def blocks(n: int, size: int) -> np.ndarray:
    size = max(1, min(size, n))
    starts = RNG.integers(0, n - size + 1, int(np.ceil(n / size)))
    return np.concatenate([np.arange(s, s + size) for s in starts])[:n]


def ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)), x]), y, rcond=None)[0]


def ci(values: list[float]) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (np.nan, np.nan)


def holm(p: pd.Series) -> pd.Series:
    ok = p.dropna().sort_values()
    m = len(ok)
    adj = (ok * (m - np.arange(m))).cummax().clip(upper=1)
    return adj.reindex(p.index)


def hac_sum_p(x: np.ndarray, y: np.ndarray, lags: int) -> float:
    """시차 계수의 합이 0이라는 가설의 p값(Newey-West)."""
    fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    r = np.r_[0.0, np.ones(x.shape[1])]
    return float(fit.t_test(r).pvalue)


def pass_through(p: pd.Series, a: pd.Series, lags: int, block: int, lead: int, reach: int) -> dict:
    """Δp를 Δa의 그때와 앞선 lags기 값에 회귀. 단기(같은 기) 전가율, 누적 전가율, 수준 회귀의 장기 탄력성, 오차수정 속도."""
    idx = p.index.intersection(a.index)
    p, a = p.reindex(idx), a.reindex(idx)
    dp, da = p.diff(), a.diff()
    cc = {k: dp.corr(da.shift(k)) for k in range(-lead, reach + 1)}
    peak = max(cc, key=lambda k: cc[k])
    d = pd.DataFrame({"y": dp, **{f"x{k}": da.shift(k) for k in range(lags + 1)}, "p1": p.shift(1), "a1": a.shift(1), "p": p, "a": a}).dropna()
    xs = [f"x{k}" for k in range(lags + 1)]
    lead_frame = pd.DataFrame({"y": dp, **{k: da.shift(k) for k in range(-lead, reach + 1)}}).dropna()

    def fit(g: pd.DataFrame) -> dict:
        b = ols(g[xs].to_numpy(), g.y.to_numpy())[1:]
        level = np.polyfit(g.a, g.p, 1)
        gap = g.p1 - np.polyval(level, g.a1)
        e = ols(np.column_stack([g.x0, gap]), g.y.to_numpy())
        out = {"short": b[0], "cum1": b[:2].sum(), "cum_all": b.sum(), "long_run": level[0], "ecm_speed": e[2]}
        out["mean_lag"] = float(np.dot(np.arange(lags + 1), b) / b.sum()) if b.sum() > 0 and (b > -0.02).all() else np.nan
        return out

    est = fit(d)
    draws, peaks = [], []
    for _ in range(BOOT):
        draws.append(fit(d.iloc[blocks(len(d), block)]))
        g = lead_frame.iloc[blocks(len(lead_frame), block)]
        peaks.append(g.drop(columns="y").corrwith(g.y).idxmax())
    out = {"n": len(d), "from": str(d.index[0]), "to": str(d.index[-1]), "peak_lag": peak, "peak_corr": cc[peak], "corr_lag0": cc[0],
           "peak_lag_share": float(np.mean(np.array(peaks) == peak))}
    for k, v in est.items():
        lo, hi = ci([x[k] for x in draws])
        out |= {k: v, f"{k}_lo": lo, f"{k}_hi": hi}
    out["half_life"] = float(np.log(0.5) / np.log1p(est["ecm_speed"])) if -1 < est["ecm_speed"] < 0 else np.nan
    out["p_cum_hac"] = hac_sum_p(d[xs].to_numpy(), d.y.to_numpy(), block)
    r2 = 1 - np.var(d.y - sm.OLS(d.y, sm.add_constant(d[xs])).fit().fittedvalues) / np.var(d.y)
    out["r2"] = float(r2)
    for k in range(lags + 1):
        out[f"b{k}"] = ols(d[xs].to_numpy(), d.y.to_numpy())[1 + k]
    return out


def weekly(day: pd.Series) -> pd.Series:
    return np.log(day.resample("W-SUN").mean().dropna())


def granger(y: pd.Series, x: pd.Series, lags: int, control: pd.Series | None = None, season: bool = False) -> dict:
    """Δx의 지난 값이 Δy 설명에 보탬이 되는지(F 검정). y 자신의 지난 값은 늘 넣는다."""
    cols = {"y": y.diff()}
    cols |= {f"y{k}": y.diff().shift(k) for k in range(1, lags + 1)}
    cols |= {f"x{k}": x.diff().shift(k) for k in range(1, lags + 1)}
    if control is not None:
        cols |= {f"c{k}": control.diff().shift(k) for k in range(0, lags + 1)}
    d = pd.DataFrame(cols).dropna()
    if season:
        dummies = pd.get_dummies(d.index.month, drop_first=True, dtype=float)
        dummies.index, dummies.columns = d.index, [f"m{c}" for c in dummies.columns]
        d = d.join(dummies)
    xs = [c for c in d.columns if c.startswith("x")]
    base = [c for c in d.columns if c not in xs and c != "y"]
    if len(d) < 3 * (len(base) + len(xs)) or len(d) < 30:
        return {"n": len(d), "f": np.nan, "p": np.nan, "sum_coef": np.nan}
    big = sm.OLS(d.y, sm.add_constant(d[base + xs])).fit()
    small = sm.OLS(d.y, sm.add_constant(d[base])).fit()
    f = ((small.ssr - big.ssr) / len(xs)) / (big.ssr / big.df_resid)
    return {"n": len(d), "f": float(f), "p": float(stats.f.sf(f, len(xs), big.df_resid)), "sum_coef": float(big.params[xs].sum())}


# ---------------------------------------------------------------- 예측
def season_change(s: pd.Series, h: int, least: int = 2, years: int = 10) -> pd.Series:
    """달력 달마다 h달 뒤까지의 평균 변화. s에 든 자료만 쓴다."""
    s = s.iloc[-12 * years - h:]
    ch = (s.shift(-h) - s).dropna()
    g = ch.groupby(ch.index.month)
    return g.mean()[g.size() >= least]


def forecasts(p: pd.Series, a: pd.Series | None, extra: dict | None, h: int, first: pd.Period) -> pd.DataFrame:
    """기준 달 c마다 c+h달 값을 여러 방식으로. 모두 로그. a는 경락가(국내산), extra는 수입산용 환율·통관단가."""
    rows = []
    for c in p.index:
        t = c + h
        if t < first or t > p.index[-1] or not np.isfinite(p[c]) or not np.isfinite(p.get(t, np.nan)):
            continue
        past = p[:c]
        row = {"origin": str(c), "target": str(t), "actual": p[t], "flat": p[c], "yoy": p.get(t - 12, np.nan)}
        same = past[past.index.month == t.month].dropna().iloc[-5:]
        row["season"] = same.mean() if len(same) >= 2 else np.nan
        prof = season_change(past, h)
        row["sflat"] = p[c] + prof[c.month] if c.month in prof.index else np.nan
        y = (past.shift(-h) - past)
        if a is not None:
            au = a[:c]
            both = pd.concat([past, au], axis=1, keys=["p", "a"]).dropna()
            if len(both) >= MIN_ROWS:
                level = np.polyfit(both.a, both.p, 1)
                ap = season_change(au, h)
                x = pd.DataFrame({"d0": au.diff(), "d1": au.diff().shift(1), "gap": past - np.polyval(level, au.reindex(past.index)),
                                  "sa": pd.Series(au.index.month, au.index).map(ap)}).reindex(past.index)
                row["ecm"] = fit_predict(x, y, c, p[c])
        if extra is not None:
            fx, uv = extra["fx"][:c], extra["uv"][:c - 1]  # 통관은 한 달 늦게
            won = (uv + extra["fx"].reindex(uv.index)).reindex(pd.period_range(uv.index[0], c, freq="M")).shift(1)  # c에서 아는 값은 c-1 것
            x = pd.DataFrame({"fx3": fx - fx.shift(3), "uv3": won - won.shift(3), "margin": past - won.reindex(past.index)}).reindex(past.index)
            row["fx"] = fit_predict(x, y, c, p[c])
        rows.append(row)
    return pd.DataFrame(rows)


def fit_predict(x: pd.DataFrame, y: pd.Series, c: pd.Period, now: float) -> float:
    learn = x.assign(y=y).dropna()
    if len(learn) < MIN_ROWS or not np.isfinite(x.loc[c]).all():
        return np.nan
    b = ols(learn.drop(columns="y").to_numpy(), learn.y.to_numpy())
    return now + float(b[0] + np.dot(b[1:], x.loc[c]))


def boot_mean(d: pd.Series) -> tuple[float, float, float]:
    """달 순서대로 놓인 차이의 평균에 대한 블록 부트스트랩 구간과 양쪽 p값."""
    v = d.to_numpy(float)
    if len(v) < 12:
        return np.nan, np.nan, np.nan
    m = np.array([v[blocks(len(v), BLOCK)].mean() for _ in range(BOOT)])
    p = max(2 * min((m <= 0).mean(), (m >= 0).mean()), 1 / BOOT)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(min(p, 1))


def score(pred: pd.DataFrame, models: list[str]) -> list[dict]:
    """pred: 한 계열·한 h·한 평가 기간의 예측. 방식별 MAPE와, 모델 − 기준의 차이(같은 달끼리)."""
    err = {m: ((np.exp(pred[m] - pred.actual) - 1).abs() * 100).to_numpy() for m in ("flat", "yoy", "season", *models) if m in pred}
    err = pd.DataFrame(err, index=months(pred.target))
    out = [{"method": m, "n": int(err[m].notna().sum()), "mape": err[m].mean()} for m in err]
    for m in models:
        if m not in err:
            continue
        for base in ("flat", "yoy", "season"):
            both = err[[m, base]].dropna()
            lo, hi, pv = boot_mean(both[m] - both[base])
            out.append({"method": m, "against": base, "n": len(both), "mape": both[m].mean(), "base_mape": both[base].mean(),
                        "diff": (both[m] - both[base]).mean(), "diff_lo": lo, "diff_hi": hi, "p": pv})
    return out, err


# ---------------------------------------------------------------- 본문
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, out = args.data_dir, args.out
    out.mkdir(parents=True, exist_ok=True)

    auction = load_auction(data)
    fx, fx_day = load_fx(data)
    series: dict[tuple, pd.Series] = {}   # (축종, 원산지, 부위, 단계) → 월 로그
    daily: dict[tuple, pd.Series] = {}
    meta: dict[tuple, dict] = {}

    for part, s in load_pork_wholesale(data).items():
        series[("pork", "국내산", part, "도매(부분육)")] = s
        meta[("pork", "국내산", part, "도매(부분육)")] = {"source": "ekape_part_price(다봄 식육포장처리업체 판매가)", "unit": "원/kg"}
    con = {i: load_consumer(data, i) for i in ("beef", "pork")}
    for part in PORK_PARTS:
        g = con["pork"][con["pork"].itemNm == part]
        if len(g):
            series[("pork", "국내산", part, "소비자가격(축평원)")] = full(np.log(g.set_index("month").price))[:LAST]
            meta[("pork", "국내산", part, "소비자가격(축평원)")] = {"source": "ekape_consumer", "unit": "원/100g"}
    for part in BEEF_PARTS:
        g = con["beef"][(con["beef"].itemNm == part) & (con["beef"].grdNm == "1등급")]
        if len(g):
            series[("beef", "국내산", part, "소비자가격(축평원)")] = full(np.log(g.set_index("month").price))[:LAST]
            meta[("beef", "국내산", part, "소비자가격(축평원)")] = {"source": "ekape_consumer 1등급", "unit": "원/100g"}
    ret = {i: load_retail(data, i) for i in ("beef", "pork")}
    for part in PORK_PARTS:
        m, d = retail_series(ret["pork"], "4304", part, part)
        if len(m):
            series[("pork", "국내산", part, "소매가(aT)")], daily[("pork", "국내산", part, "소매가(aT)")] = m, d
            meta[("pork", "국내산", part, "소매가(aT)")] = {"source": "retail_price 4304 전국", "unit": "원/100g"}
    for part in BEEF_PARTS:
        m, d = retail_series(ret["beef"], "4301", part, "1등급")
        if len(m):
            series[("beef", "국내산", part, "소매가(aT)")], daily[("beef", "국내산", part, "소매가(aT)")] = m, d
            meta[("beef", "국내산", part, "소매가(aT)")] = {"source": "retail_price 4301 1등급 전국", "unit": "원/100g"}
    imported = ret["pork"][ret["pork"].item_cd == "4402"][["part", "grade"]].drop_duplicates().assign(item="pork", cd="4402")
    imported = pd.concat([imported, ret["beef"][ret["beef"].item_cd == "4401"][["part", "grade"]].drop_duplicates().assign(item="beef", cd="4401")])
    for r in imported.itertuples():
        origin = "수입산" if r.item == "pork" else f"수입산({r.grade})"
        m, d = retail_series(ret[r.item], r.cd, r.part, r.grade)
        if len(m):
            series[(r.item, origin, r.part, "소매가(aT)")], daily[(r.item, origin, r.part, "소매가(aT)")] = m, d
            meta[(r.item, origin, r.part, "소매가(aT)")] = {"source": f"retail_price {r.cd} 전국", "unit": "원/100g"}

    customs = {i: load_customs(data, i) for i in ("beef", "pork")}
    uv = {"pork": unit_value(customs["pork"]), "pork_frozen": unit_value(customs["pork"], ["020329"]),
          "beef": unit_value(customs["beef"]),
          "beef_bone_us": unit_value(customs["beef"], ["020120", "020220"], "미국"), "beef_bone_au": unit_value(customs["beef"], ["020120", "020220"], "호주"),
          "beef_boneless_us": unit_value(customs["beef"], ["020130", "020230"], "미국"), "beef_boneless_au": unit_value(customs["beef"], ["020130", "020230"], "호주")}

    def uv_for(key: tuple) -> str:
        if key[0] == "pork":
            return "pork_frozen"
        return ("beef_bone_" if key[2] == "갈비" else "beef_boneless_") + ("us" if "미국" in key[1] else "au")

    # ---- 1. 단계 구분표
    stage_rows = [{"species": "pork", "origin": "국내산", "part": "지육(탕박)", "stage": "경락가(도매시장 지육)", "source": "livestock_panel.wholesale", "unit": "원/kg",
                   "from": str(auction["pork"].index[0]), "to": str(auction["pork"].index[-1]), "months": int(auction["pork"].notna().sum()), "status": "있음"},
                  {"species": "beef", "origin": "국내산", "part": "지육(한우)", "stage": "경락가(도매시장 지육)", "source": "livestock_panel.wholesale", "unit": "원/kg",
                   "from": str(auction["beef"].index[0]), "to": str(auction["beef"].index[-1]), "months": int(auction["beef"].notna().sum()), "status": "있음"}]
    for k, s in series.items():
        v = s.dropna()
        stage_rows.append({"species": k[0], "origin": k[1], "part": k[2], "stage": k[3], **meta[k], "from": str(v.index[0]), "to": str(v.index[-1]), "months": len(v), "status": "있음"})
    for name, (u, _) in uv.items():
        v = u.dropna()
        stage_rows.append({"species": name.split("_")[0], "origin": "수입산", "part": name, "stage": "통관 단가(수입 신고가, CIF)", "source": "customs_trade", "unit": "달러/kg",
                           "from": str(v.index[0]), "to": str(v.index[-1]), "months": len(v), "status": "있음"})
    have = {(k[0], k[1][:3], k[2], k[3]) for k in series}
    for item, parts in (("pork", PORK_PARTS), ("beef", BEEF_PARTS)):
        for origin in ("국내산", "수입산"):
            for part in parts:
                for stage in ("도매(부분육)", "소비자가격(축평원)", "소매가(aT)"):
                    if (item, origin, part, stage) not in have:
                        stage_rows.append({"species": item, "origin": origin, "part": part, "stage": stage, "status": "자료 없음"})
                for stage in ("납품가(식자재·가공업체 → 음식점·정육점)", "실제 매입가(정육점·음식점 거래 명세)"):
                    stage_rows.append({"species": item, "origin": origin, "part": part, "stage": stage, "status": "자료 없음"})
    pd.DataFrame(stage_rows).to_csv(out / "stage_map.csv", index=False)

    # ---- 2. 경락가 → 부위별 가격
    rows = []
    domestic = [k for k in series if k[1] == "국내산"]
    for k in domestic:
        for label, s in (("전체", series[k]), ("2022-01~", series[k]["2022-01":])):
            if s.notna().sum() < 40 or (label == "2022-01~" and series[k].dropna().index[0] >= pd.Period("2021-06", freq="M")):
                continue
            rows.append({"species": k[0], "part": k[2], "stage": k[3], "freq": "월", "period": label, "lags": 3,
                         **pass_through(s, auction[k[0]], 3, BLOCK, 3, 6)})
    day_auction = {i: load_daily_auction(data, i) for i in ("beef", "pork")}
    for k in domestic:
        if k in daily and len(day_auction[k[0]]):
            p, a = weekly(daily[k]), weekly(day_auction[k[0]])
            p = p[a.index[0]:]
            if len(p) > 100:
                r = pass_through(p, a, 8, 8, 4, 12)
                r["from"], r["to"] = str(p.index[0].date()), str(p.index[-1].date())
                rows.append({"species": k[0], "part": k[2], "stage": k[3], "freq": "주", "period": "일별 경락가가 있는 기간", "lags": 8, **r})
    pt = pd.DataFrame(rows)
    pt["p_cum_holm"] = pt.groupby("freq").p_cum_hac.transform(holm)
    pt.to_csv(out / "pass_through.csv", index=False)

    # ---- 3. 환율·통관단가 → 수입산 소매가
    rows = []
    imports = [k for k in series if k[1].startswith("수입산")]
    for k in imports:
        p = series[k]
        u = uv[uv_for(k)][0]
        won = u + fx.reindex(u.index)
        for name, x in (("원/달러 환율", fx), ("통관 단가(달러)", u), ("통관 단가(원화)", won)):
            r = pass_through(p, x, 6, BLOCK, 2, 8)
            d = pd.DataFrame({"y": p.diff(), **{f"x{j}": x.diff().shift(j) for j in range(7)}}).dropna()
            b = ols(d.drop(columns="y").to_numpy(), d.y.to_numpy())[1:]
            cum3 = [ols((g := d.iloc[blocks(len(d), BLOCK)]).drop(columns="y").to_numpy(), g.y.to_numpy())[1:5].sum() for _ in range(BOOT)]
            lo, hi = ci(cum3)
            rows.append({"species": k[0], "origin": k[1], "part": k[2], "driver": name, "customs_series": uv_for(k), "lags": 6,
                         "cum3": b[:4].sum(), "cum3_lo": lo, "cum3_hi": hi, **r})
        # 주 단위: 일별 환율
        pw, xw = weekly(daily[k]), weekly(fx_day)
        r = pass_through(pw, xw, 12, 8, 4, 26)
        r["from"], r["to"] = str(pw.index[0].date()), str(pw.index[-1].date())
        rows.append({"species": k[0], "origin": k[1], "part": k[2], "driver": "원/달러 환율(주)", "lags": 12, **r})
    fi = pd.DataFrame(rows)
    fi["p_cum_holm"] = holm(fi.p_cum_hac)
    fi.to_csv(out / "fx_import.csv", index=False)

    # ---- 4. 수입산 ↔ 국내산
    rows = []

    def both_ways(name_x, x, name_y, y, lags, freq, family, control=None, season=False):
        for (nx, sx), (ny, sy), direction in (((name_x, x), (name_y, y), "수입→국내"), ((name_y, y), (name_x, x), "국내→수입")):
            g = granger(sy, sx, lags, None, season)
            alt = {f"p_lag{j}": granger(sy, sx, j, None, season)["p"] for j in ((1, 3) if freq == "월" else (2, 8))}
            ctrl = granger(sy, sx, lags, control, season)["p"] if control is not None else np.nan
            rows.append({"family": family, "freq": freq, "direction": direction, "cause": nx, "effect": ny, "lags": lags, **g, **alt, "p_with_auction": ctrl})

    pairs = [(("pork", "수입산", "삼겹살", "소매가(aT)"), ("pork", "국내산", "삼겹살", "소매가(aT)"))]
    pairs += [(k, ("beef", "국내산", "갈비", "소매가(aT)")) for k in imports if k[0] == "beef"]
    for ki, kd in pairs:
        ni, nd = f"{ki[1]} {ki[2]} 소매가", f"{kd[1]} {kd[2]} 소매가"
        both_ways(ni, series[ki], nd, series[kd], 2, "월", "소매가끼리", auction[kd[0]])
        a_w = weekly(day_auction[kd[0]])
        both_ways(ni, weekly(daily[ki]), nd, weekly(daily[kd]), 4, "주", "소매가끼리", a_w)
    long = [("pork", "pork_frozen", ("pork", "국내산", "삼겹살", "소비자가격(축평원)")), ("pork", "pork", ("pork", "국내산", "앞다리", "소비자가격(축평원)")),
            ("beef", "beef_bone_us", ("beef", "국내산", "갈비", "소비자가격(축평원)")), ("beef", "beef", ("beef", "국내산", "등심", "소비자가격(축평원)"))]
    for item, name, kd in long:
        u, q = uv[name]
        won = u + fx.reindex(u.index)
        nd = f"국내산 {kd[2]} 소비자가격"
        both_ways(f"통관 단가 원화({name})", won, nd, series[kd], 2, "월", "통관→국내(긴 기간)", auction[item], True)
        both_ways(f"수입 물량({name})", q, nd, series[kd], 2, "월", "통관→국내(긴 기간)", auction[item], True)
    for item, name in (("pork", "pork"), ("beef", "beef")):
        u, q = uv[name]
        both_ways(f"통관 단가 원화({name})", u + fx.reindex(u.index), f"{item} 경락가", auction[item], 2, "월", "통관→경락가(긴 기간)", None, True)
        both_ways(f"수입 물량({name})", q, f"{item} 경락가", auction[item], 2, "월", "통관→경락가(긴 기간)", None, True)
    gr = pd.DataFrame(rows)
    gr["p_holm"] = holm(gr.p)
    gr.to_csv(out / "granger.csv", index=False)

    # ---- 5. 예측 채점
    preds, scores, pooled = [], [], {}
    first = pd.Period("2017-01", freq="M")
    for k, p in series.items():
        imp = k[1].startswith("수입산")
        extra = {"fx": fx, "uv": uv[uv_for(k)][0]} if imp else None
        models = ["sflat", "fx"] if imp else ["sflat", "ecm"]
        base = np.exp(p.get(pd.Period("2020-01", freq="M"), np.nan)) / 100 if k[3] == "도매(부분육)" else 1.0
        for h in LEADS:
            f = forecasts(p, None if imp else auction[k[0]], extra, h, first)
            if f.empty:
                continue
            for m in models:
                if m not in f:
                    f[m] = np.nan
            t = months(f.target)
            for wname, (lo, hi) in WINDOWS.items():
                part = f[(t >= pd.Period(lo, freq="M")) & (t <= pd.Period(hi, freq="M"))]
                if len(part) < 12:
                    continue
                sc, err = score(part, models)
                for r in sc:
                    scores.append({"species": k[0], "origin": k[1], "part": k[2], "stage": k[3], "h": h, "window": wname, **r})
                group = (k[0], "수입산" if imp else "국내산", k[3], h, wname)
                pooled.setdefault(group, []).append(err)
            g = f.copy()
            for c in g.columns.difference(["origin", "target"]):
                g[c] = np.exp(g[c]) / base
            g.insert(0, "unit", "지수(2020-01=100)" if k[3] == "도매(부분육)" else "원/100g")
            for i, name in enumerate(("species", "origin_type", "part", "stage")):
                g.insert(i, name, k[i])
            g.insert(4, "h", h)
            preds.append(g)
    for (item, origin, stage, h, wname), errs in pooled.items():
        models = ["sflat", "fx"] if origin == "수입산" else ["sflat", "ecm"]
        for m in models:
            for b in ("flat", "yoy", "season"):
                diffs = [(e[m] - e[b]).dropna() for e in errs if m in e]
                d = pd.concat(diffs, axis=1).mean(axis=1).sort_index().dropna() if diffs else pd.Series(dtype=float)
                if len(d) < 12:
                    continue
                lo, hi, pv = boot_mean(d)
                mm = np.mean([e.loc[x.index, m].mean() for e, x in zip(errs, diffs) if len(x)])
                bb = np.mean([e.loc[x.index, b].mean() for e, x in zip(errs, diffs) if len(x)])
                scores.append({"species": item, "origin": origin, "part": f"(묶음 {len(errs)}개)", "stage": stage, "h": h, "window": wname, "method": m, "against": b,
                               "n": len(d), "mape": mm, "base_mape": bb, "diff": d.mean(), "diff_lo": lo, "diff_hi": hi, "p": pv})
    sc = pd.DataFrame(scores)
    single = sc.against.notna() & ~sc.part.str.startswith("(묶음")
    sc.loc[single, "p_holm"] = sc[single].groupby(["window", "method", "against"]).p.transform(holm)
    bundle = sc.against.notna() & sc.part.str.startswith("(묶음")
    sc.loc[bundle, "p_holm"] = sc[bundle].groupby(["window", "method", "against"]).p.transform(holm)
    sc.to_csv(out / "forecast_scores.csv", index=False)
    pd.concat(preds).to_csv(out / "forecast_predictions.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    print(pd.DataFrame(stage_rows)[lambda d: d.status == "있음"].drop(columns=["source", "status"]).to_string())
    print(pt[["species", "part", "stage", "freq", "period", "n", "peak_lag", "peak_lag_share", "short", "short_lo", "short_hi", "cum_all", "cum_all_lo", "cum_all_hi",
              "long_run", "long_run_lo", "long_run_hi", "ecm_speed", "half_life", "mean_lag", "r2", "p_cum_holm"]].round(2).to_string())
    print(fi[["species", "origin", "part", "driver", "n", "peak_lag", "peak_lag_share", "short", "short_lo", "short_hi", "cum3", "cum3_lo", "cum3_hi", "cum_all", "cum_all_lo", "cum_all_hi",
              "long_run", "long_run_lo", "long_run_hi", "p_cum_hac", "p_cum_holm"]].round(2).to_string())
    print(gr.round(3).to_string())
    print(sc[sc.against.isna()].pivot_table(index=["window", "species", "origin", "stage", "part", "h"], columns="method", values="mape").round(2).to_string())
    print(sc[sc.against.notna()].drop(columns=["origin"]).round(3).to_string())


if __name__ == "__main__":
    main()
