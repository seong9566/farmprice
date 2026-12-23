"""돼지 월령별 마릿수(분기)와 한우 월별 출생두수가 가격 예측을 낫게 하는지 시험한다. 규칙은 docs/method-comparison.md.

    python scripts/compare_herd.py --data-dir data --out data/processed/comparison_herd

자료는 KOSIS에서 내려받아 raw/herd_age/pork/*.xlsx(DT_1EO312)와 raw/herd_age/beef/*.csv(시도별 소의 품종별 성별 출생두수)에 둔다.
한우를 앞 기간(2017~2021년)에서도 보려고 연령별 마릿수(raw/kosis_cattle_age/beef/DT_1EO093, DT_1EO222)로 한 번 더 시험한다.

`--ai <폴더 또는 이름>`을 주면 도매가를 지금 공개하는 방식(계절 + Chronos-2 반씩)과도 비교한다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import compare_factors as cf
import compare_methods as cm
import numpy as np
import pandas as pd

from farmprice.model import livestock as ls

AGES = {"합계": "all", "2개월미만": "under2", "2~4개월": "m2_4", "4~6개월": "m4_6", "8개월이상:암컷": "sow"}
# 조사한 달부터 몇 달 뒤에 출하되는지(돼지는 약 6개월에 출하). 6개월부터는 어미돼지가 낳을 돼지다.
COHORT = ((2, "m4_6"), (4, "m2_4"), (6, "under2"), (99, "sow"))
RELEASED = 1  # 3월 1일 조사가 4월 하순에 나온다. 4월 가격까지 아는 예측(5월 초)부터 쓴다.
STEER_AGE = 30  # 거세우는 약 30개월에 출하한다
MIN_YEARS = 3  # 자료가 2017년부터라 다른 요인(5년)보다 짧게 배운다
DRAWS = 500
LONG_MIN_YEARS = 5  # 2003년부터 있는 연령별 마릿수는 다른 요인만큼 길게 배운다
CALF_MONTHS = 6  # 1세 미만 소의 평균 월령


def read_herd(path: Path) -> pd.DataFrame:
    """전국 월령별 마릿수의 전년 같은 분기 대비 변화(로그). 색인은 조사한 달(3, 6, 9, 12월)."""
    raw = pd.read_excel(path, sheet_name=0, header=None)
    quarter = raw.iloc[0, 1:].ffill()
    total = raw[raw[0] == "전국"].iloc[0, 1:].astype(float)
    d = pd.DataFrame({"q": quarter, "age": raw.iloc[1, 1:], "n": total})
    d = d[d.age.isin(list(AGES))].assign(age=lambda x: x.age.map(AGES))
    month = [pd.Period(year=int(q[:4]), month=int(q[5]) * 3, freq="M") for q in d.q]
    heads = np.log(d.assign(month=month).pivot(index="month", columns="age", values="n"))
    return (heads - heads.shift(4)).dropna()


def read_births(folder: Path) -> pd.DataFrame:
    """전국 한우 월별 출생두수로 만든 값(로그). 색인은 태어난 달."""
    parts = []
    for path in sorted(folder.glob("*.csv")):
        raw = pd.read_csv(path, header=None, dtype=str, encoding="utf-8-sig")
        n = raw[raw[0] == "전국"].iloc[0, 1:]
        parts.append(pd.DataFrame({"month": raw.iloc[0, 1:], "breed": raw.iloc[1, 1:], "sex": raw.iloc[2, 1:], "n": n}))
    d = pd.concat(parts)
    d = d[d.breed == "한우"].assign(n=lambda x: x.n.str.replace(",", "").astype(float))
    d.index = pd.PeriodIndex(d.month.str.replace(". ", "-", regex=False), freq="M")
    male, both = (d[d.sex == sex].n.sort_index() for sex in ("수", "전체"))
    year = np.log(male.rolling(12).sum())
    quarter = np.log(male.rolling(3, center=True).sum())  # 출하 월령이 한 달쯤 앞뒤로 퍼지는 것을 감안한다
    total = np.log(both.rolling(12).sum())
    return pd.DataFrame({"steer": quarter - quarter.shift(12), "level": year, "born": total - total.shift(12)})


def read_calves(folder: Path) -> pd.Series:
    """전국 1세 미만 한우 수소의 전년 같은 분기 대비 변화(로그). 분기 사이는 잇는다. 색인은 조사한 달."""
    change = []
    for table in ("DT_1EO093", "DT_1EO222"):  # 2014년까지는 옛 표, 그 뒤는 새 표
        d = pd.read_json(folder / f"{table}.jsonl", lines=True, dtype=str)
        d = d[(d.C1_NM == "전국") & (d.ITM_NM == "1세미만") & (d.C2_NM == "수컷")]
        month = [pd.Period(year=int(q[:4]), month=int(q[4:]) * 3, freq="M") for q in d.PRD_DE]
        heads = pd.Series(np.log(d.DT.astype(float).to_numpy()), pd.PeriodIndex(month, freq="M")).sort_index()
        change.append(heads - heads.shift(4))
    y = pd.concat([change[0][:"2014-12"], change[1]["2015-01":]]).dropna()
    return y.reindex(pd.period_range(y.index[0], y.index[-1], freq="M")).interpolate()


def cohort(k: int) -> str:
    return next(age for last, age in COHORT if k < last)


def last_survey(cut: pd.Period) -> pd.Period:
    survey = cut - RELEASED
    return survey - survey.month % 3


def pork_inputs(d: pd.DataFrame, herd: pd.DataFrame) -> dict[str, np.ndarray]:
    """예측 한 줄마다의 요인 값. 그때까지 발표된 마지막 조사만 쓴다."""
    out = {name: np.full(len(d), np.nan) for name in ("cohort_move", "cohort", "sow", "all")}
    table = {(m, age): v for age in herd for m, v in herd[age].items()}
    for i, (cut, month) in enumerate(zip(d.cut, d.month)):
        survey = last_survey(cut)
        if (survey, "all") not in table:
            continue
        then = table[survey, cohort((month - survey).n)]
        out["cohort"][i] = then
        out["cohort_move"][i] = then - table[survey, cohort((cut - survey).n)]
        out["sow"][i], out["all"][i] = table[survey, "sow"], table[survey, "all"]
    return out


def beef_inputs(d: pd.DataFrame, born: pd.DataFrame) -> dict[str, np.ndarray]:
    """예측할 달에 30개월이 되는 수소가 얼마나 많은지. 모두 예측할 때 이미 발표된 출생이다."""
    at = lambda name, months: born[name].reindex(pd.PeriodIndex(months, freq="M")).to_numpy(float)
    then, now = d.month - STEER_AGE, d.cut - STEER_AGE
    return {"steer_move": at("steer", then) - at("steer", now), "steer": at("steer", then),
            "level_move": at("level", then) - at("level", now),
            "born": at("born", [last_survey(c) for c in d.cut])}


def test(item: str, herd: pd.DataFrame, inputs, args) -> list[dict]:
    prices = cm.va.livestock(args.data_dir, item)
    data = argparse.Namespace(prices={(item, m): prices[m] for m in ls.MARKETS})
    rows = []
    for market in ls.MARKETS:
        base = cm.pairs(data, item, market)
        bases = {"season": base}
        if args.ai and (item, market) in ls.AI_BLEND:
            late = base[base.cut >= herd.index[0] - 12].reset_index(drop=True)
            blend = ls.blend_ai(late.rename(columns={"design": "log_price"}), data.prices[item, market],
                                ls.load_ai(args.ai))
            bases["published"] = blend.rename(columns={"log_price": "design"})
        for name, df in bases.items():
            single = cf.Single(df)
            single.where = np.arange(len(single.d))  # 요인 값이 예측 한 줄마다 다르다

            def score(h, single=single):
                return {n: (x, cf.gains(single, single.predict(x))) for n, x in inputs(single.d, h).items()}

            real = score(herd)
            # 월령마다 같은 가짜 수열을 만들어 같은 시험을 되풀이하고, 그때마다 가장 좋은 값을 남긴다.
            best = []
            for i in range(args.draws):
                rng = np.random.default_rng(i)
                fake = pd.DataFrame({a: cf.fake_like(herd[a].to_numpy(), rng) for a in herd}, index=herd.index)
                best.append(min(cf.period_mean(g, cm.CONFIRM) for _, g in score(fake).values()))
            for factor, (x, g) in real.items():
                c = g.loc[cm.CONFIRM[0]:cm.CONFIRM[1]]
                ok = np.isfinite(x) & np.isfinite(single.residual)
                gain = float(c.mean())
                fakes = float((np.array(best) <= gain).mean())
                rows.append({"item": item, "market": market, "base": name, "factor": factor, "confirm": gain,
                             "better_years": int((c < 0).sum()), "fake_beats": fakes,
                             "correlation": np.corrcoef(x[ok], single.residual[ok])[0, 1],
                             **{str(y): v for y, v in c.items()},
                             "confirm_pass": gain <= -0.3 and (c < 0).sum() >= 4 and fakes < 0.1})
    return rows


def test_long(calves: pd.Series, args) -> list[dict]:
    """한우를 두 기간에서 본다. 오차 변화(%p)가 음수면 좋아진 것이다."""
    prices = cm.va.livestock(args.data_dir, "beef")
    data = argparse.Namespace(prices={("beef", m): prices[m] for m in ls.MARKETS})
    rows = []
    for market in ls.MARKETS:
        single = cf.Single(cm.pairs(data, "beef", market))
        single.where = np.arange(len(single.d))
        for age in (STEER_AGE - 2, STEER_AGE, STEER_AGE + 2):
            months = pd.PeriodIndex(single.d.month - (age - CALF_MONTHS), freq="M")
            g = cf.gains(single, single.predict(calves.reindex(months).to_numpy(float)))
            row = {"market": market, "age": age}
            for name, (first, last) in {"select": cm.SELECT, "confirm": cm.CONFIRM}.items():
                part = g.loc[first:last]
                row |= {name: float(part.mean()), f"{name}_better_years": int((part < 0).sum())}
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ai", help="Chronos-2 폴더 또는 이름")
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cf.MIN_YEARS = MIN_YEARS
    folder = args.data_dir / "raw" / "herd_age"
    pork = read_herd(next((folder / "pork").glob("*.xlsx")))
    out = pd.DataFrame(test("pork", pork, pork_inputs, args) + test("beef", read_births(folder / "beef"), beef_inputs, args))
    out.to_csv(args.out / "total.csv", index=False, float_format="%.3f")
    print(out.round(2).to_string())
    cf.MIN_YEARS = LONG_MIN_YEARS
    long = pd.DataFrame(test_long(read_calves(args.data_dir / "raw" / "kosis_cattle_age" / "beef"), args))
    long.to_csv(args.out / "beef_long.csv", index=False, float_format="%.3f")
    print(long.round(2).to_string())


if __name__ == "__main__":
    main()
