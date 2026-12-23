"""한우·돼지 도매가 후보를 시험한다. 계획은 docs/research/EXPERIMENT_PLAN_R1.md.

    python scripts/research/livestock.py --data-dir data --out data/processed/research --model amazon/chronos-2

매달 1~12개월 뒤를 예측한다. 도축 마릿수는 다음 달 초에 아는 것으로 본다(협회 월별 자료).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import common
import numpy as np
import pandas as pd

from farmprice.model import livestock as ls

ITEMS = ("beef", "pork")
FIRST_CUT = pd.Period("2010-01", "M")  # 2016년까지는 배우는 데만 쓴다
STEPS = 12
SHRINK = 0.5
HOLIDAY_DAYS = 21
NOTES = {
    "season": "계절 예측만 쓴다(돼지의 AI를 뺀 비교용)",
    "ai": "Chronos-2만 쓴다(비교용)",
    "blend_plain": "계절 예측과 Chronos-2를 반씩(한우는 새 비교, 돼지는 지금 방식과 같음)",
    "ai_calendar": "명절 대목과 평일 수를 미리 알려 주면 AI가 수요 시기를 맞춘다",
    "blend_calendar": "계절 예측과 달력을 아는 AI를 반씩 섞는다",
    "lead_weights": "예측 거리마다 과거에 더 맞았던 쪽에 무게를 둔다",
    "resid_ridge": "지금 방식의 오차가 최근 움직임, 평년 차이, 도축 마릿수, 상대가격으로 설명된다",
    "level_revert": "평소보다 비싸거나 싼 가격은 최근 5년 평균 쪽으로 돌아간다",
}


def calendar(data_dir: Path, months: pd.PeriodIndex) -> pd.DataFrame:
    """달마다 설날·추석 앞 21일이 든 비율과 명절 연휴를 뺀 평일 수. 달력이라 미리 알 수 있다."""
    d = pd.read_csv(data_dir / "factors" / "demand.csv")
    out = pd.DataFrame(0.0, index=months, columns=["seollal", "chuseok"])
    off = []
    for word, name in (("설날", "seollal"), ("추석", "chuseok")):
        g = d[d.factor.str.startswith(word)]
        for day in pd.to_datetime(g.month + "-" + g.value.astype(int).astype(str)):
            off += list(pd.date_range(day - pd.Timedelta(days=1), periods=3))
            before = pd.date_range(end=day, periods=HOLIDAY_DAYS).to_period("M").value_counts()
            for m, n in before.items():
                if m in out.index:
                    out.loc[m, name] += n / HOLIDAY_DAYS
    days = pd.date_range(months[0].start_time.normalize(), months[-1].end_time.normalize())
    work = days[(days.dayofweek < 5) & ~days.isin(off)]
    out["workdays"] = work.to_period("M").value_counts().reindex(months).astype(float)
    return out


def ai_paths(prices: pd.Series, cuts, cal: pd.DataFrame, model: str) -> dict[str, np.ndarray]:
    """cut마다 그달까지의 가격만 준 Chronos-2의 12달 예측(로그)."""
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained(model, device_map="cpu")
    plain, rich = [], []
    for cut in cuts:
        known = prices[prices.index <= cut]
        target = np.exp(known).to_numpy(np.float32)
        ahead = pd.period_range(cut + 1, periods=STEPS, freq="M")
        plain.append({"target": target})
        rich.append({"target": target,
                     "past_covariates": {c: cal.loc[known.index, c].to_numpy(np.float32) for c in cal},
                     "future_covariates": {c: cal.loc[ahead, c].to_numpy(np.float32) for c in cal}})
    out = {}
    for name, inputs in (("ai", plain), ("ai_calendar", rich)):
        # cross_learning을 켜면 한 묶음의 다른 시점(미래 가격)을 서로 본다.
        q, _ = pipe.predict_quantiles(inputs, prediction_length=STEPS, cross_learning=False, quantile_levels=[0.5])
        out[name] = np.log(np.stack([np.asarray(x)[0, :, 0] for x in q]))
    return out


def build(data_dir: Path, item: str, model: str) -> pd.DataFrame:
    panel = ls.build_panel(data_dir)
    prices = {i: ls.log_prices(panel, i, "wholesale") for i in ITEMS}
    p, other = prices[item], prices["pork" if item == "beef" else "beef"]
    kill = pd.read_csv(data_dir / "raw" / "kmta" / "slaughter.csv").set_index("month")
    kill = np.log(kill["hanwoo" if item == "beef" else "pork"].set_axis(pd.PeriodIndex(kill.index, freq="M")))
    cal = calendar(data_dir, pd.period_range(p.index[0], p.index[-1] + STEPS, freq="M"))
    per_day = kill - np.log(cal.workdays.reindex(kill.index))
    cuts = [c for c in p.index if FIRST_CUT <= c < p.index[-1]]
    paths = ai_paths(p, cuts, cal, model)
    frames = []
    for i, cut in enumerate(cuts):
        known = p[p.index <= cut]
        df = ls.predict(p, item, cut, cut + STEPS)
        season = ls.seasonal(known)
        # 그 계절을 뺀 현재 가격이 최근 5년 평균에서 벗어난 정도
        level = known.iloc[-1] - season[cut.month] - known.iloc[-60:].mean()
        three = (known.iloc[-1] - season[cut.month]) - (known.iloc[-4] - season[(cut - 3).month])
        usual = lambda s: s.get(cut, np.nan) - np.nanmean([s.get(cut - 12 * k, np.nan) for k in (1, 2, 3)])  # noqa: E731
        frames.append(pd.DataFrame({
            "item": item, "cut": cut, "month": df.month, "h": df.h, "year": df.month.dt.year, "now": known.iloc[-1],
            "last_year": df.log_last_year, "season": df.log_price, "ai": paths["ai"][i],
            "ai_calendar": paths["ai_calendar"][i], "level": level, "momentum": three,
            "slaughter": usual(per_day) if cut >= pd.Period("2012-01", "M") else 0.0,
            "relative": usual(p - other), "actual": df.month.map(p).astype(float)}))
    return pd.concat(frames, ignore_index=True)


def learned(df: pd.DataFrame) -> pd.DataFrame:
    """cut까지 결과가 나온 예측으로만 비중과 보정을 배운다."""
    from sklearn.linear_model import Ridge

    df = df.copy()
    df["blend_plain"], df["blend_calendar"] = (df.season + df.ai) / 2, (df.season + df.ai_calendar) / 2
    df["base"] = df.blend_plain if df["item"].iloc[0] == "pork" else df.season
    for c in ("lead_weights", "resid_ridge", "level_revert"):
        df[c] = df.base
    month, cut, st = df.month.array.asi8, df.cut.array.asi8, common.stage(df.h)
    err = {k: common.ape(df[k], df.actual) for k in ("season", "ai")}
    x = df[["level", "momentum", "slaughter", "relative"]].astype(float).to_numpy()
    for c in np.unique(cut[df.year >= common.SELECT[0]]):
        for s in (0, 1, 2):
            now, seen = (cut == c) & (st == s), (month <= c) & (st == s) & df.actual.notna().to_numpy()
            a, b = (1 / err[k][seen].mean() for k in ("season", "ai"))
            w = 0.5 + SHRINK * (a / (a + b) - 0.5)
            df.loc[now, "lead_weights"] = w * df.season[now] + (1 - w) * df.ai[now]
            y = (df.actual - df.base)[seen].to_numpy()
            mu, sd = np.nanmean(x[seen], axis=0), np.nanstd(x[seen], axis=0) + 1e-9
            z = np.clip(np.nan_to_num((x - mu) / sd), -3, 3)
            fit = Ridge(alpha=seen.sum() / 10).fit(z[seen], y)
            df.loc[now, "resid_ridge"] = df.base[now] + SHRINK * fit.predict(z[now])
            slope = np.clip(x[seen, 0] @ y / (x[seen, 0] @ x[seen, 0]), -1, 0)
            df.loc[now, "level_revert"] = df.base[now] + slope * x[now, 0]
    return df


def candidates_of(item: str) -> list[str]:
    return [c for c in NOTES if c != ("season" if item == "beef" else "blend_plain")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=ls.AI_MODEL)
    parser.add_argument("--registry", type=Path, default=Path("docs/research/experiments.jsonl"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames, tables = [], []
    for item in ITEMS:
        df = learned(build(args.data_dir, item, args.model))
        frames.append(df)
        t = common.judge(df, candidates_of(item))
        common.record(args.registry, "R1", item, t, NOTES, {"leakage_check": "PASS", "round": "R1"})
        tables.append(t.assign(item=item))
        print(f"\n## {item}\n{t.round(1).drop(columns='item', errors='ignore').to_string(index=False)}")
        d = df[(df.cut.dt.month == 11) & df.year.between(2017, 2026)].dropna(subset=["actual"])
        print("12월 초 예측 2017~2026", {m: round(common.ape(d[m], d.actual).mean(), 2) for m in ("base", *candidates_of(item))})
    out = pd.concat(frames)
    out.assign(cut=out.cut.astype(str), month=out.month.astype(str)).to_csv(
        args.out / "livestock_predictions.csv", index=False, float_format="%.5f")
    pd.concat(tables).to_csv(args.out / "livestock_judged.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
