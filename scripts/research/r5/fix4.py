"""4차 결과의 잘못을 고쳐 다시 계산한다: 급등락 기준, 실전 기록의 기준일, 돼지 방향.

    python scripts/research/r5/fix4.py --r4 <4차 결과 폴더> --out <결과 폴더>   # 몇 초

4차 파일은 읽기만 한다. 급등락은 실제 미래 가격으로 나누므로 끝난 뒤의 분석에만 쓴다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LIVE = {"r3": "docs/research/round3/live/forecasts.jsonl", "r4": "docs/research/round4/live/forecasts.jsonl"}
FLAT = np.log(1.03)


def ape(p, a) -> np.ndarray:
    return np.abs(np.exp(np.asarray(p, float) - np.asarray(a, float)) - 1) * 100


def surges(short: pd.DataFrame) -> pd.DataFrame:
    """실제 변화율 구간마다 현재 가격, 운영, stack의 오차. arithmetic은 (실제/현재 − 1), log는 4차가 쓴 조건이다."""
    rows = []
    short = short[short.date.dt.year.between(2022, 2026) & short.target.isin(["next_calendar_month", "month_2", "month_3", "d30", "avg30"])]
    for (item, target), g in short.groupby(["item", "target"], sort=False):
        monthly = "month" in target
        q = (g[g.refresh] if monthly else g).dropna(subset=["actual", "last", "stack", *(["oper"] if monthly else [])])
        move = {"arithmetic": np.exp(q.actual - q.now) - 1, "log": q.actual - q.now}
        for scale, m in move.items():
            states = {"±10% 안": m.abs() <= 0.1 if scale == "arithmetic" else m.abs() <= np.log(1.1)}
            for t in (0.1, 0.2, 0.3):
                up, down = (t, -t) if scale == "arithmetic" else (np.log(1 + t), -np.log(1 + t))
                states |= {f"+{t:.0%} 넘게 오름": m > up, f"-{t:.0%} 넘게 내림": m < down, f"{t:.0%} 넘게 움직임": (m > up) | (m < down)}
            for name, use in states.items():
                if use.any():
                    s = q[use]
                    e = {c: ape(s[c], s.actual).mean() for c in ("last", "oper", "stack") if c != "oper" or monthly}
                    rows.append({"item": item, "target": target, "scale": scale, "state": name, "n": len(s), "goal_months": s.goal.nunique(), **e})
    return pd.DataFrame(rows)


def why_oper(short: pd.DataFrame) -> pd.DataFrame:
    """크게 움직인 때 운영이 실제 방향으로 얼마나 움직였는가. reach는 (예측 변화 ÷ 실제 변화)의 합 비율이다."""
    q = short[(short.target == "next_calendar_month") & short.refresh & short.date.dt.year.between(2022, 2026)].dropna(subset=["actual", "oper", "stack"])
    rows = []
    for item, g in q.groupby("item", sort=False):
        real = g.actual - g.now
        for name, use in (("20% 넘게 움직임", (np.exp(real) - 1).abs() > 0.2), ("그 밖", (np.exp(real) - 1).abs() <= 0.2)):
            s, r = g[use], real[use]
            if s.empty:
                continue
            for c in ("oper", "stack"):
                m = s[c] - s.now
                rows.append({"item": item, "state": name, "method": c, "n": len(s), "mean_abs_move_pct": (np.exp(m) - 1).abs().mean() * 100,
                             "reach": (m * np.sign(r)).sum() / r.abs().sum(), "same_side": (np.sign(m) == np.sign(r)).mean(),
                             "harvest_months_share": pd.PeriodIndex(s.goal, freq="M").month.isin([4, 5, 6, 7, 8, 9]).mean()})
    return pd.DataFrame(rows)


def eligibility(root: Path) -> pd.DataFrame:
    """실전 기록마다 기준일과 만든 때를 나누고, 목표 기간이 만든 때 뒤에만 있는지 적는다. 원본은 고치지 않는다."""
    rows = []
    for name, path in LIVE.items():
        for line in (root / path).open(encoding="utf-8"):
            r = json.loads(line)
            origin = r.get("origin") or r["prediction_origin"]
            made = pd.Timestamp(r.get("issued_at") or r.get("forecast_created_at") or r.get("created_at"))
            day = made.tz_convert("Asia/Seoul").tz_localize(None) if made.tzinfo else made
            start, end = pd.Timestamp(r["target_period_start"]), pd.Timestamp(r["target_period_end"])
            state = "pure_future" if start.normalize() > day.normalize() else "finished_before_creation" if end.normalize() < day.normalize() else "partly_started"
            rows.append({"round": name, "forecast_id": r["forecast_id"], "commodity": r["commodity"], "target": r["target"], "model_name": r["model_name"],
                         "observation_date": r.get("last_observation_at", origin), "source_published_at": None, "data_available_at": r.get("data_available_at"),
                         "data_cutoff_at": r.get("data_cutoff_at", origin), "forecast_origin": origin, "forecast_created_at": made.isoformat(),
                         "target_period_start": str(start.date()), "target_period_end": str(end.date()), "actual_available_at": r.get("actual_available_at"),
                         "evaluated_at": None, "days_elapsed_at_creation": max(0, min((day.normalize() - start).days + 1, (end - start).days + 1)),
                         "eligibility": state, "correction": "5차에서 덧붙임(2026-12-24). source_published_at은 기록되지 않아 비워 둠"})
    return pd.DataFrame(rows)


def pork_direction(dev: pd.DataFrame, base: pd.DataFrame, h: int = 2, flat: float = FLAT) -> pd.DataFrame:
    side = lambda m: np.where(np.abs(m) <= flat, 0, np.sign(m))  # noqa: E731
    d = dev[(dev.h == h)].merge(base[["series", "cut", "month", "h", "oper"]], on=["series", "cut", "month", "h"])
    d["year"] = pd.PeriodIndex(d.month, freq="M").year
    rows = []
    for (s, g), period in ((x, p) for x in d.groupby("series", sort=False) for p in ((2017, 2021), (2022, 2026))):
        q = g[g.year.between(*period)].dropna(subset=["actual", "season", "gate", "oper"])
        want = side(q.actual - q["last"])
        past = side((g[g.year < period[0]].actual - g[g.year < period[0]]["last"]).dropna())
        often = pd.Series(past).mode()[0] if len(past) else 0
        got = {"계절 규칙": side(q.season - q["last"]), "운영": side(q.oper - q["last"]), "현재 가격 유지": np.zeros(len(q)), "4차 gate": side(q.gate - q["last"]),
               "과거에 가장 잦던 방향": np.full(len(q), often)}
        price = {"계절 규칙": q.season, "운영": q.oper, "현재 가격 유지": q["last"], "4차 gate": q.gate}
        for name, v in got.items():
            rows.append({"series": s, "period": f"{period[0]}~{period[1]}", "method": name, "hit": int((v == want).sum()), "n": len(q), "hit_pct": (v == want).mean() * 100,
                         "mape": ape(price[name], q.actual).mean() if name in price else np.nan})
    return pd.DataFrame(rows)


def directions(dev: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """h=2가 외부 검토의 "다음 달"(지난달까지 알고 다음 달을 맞힘)이다. 보합 기준에 따라 순위가 바뀌는지도 적는다."""
    return pd.concat([pork_direction(dev, base, h, np.log1p(f)).assign(h=h, flat_pct=f * 100) for h in (1, 2, 3) for f in (0.0, 0.01, 0.02, 0.03)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--r4", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    short = pd.read_parquet(args.r4 / "short.parquet")
    tables = {"fix_surges": surges(short), "fix_why_oper": why_oper(short), "live_eligibility": eligibility(Path(__file__).parents[3]),
              "fix_direction": directions(pd.read_parquet(args.r4 / "deviation.parquet"), pd.read_parquet(args.r4 / "base_monthly.parquet"))}
    for name, t in tables.items():
        t.round(4).to_csv(args.out / f"{name}.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 300)
    s = tables["fix_surges"]
    print(s[(s.target == "next_calendar_month")].round(2).to_string())
    print(tables["fix_why_oper"].round(2).to_string())
    e = tables["live_eligibility"]
    print(e.groupby(["round", "forecast_origin", "target", "eligibility"]).size().to_string())
    d = tables["fix_direction"]
    print(d[(d.series == "pork") & (d.h == 2) & (d.period == "2022~2026")].round(2).to_string())


if __name__ == "__main__":
    main()
