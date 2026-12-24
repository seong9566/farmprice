"""운영(Champion)과 연구 모델(Challenger, Shadow)의 예측을 만든 때에 남기고, 실제 가격이 나오면 채점한다. 화면에는 쓰지 않는다.

    python scripts/research/r2/shadow.py predict --data-dir data --results data/processed/research-r2
    python scripts/research/r2/shadow.py score --data-dir data
    python scripts/research/r2/shadow.py report

예측은 forecasts.jsonl에 덧붙이기만 한다. 줄마다 앞 줄의 해시를 넣어 지난 예측을 고치면 verify가 멈춘다. 채점은 scores.jsonl에
따로 적어 예측 줄을 건드리지 않는다. 같은 자료로 두 번 돌리면 새 줄이 생기지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import daily as D
import direction as X
import numpy as np
import pandas as pd
import short_term as S

LEDGER = Path("docs/research/round2/shadow")
TARGETS = ("d7", "d14", "d21", "d30", "d60", "avg7", "avg30", "next_month")
VARIETY = {"onion": "양파", "garlic": "깐마늘", "apple": "후지", "pear": "신고"}
FIELDS = ("forecast_id", "experiment_id", "model_id", "model_version", "model_role", "commodity", "variety", "grade", "market",
          "distribution_stage", "forecast_created_at", "data_cutoff_at", "target_date", "target_period", "horizon", "predicted_price",
          "prediction_lower", "prediction_upper", "probability_up", "probability_flat", "probability_down", "risk_probability",
          "input_data_version", "actual_price", "evaluated_at")
SCORED = ("actual_price", "evaluated_at")  # 만들 때는 늘 비고, scores.jsonl에만 적는다


# ------------------------------------------------------------ 이력 파일


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def digest(row: dict, before: str) -> str:
    body = json.dumps({k: v for k, v in row.items() if k != "row_hash"}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256((before + body).encode()).hexdigest()


def verify(rows: list[dict]) -> None:
    before = ""
    for n, row in enumerate(rows, 1):
        if row["row_hash"] != digest(row, before):
            raise ValueError(f"{n}번째 예측이 만든 뒤에 바뀌었습니다: {row['forecast_id']}")
        before = row["row_hash"]


def append(path: Path, new: list[dict]) -> int:
    """이미 있는 forecast_id는 다시 쓰지 않는다. 앞 예측이 바뀌었으면 아무것도 쓰지 않고 멈춘다."""
    old = read(path)
    verify(old)
    seen, before, lines = {r["forecast_id"] for r in old}, old[-1]["row_hash"] if old else "", []
    for row in new:
        if set(row) != set(FIELDS):
            raise ValueError(f"칸이 다릅니다: {set(row) ^ set(FIELDS)}")
        if row["forecast_id"] in seen:
            continue
        seen.add(row["forecast_id"])
        row = row | {"row_hash": digest(row, before)}
        before = row["row_hash"]
        lines.append(json.dumps(row, ensure_ascii=False))
    if lines:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return len(lines)


# ------------------------------------------------------------ 예측


def data_version(d: pd.DataFrame) -> str:
    """입력 가격의 지문. 원본이 바뀌면 달라진다."""
    return hashlib.sha256(d.round(8).to_csv().encode()).hexdigest()[:12]


def row(item: str, model: str, role: str, cut: pd.Timestamp, version: str, created: str, code: str, **more) -> dict:
    out = dict.fromkeys(FIELDS) | {
        "model_id": model, "model_version": code, "model_role": role, "commodity": item, "variety": VARIETY[item], "grade": "상품",
        "market": "5대 도시 평균(aT)", "distribution_stage": "중도매", "forecast_created_at": created, "data_cutoff_at": str(cut.date()),
        "input_data_version": version} | more
    out["forecast_id"] = ":".join(str(out[k]) for k in ("data_cutoff_at", "commodity", "target_period", "model_id", "input_data_version"))
    return out


def goal(cut: pd.Timestamp, target: str) -> tuple[str, str, int]:
    """(목표일 또는 기간 마지막 날, 기간 설명, 며칠 뒤)."""
    end = D.target_end(pd.DatetimeIndex([cut]), target)[0]
    if target.startswith("d"):
        end = cut + pd.Timedelta(days=int(target[1:]))
    return str(end.date()), target, (end - cut).days


def points(days: dict, picks: pd.DataFrame, year: int, created: str, code: str, targets=TARGETS) -> list[dict]:
    """가격 예측. 단순 기준과 2017~2021년 1등 후보를 함께 남긴다."""
    out = []
    for target in targets:
        p = S.one((days, target), last=year)
        for item, g in p.groupby("item"):
            now, cut = g.iloc[-1], g.date.iloc[-1]
            j = picks[(picks["item"] == item) & (picks.target == target)]
            best = j.loc[j["select"].idxmin()]
            when, period, h = goal(cut, target)
            known = g[(D.target_end(pd.DatetimeIndex(g.date), target) < cut) & g.actual.notna()]
            for model, role in (("last", "baseline"), (best.candidate, "challenger" if best.decision == "PASS" else "shadow")):
                low, high = np.quantile(known.actual - known[model], [0.1, 0.9])  # 배우지 않은 해들의 지난 오차
                out.append(row(item, model, role, cut, data_version(days[item]), created, code, target_date=when, target_period=period,
                               horizon=h, experiment_id=f"R2-A-{item.upper()}-{target}-{model}",
                               predicted_price=round(float(np.exp(now[model])), 1), prediction_lower=round(float(np.exp(now[model] + low)), 1),
                               prediction_upper=round(float(np.exp(now[model] + high)), 1)))
    return out


def chances(days: dict, picks: pd.DataFrame, year: int, created: str, code: str, horizons=X.HORIZON) -> list[dict]:
    out = []
    for h in horizons:
        d = X.run_direction((days, h, "3"), live=True, last=year)
        for item, g in d.groupby("item"):
            j = picks[(picks["item"] == item) & (picks.h == h) & (picks.band == "3") & picks.challenger].iloc[0]
            cut = days[item].index[-1]
            when, _, n = goal(cut, f"d{h}")
            for model, role in (("base", "baseline"), (j.model, "challenger" if j.decision == "PASS" else "shadow")):
                p = g[(g.model == model) & (g.date == cut)].iloc[0]
                out.append(row(item, f"direction_{model}", role, cut, data_version(days[item]), created, code, target_date=when,
                               target_period=f"direction_d{h}", horizon=n, experiment_id=f"R2-D-{item.upper()}-d{h}-{model}",
                               **{f"probability_{c}": round(float(p[c]), 4) for c in X.CLASSES}))
    return out


def risks(days: dict, picks: pd.DataFrame, year: int, created: str, code: str) -> list[dict]:
    """급등락은 시험을 통과한 것만 확률을 남긴다. 통과하지 못한 확률에는 위험 단계를 붙이지 않는다."""
    out = []
    for r in picks[picks.decision == "PASS"].itertuples():
        d = X.run_shock((days, r.shock), live=True, last=year)
        cut = days[r.item].index[-1]
        p = d[(d["item"] == r.item) & (d.date == cut)].iloc[0]
        when, _, n = goal(cut, f"d{X.SHOCKS[r.shock][0]}")
        for model, role in (("base", "baseline"), (r.model, "challenger")):
            out.append(row(r.item, f"shock_{model}", role, cut, data_version(days[r.item]), created, code, target_date=when,
                           target_period=f"shock_{r.shock}", horizon=n, experiment_id=f"R2-D-{r.item.upper()}-{r.shock}-{model}",
                           risk_probability=round(float(p[model]), 4)))
    return out


def published(days: dict, web: Path, created: str, code: str) -> list[dict]:
    """지금 화면에 나온 다음 달 도매가(Champion)."""
    out = []
    crops, fruit = pd.read_csv(web / "crops/forecast.csv"), pd.read_csv(web / "fruit/forecast.csv")
    both = pd.concat([crops[crops.market == "wholesale"], fruit])  # 과일은 도매가만 있다
    for item, d in days.items():
        cut = d.index[-1]
        month = str(cut.to_period("M") + 1)
        r = both[(both["item"] == item) & (both.month == month)]
        if len(r):
            when, period, h = goal(cut, "next_month")
            out.append(row(item, "production", "champion", cut, data_version(d), created, code, target_date=when, target_period=period,
                           horizon=h, experiment_id="production", predicted_price=float(r.mid.iloc[0]),
                           prediction_lower=float(r.low.iloc[0]), prediction_upper=float(r.high.iloc[0])))
    return out


def first_round(data_dir: Path, days: dict, created: str, code: str) -> list[dict]:
    """1차에서 가능성이 보였던 월 후보 둘(깐마늘 resid_ridge, 양파 asym). 다음 달 값만 남긴다."""
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1]))
    import crops

    crops.LAST_YEAR = max(d.index[-1].year for d in days.values()) + 1
    p, out = crops.predictions(data_dir), []
    for item, name, model in (("garlic", "clove", "resid_ridge"), ("onion", "onion", "asym")):
        cut = days[item].index[-1]
        g = p[(p["item"] == name) & (p.month == cut.to_period("M") + 1) & (p.cut == cut.to_period("M") - 1)]
        if len(g):
            when, period, h = goal(cut, "next_month")
            out.append(row(item, model, "shadow", cut, data_version(days[item]), created, code, target_date=when, target_period=period,
                           horizon=h, experiment_id=f"R1-{name.upper()}-{model}", predicted_price=round(float(np.exp(g[model].iloc[-1])), 1)))
    return out


def predict(data_dir: Path, results: Path, ledger: Path, web: Path, monthly: bool = True) -> int:
    days = {i: D.load(data_dir, i) for i in D.SERIES}
    days = {i: d for i, d in days.items() if len(d)}
    year = max(d.index[-1].year for d in days.values())
    created = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    code = hashlib.sha256(b"".join((Path(__file__).parent / f).read_bytes() for f in ("daily.py", "short_term.py", "direction.py"))).hexdigest()[:10]
    a = pd.read_csv(results / "judge_A.csv")
    b, c = pd.read_csv(results / "judge_D_direction.csv", dtype={"band": str}), pd.read_csv(results / "judge_D_shock.csv")
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(points, days, a, year, created, code, (t,)) for t in TARGETS]
        jobs += [pool.submit(chances, days, b, year, created, code, (h,)) for h in X.HORIZON]
        jobs += [pool.submit(risks, days, c, year, created, code)]
        new = [r for j in jobs for r in j.result()]
    new += published(days, web, created, code)
    if monthly:
        new += first_round(data_dir, days, created, code)
    return append(ledger / "forecasts.jsonl", new)


# ------------------------------------------------------------ 채점


def outcome(r: dict, d: pd.DataFrame) -> float | None:
    """목표 가격이 나왔으면 원/kg, 아니면 None. 방향과 급등락은 해당 여부(1, 0)를 돌려준다."""
    p, cut, period = d.price, pd.Timestamp(r["data_cutoff_at"]), r["target_period"]
    if cut not in p.index:
        return None
    if period.startswith("shock_"):
        h, size, sign = X.SHOCKS[period[6:]]
        v = X.extreme(p[p.index >= cut], h, sign)[0]
        return None if np.isnan(v) else float(v >= (np.log1p(size) if sign > 0 else -np.log1p(-size)))
    target = period.removeprefix("direction_")
    v = D.targets(p[p.index >= cut - pd.Timedelta(days=5)])[target][cut]
    return None if np.isnan(v) else round(float(np.exp(v)), 1)


def score(data_dir: Path, ledger: Path) -> int:
    rows = read(ledger / "forecasts.jsonl")
    verify(rows)
    done = {s["forecast_id"] for s in read(ledger / "scores.jsonl")}
    days = {i: D.load(data_dir, i) for i in {r["commodity"] for r in rows}}
    now, lines = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), []
    for r in rows:
        if r["forecast_id"] in done:
            continue
        actual = outcome(r, days[r["commodity"]])
        if actual is None:
            continue
        s = {"forecast_id": r["forecast_id"], "actual_price": actual, "evaluated_at": now}
        if r["predicted_price"]:
            s |= {"ape": abs(r["predicted_price"] / actual - 1) * 100}
            if r["prediction_lower"]:
                s |= {"inside": r["prediction_lower"] <= actual <= r["prediction_upper"]}
        elif r["risk_probability"] is not None:
            s |= {"brier": (r["risk_probability"] - actual) ** 2}
        else:
            move = np.log(actual) - days[r["commodity"]].price[pd.Timestamp(r["data_cutoff_at"])]
            k = 2 if move > np.log1p(0.03) else 0 if move < -np.log1p(0.03) else 1
            s |= {"direction": X.CLASSES[k], "brier": sum((r[f"probability_{c}"] - (j == k)) ** 2 for j, c in enumerate(X.CLASSES))}
        lines.append(json.dumps(s, ensure_ascii=False))
    if lines:
        with (ledger / "scores.jsonl").open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return len(lines)


def report(ledger: Path) -> pd.DataFrame:
    f, s = pd.DataFrame(read(ledger / "forecasts.jsonl")), pd.DataFrame(read(ledger / "scores.jsonl"))
    if s.empty:
        return f.groupby(["target_period", "model_role"]).size().unstack(fill_value=0)
    d = f.drop(columns=list(SCORED)).merge(s, on="forecast_id")
    keep = [c for c in ("ape", "brier", "inside") if c in d]
    return d.groupby(["commodity", "target_period", "model_role", "model_id"])[keep].mean().assign(n=d.groupby(
        ["commodity", "target_period", "model_role", "model_id"]).size())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("predict", "score", "report", "verify"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("data/processed/research-r2"))
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--web", type=Path, default=Path("web/data"))
    parser.add_argument("--skip-monthly", action="store_true", help="1차 월 후보(약 1분)를 건너뛴다")
    args = parser.parse_args()
    if args.command == "predict":
        print(f"새 예측 {predict(args.data_dir, args.results, args.ledger, args.web, not args.skip_monthly)}개")
    elif args.command == "score":
        print(f"새로 채점 {score(args.data_dir, args.ledger)}개")
    elif args.command == "report":
        print(report(args.ledger).round(2).to_string())
    else:
        verify(read(args.ledger / "forecasts.jsonl"))
        print("지난 예측이 그대로입니다")


if __name__ == "__main__":
    main()
