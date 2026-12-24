"""5차 후보의 실전 기록. 줄은 덧붙이기만 하고 앞 줄의 해시를 이어 적는다.

    python scripts/research/r5/live5.py snapshot --out out/r5 --month 2026-12 --on 22
    python scripts/research/r5/live5.py score --data-dir data      # 목표 달이 끝난 뒤
    python scripts/research/r5/live5.py verify

날짜 칸: observation_time(마지막으로 본 가격의 날), data_available_at(그 값을 쓸 수 있게 된 날, 발표 시각 기록이 없어 다음 날로 둠), data_cutoff_at(이 날까지의 자료만 씀),
prediction_origin(예측 기준일), issued_at(만든 시각), target_period_start/end, actual_available_at, actual_revision_at, data_age_days(만든 날 - 마지막 가격의 날).
evaluation_status: 만든 날보다 뒤에 시작하면 PURE_FUTURE, 이미 시작된 기간이면 PARTIAL_PERIOD(채점하지 않음). 범위와 확률은 검증 전이라 비워 둔다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[3]
LIVE = ROOT / "docs/research/round5/live"
MODELS = {"pork": {"oper": "oper", "mtd_05": "H_0.5", "reanchor": "reanchor", "last": "last"}, "beef": {"oper": "oper", "mtd_05": "H_0.5", "reanchor": "reanchor", "last": "last"},
          "pear": {"oper": "oper_live", "reanchor": "reanchor", "mtd_05": "H_0.5", "last": "last", "stack": "stack"}, "clove": {"oper": "oper_live", "last": "last", "stack": "stack"},
          "onion": {"oper": "oper_live", "reanchor": "reanchor", "last": "last", "stack": "stack"}, "apple": {"oper": "oper_live", "reanchor": "reanchor", "last": "last", "stack": "stack"},
          "bulb": {"oper": "oper", "bulb_clove": "bulb_clove", "last": "last"}}


def digest(row: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in row.items() if k != "row_hash"}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read(name: str) -> list[dict]:
    path = LIVE / name
    return [json.loads(x) for x in path.open(encoding="utf-8")] if path.exists() else []


def append(name: str, rows: list[dict], key: str) -> int:
    old = read(name)
    have, last = {r[key] for r in old}, old[-1]["row_hash"] if old else ""
    LIVE.mkdir(parents=True, exist_ok=True)
    n = 0
    with (LIVE / name).open("a", encoding="utf-8") as f:
        for r in rows:
            if r[key] not in have:
                r["prev_hash"] = last
                last = r["row_hash"] = digest(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    return n


ROLE = {"oper": "champion", "last": "baseline"}
DEFINITION = {"pork": "돼지 탕박 경락가(제주 제외) 월평균, 원/kg", "beef": "한우 거세 경락가 월평균, 원/kg"}


def snapshot(out: Path, month: str, on: int) -> None:
    """기준일의 예측을 적는다. 만든 날보다 뒤에 시작하는 달은 PURE_FUTURE, 이미 시작된 이번 달 남은 기간은 PARTIAL_PERIOD로 나눠 적고 뒤의 것은 채점하지 않는다."""
    files = [out / f"dyn_{n}.parquet" for n in ("ls", "crops", "bulb")]
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d = d[(d.month == month) & (d.on == on) & d.k.isin([0, 1, 2, 3, 6, 9, 12])]
    made = datetime.now(timezone.utc)
    code = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    version = hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in files)).hexdigest()[:12]
    origin = (pd.Period(month, freq="M").to_timestamp() + pd.Timedelta(days=on - 1)).date()
    price = lambda v: round(math.exp(v), 1) if v is not None and np.isfinite(v) else None  # noqa: E731
    rows = []
    for r in d.to_dict("records"):
        goal, seen = pd.Period(r["goal"], freq="M"), pd.Timestamp(r["date"]).date()
        start = origin + pd.Timedelta(days=1) if r["k"] == 0 else goal.start_time.date()
        status = "PURE_FUTURE" if start > made.date() else "PARTIAL_PERIOD"
        for model, col in MODELS[r["item"]].items():
            v = r.get(col)
            if v is None or not np.isfinite(v) or (r["k"] == 0 and r["item"] not in DEFINITION):
                continue
            plain = r.get(MODELS[r["item"]]["oper"])
            rows.append({"forecast_id": f"r5:{origin}:{r['item']}:{goal}:k{int(r['k'])}:{model}", "research_round": "R5", "experiment_id": "DYN" if r["item"] in DEFINITION else "CROPS", "commodity": r["item"],
                         "variety": None, "grade": None, "region": "전국", "distribution_stage": "도매(경락)" if r["item"] in DEFINITION else "도매", "unit": "원/kg" if r["item"] in DEFINITION else "운영 화면 단위",
                         "model_name": model, "model_version": code, "model_role": ROLE.get(model, "challenger"), "observation_time": str(seen), "prediction_origin": str(origin), "data_cutoff_at": str(origin),
                         "data_available_at": str(seen + pd.Timedelta(days=1)), "issued_at": made.isoformat(timespec="seconds"), "target_period_start": str(start), "target_period_end": str(goal.end_time.date()),
                         "target_definition": ("이번 달 남은 기간 평균" if r["k"] == 0 else DEFINITION.get(r["item"], "도매가격 월평균")), "horizon_months": int(r["k"]), "current_price": price(r.get("last")),
                         "predicted_price": price(v), "predicted_p10": None, "predicted_p50": price(v), "predicted_p90": None, "probability_up": None, "probability_flat": None, "probability_down": None,
                         "probability_surge": None, "probability_crash": None, "interval_status": "UNVERIFIED", "expected_market_regime": None, "correction_coefficient": 0.5 if model == "mtd_05" else None,
                         "uncorrected_forecast": price(plain), "corrected_forecast": price(v) if model not in ROLE else None, "actual_price": None, "actual_available_at": str((goal.end_time + pd.Timedelta(days=3)).date()),
                         "actual_revision_at": None, "data_age_days": (made.date() - seen).days, "evaluation_status": status, "input_data_version": version, "evaluation_version": "RESEARCH_PLAN_R5 2절"})
    print("새로 적은 줄", append("forecasts.jsonl", rows, "forecast_id"))


def score(data_dir: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "r4"))
    from base_monthly import prices

    actual, now = prices(data_dir), datetime.now(timezone.utc)
    rows = []
    for f in read("forecasts.jsonl"):
        if f.get("evaluation_status", "PURE_FUTURE") != "PURE_FUTURE":
            continue
        goal = pd.Period(f["target_period_end"][:7], freq="M")
        value = actual[f["commodity"]].get(goal)
        if value is not None and str(now.date()) >= f["actual_available_at"]:
            a = float(np.exp(value))
            rows.append({"forecast_id": f["forecast_id"], "evaluated_at": now.isoformat(timespec="seconds"), "actual_price": round(a, 1), "ape": round(abs(f["predicted_price"] / a - 1) * 100, 3)})
    print("새로 채점한 줄", append("scores.jsonl", rows, "forecast_id"))


def verify() -> None:
    for name in ("forecasts.jsonl", "scores.jsonl"):
        last = ""
        for i, r in enumerate(read(name)):
            if r["prev_hash"] != last or r["row_hash"] != digest(r):
                raise SystemExit(f"{name} {i + 1}번째 줄이 맞지 않습니다")
            last = r["row_hash"]
    print("ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("snapshot", "score", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--month")
    parser.add_argument("--on", type=int, default=22)
    args = parser.parse_args()
    {"snapshot": lambda: snapshot(args.out, args.month, args.on), "score": lambda: score(args.data_dir), "verify": verify}[args.command]()


if __name__ == "__main__":
    main()
