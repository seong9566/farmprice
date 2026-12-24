"""5차 후보의 실전 기록. 줄은 덧붙이기만 하고 앞 줄의 해시를 이어 적는다.

    python scripts/research/r5/live5.py snapshot --out out/r5 --month 2026-12 --on 22
    python scripts/research/r5/live5.py score --data-dir data      # 목표 달이 끝난 뒤
    python scripts/research/r5/live5.py verify

날짜 칸: observation_date(마지막으로 본 가격의 날), source_published_at(제공처 발표 시각, 기록이 없으면 비움), data_available_at(우리가 쓸 수 있던 날),
data_cutoff_at(이 날까지의 자료만 씀), forecast_origin(예측 기준일), forecast_created_at(만든 시각), target_period_start/end, actual_available_at, evaluated_at.
만든 날보다 뒤에 시작하는 목표만 담는다(eligibility=pure_future).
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


def snapshot(out: Path, month: str, on: int) -> None:
    d = pd.concat([pd.read_parquet(out / f"dyn_{n}.parquet") for n in ("ls", "crops", "bulb")], ignore_index=True)
    d = d[(d.month == month) & (d.on == on) & d.k.isin([1, 2, 3, 6, 9, 12])]
    made = datetime.now(timezone.utc)
    code = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    rows = []
    for r in d.to_dict("records"):
        goal = pd.Period(r["goal"], freq="M")
        if goal.start_time.date() <= made.date():
            continue
        for model, col in MODELS[r["item"]].items():
            v = r.get(col)
            if v is None or not np.isfinite(v):
                continue
            origin = str((pd.Period(month, freq="M").to_timestamp() + pd.Timedelta(days=on - 1)).date())
            rows.append({"forecast_id": f"r5:{origin}:{r['item']}:{goal}:{model}", "commodity": r["item"], "model": model, "target": "month_average", "horizon_months": int(r["k"]),
                         "observation_date": str(pd.Timestamp(r["date"]).date()), "source_published_at": None, "data_available_at": str(pd.Timestamp(r["date"]).date()), "data_cutoff_at": origin,
                         "forecast_origin": origin, "forecast_created_at": made.isoformat(timespec="seconds"), "target_period_start": str(goal.start_time.date()),
                         "target_period_end": str(goal.end_time.date()), "actual_available_at": str((goal.end_time + pd.Timedelta(days=3)).date()), "evaluated_at": None,
                         "eligibility": "pure_future", "predicted_price": round(math.exp(v), 1), "unit": "원/kg", "code_version": code})
    print("새로 적은 줄", append("forecasts.jsonl", rows, "forecast_id"))


def score(data_dir: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "r4"))
    from base_monthly import prices

    actual, now = prices(data_dir), datetime.now(timezone.utc)
    rows = []
    for f in read("forecasts.jsonl"):
        goal = pd.Period(f["target_period_start"][:7], freq="M")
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
