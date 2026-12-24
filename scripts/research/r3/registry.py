"""3차 실험 기록. 실험마다 한 줄(experiments_r3.jsonl), 성공과 실패를 모두 적는다.

같은 experiment_id는 새 결과로 바꾼다. 새 시험 전에 tried()로 1·2·3차에 같은 조건이 있었는지 본다.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parents[3]
LEDGER = ROOT / "docs/research/round3/experiments_r3.jsonl"
OLD = (ROOT / "docs/research/experiments.jsonl", ROOT / "docs/research/round2/experiments.jsonl")
FIELDS = ("experiment_id", "parent_experiment_id", "research_round", "hypothesis", "evidence", "commodity", "price_type",
          "forecast_horizon", "dataset_version", "feature_set", "algorithm", "baseline", "training_period", "selection_period",
          "evaluation_period", "sample_count", "independent_period_count", "baseline_metrics", "candidate_metrics",
          "improvement_pp", "relative_improvement", "confidence_interval", "leakage_check", "economic_value", "decision",
          "failure_reason", "next_hypothesis")
DECISIONS = ("BASELINE", "EXPERIMENTAL", "REJECTED", "INCONCLUSIVE", "BACKTEST_PASSED", "INDEPENDENTLY_CONFIRMED", "SHADOW",
             "PRODUCTION_READY", "PRODUCTION")


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float):
        return None if x != x else round(x, 4)
    return x


def read(path: Path = LEDGER) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def row(experiment_id: str, **values) -> dict:
    unknown = set(values) - set(FIELDS)
    if unknown:
        raise ValueError(f"기록에 없는 칸: {sorted(unknown)}")
    out = dict.fromkeys(FIELDS) | {"experiment_id": experiment_id, "research_round": "R3"} | values
    if out["decision"] not in DECISIONS:
        raise ValueError(f"{experiment_id}: 판정이 정해진 단계가 아닙니다: {out['decision']}")
    return clean(out)


def record(rows: list[dict], path: Path = LEDGER) -> int:
    ids = {r["experiment_id"] for r in rows}
    if len(ids) != len(rows):
        raise ValueError("같은 실험 번호가 두 번 있습니다")
    kept = [o for o in read(path) if o["experiment_id"] not in ids]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [*kept, *rows]), encoding="utf-8")
    return len(rows)


def tried(commodity: str, horizon: str, algorithm: str, paths=(*OLD, LEDGER)) -> list[str]:
    """같은 품목·예측 대상·알고리즘 이름을 쓴 지난 실험 번호. 1·2차는 칸 이름이 달라 둘 다 본다."""
    found = []
    for path in paths:
        for r in read(path):
            name = r.get("algorithm") or r.get("model") or r.get("candidate_model")
            if r.get("commodity") == commodity and name == algorithm and r.get("forecast_horizon") in (horizon, None):
                found.append(r["experiment_id"])
    return found
