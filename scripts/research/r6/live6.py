"""6차 실전 기록. 덧붙이기만 하고, 5차 live5.py의 시점·결측·삭제·중복 결함을 고쳤다. 3~5차 기록은 건드리지 않는다.

    python scripts/research/r6/live6.py snapshot --out out/r6          # 지금(한국 시각)의 다음 달~3달 뒤 예측을 적는다
    python scripts/research/r6/live6.py score --data-dir data          # 정답 공개일이 지난 것만 채점
    python scripts/research/r6/live6.py verify
    python scripts/research/r6/live6.py status                          # 3~6차 기록의 다음 채점 가능일

규칙: 시각은 모두 Asia/Seoul. 자료를 쓸 수 있게 된 때(data_available_at)보다 먼저 만든 예측은 거절한다. 입력과 모델이 앞 기록과 같으면 새 예측으로 적지 않는다.
정답이 결측이거나 공개일 전이면 채점하지 않는다. 정답이 나중에 고쳐지면 앞 채점을 지우지 않고 revision을 올려 덧붙인다.
줄의 해시 사슬과 HEAD.json(줄 수와 마지막 해시)으로 고침, 가운데 지움, 끝줄 지움을 찾는다. HEAD.json까지 함께 고치면 못 잡으므로 마지막 방어는 원격 저장소의 커밋 이력이다. 예약 실행은 등록하지 않았다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT, KST = Path(__file__).parents[3], ZoneInfo("Asia/Seoul")
LIVE = ROOT / "docs/research/round6/live"
CODE = ("frame6.py", "adapt6.py", "shock6.py", "score6.py", "unc6.py")
MODELS = ("oper", "last", "ma3", "ma7", "S_mtd", "mtd_05", "S_last", "reanchor", "stack", "adapt_smooth", "fixed_share")
ROLE = {"oper": "champion", "last": "baseline", "ma3": "baseline", "ma7": "baseline"}
DEFINITION = {"pork": "돼지 탕박 경락가(제주 제외) 월평균, 원/kg. 정육점 매입가가 아님", "beef": "한우 거세 경락가 월평균, 원/kg. 정육점 매입가가 아님"}
STALE_DAYS = 7


def digest(row: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in row.items() if k != "row_hash"}, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(live: Path, name: str) -> list[dict]:
    path = live / name
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def heads(live: Path) -> dict:
    path = live / "HEAD.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def verify(live: Path) -> None:
    """어긋나면 ValueError. 사슬은 고침과 가운데 지움을, HEAD는 끝줄 지움을 잡는다."""
    head = heads(live)
    for name in ("forecasts.jsonl", "scores.jsonl"):
        rows, last = read(live, name), ""
        for i, r in enumerate(rows):
            if r["prev_hash"] != last or r["row_hash"] != digest(r):
                raise ValueError(f"{name} {i + 1}번째 줄이 바뀌었거나 앞줄이 지워졌습니다")
            last = r["row_hash"]
        if (len(rows), last) != tuple(head.get(name, (0, ""))):
            raise ValueError(f"{name}의 줄 수나 마지막 줄이 HEAD.json과 다릅니다")


def append(live: Path, name: str, rows: list[dict], key: tuple[str, ...]) -> int:
    """이미 있는 열쇠는 건너뛰고, 한 번에 넣는 줄끼리 열쇠가 겹치면 아무것도 적지 않고 멈춘다."""
    verify(live)
    ids = [tuple(r[k] for k in key) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("같은 실행 안에 같은 예측이 두 번 있습니다")
    old = read(live, name)
    have, last, new = {tuple(r[k] for k in key) for r in old}, old[-1]["row_hash"] if old else "", []
    for i, r in zip(ids, rows, strict=True):
        if i not in have:
            r = {**r, "prev_hash": last}
            last = r["row_hash"] = digest(r)
            new.append(json.dumps(r, ensure_ascii=False))
    if new:
        live.mkdir(parents=True, exist_ok=True)
        with (live / name).open("a", encoding="utf-8") as f:
            f.write("\n".join(new) + "\n")
        (live / "HEAD.json").write_text(json.dumps({**heads(live), name: [len(old) + len(new), last]}, indent=1) + "\n", encoding="utf-8")
    return len(new)


def code_version() -> str:
    return hashlib.sha256(b"".join((Path(__file__).parent / n).read_bytes() for n in CODE)).hexdigest()[:12]


def actual_day(goal: pd.Period) -> str:
    """정답 공개일: 다음 달 3일."""
    return str((goal + 1).to_timestamp().date() + pd.Timedelta(days=2))


def build(d: pd.DataFrame, now: datetime, version: str, old: list[dict]) -> tuple[list[dict], list[str]]:
    """d는 오늘(한국 날짜)이 기준일인 줄. 거절한 까닭도 돌려준다."""
    rows, refused, today = [], [], now.date()
    before = {(r["commodity"], r["target_month"], r["model_name"]): r for r in old}
    for r in d.to_dict("records"):
        goal, seen = pd.Period(r["goal"], freq="M"), pd.Timestamp(r["date"])
        tag = f"{r['item']} {goal}"
        if pd.isna(seen) or seen.date() > today:
            refused.append(f"{tag}: 관측일이 없거나 오늘보다 뒤임")
            continue
        ready = datetime.combine(seen.date() + pd.Timedelta(days=1), datetime.min.time(), KST)  # 발표 시각 기록이 없어 다음 날 0시로 둔다
        if now < ready:
            refused.append(f"{tag}: 자료 공개({ready:%Y-%m-%d %H:%M}) 전에 만들 수 없음")
            continue
        if goal.start_time.date() <= today:
            refused.append(f"{tag}: 이미 시작한 기간(PURE_FUTURE 아님)")
            continue
        values = {m: float(r[m]) for m in MODELS if r.get(m) is not None and np.isfinite(r[m])}
        inputs = hashlib.sha256(json.dumps([r["item"], str(goal), str(seen.date()), {k: round(v, 8) for k, v in sorted(values.items())}]).encode()).hexdigest()[:12]
        for model, v in values.items():
            last = before.get((r["item"], str(goal), model))
            if last and last["input_data_version"] == inputs and last["model_version"] == version:
                refused.append(f"{tag} {model}: 앞 기록과 입력·모델이 같음(묵은 입력)")
                continue
            band = r.get("band_" + model)
            low, high = (math.exp(v + b) for b in band) if isinstance(band, tuple) else (None, None)
            rows.append({
                "forecast_id": f"r6:{today}:{r['item']}:{goal}:{model}:{version[:6]}:{inputs[:6]}", "research_round": "R6", "commodity": r["item"], "model_name": model, "model_role": ROLE.get(model, "challenger"),
                "model_version": version, "model_changed": bool(last and last["model_version"] != version), "input_data_version": inputs, "observation_time": str(seen.date()),
                "data_available_at": ready.isoformat(), "prediction_origin": str(today), "issued_at": now.isoformat(timespec="seconds"), "data_age_days": (today - seen.date()).days,
                "stale_input": (today - seen.date()).days > STALE_DAYS, "target_month": str(goal), "target_period_start": str(goal.start_time.date()), "target_period_end": str(goal.end_time.date()),
                "target_definition": DEFINITION.get(r["item"], "도매가격 월평균(운영 화면 단위)"), "horizon_months": int(r["k"]), "current_price": round(math.exp(r["last"]), 1), "predicted_price": round(math.exp(v), 1),
                "predicted_p10": low and round(low, 1), "predicted_p90": high and round(high, 1), "interval_status": "UNVERIFIED" if low else None, "actual_available_at": actual_day(goal), "evaluation_status": "PURE_FUTURE"})
    return rows, refused


def evaluate(forecasts: list[dict], actual: dict[str, pd.Series], now: datetime, old: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """actual은 품목마다 월(Period) → 로그 가격. 공개일이 지났고 유한한 정답만 쓴다. 정답이 바뀌면 revision을 올린다."""
    done, rows, skipped = {}, [], {"공개 전": 0, "정답 없음": 0, "순수 미래 아님": 0, "그대로": 0}
    for r in old:
        done[r["forecast_id"]] = r
    for f in forecasts:
        if f.get("evaluation_status") != "PURE_FUTURE":
            skipped["순수 미래 아님"] += 1
            continue
        if str(now.date()) < f["actual_available_at"]:
            skipped["공개 전"] += 1
            continue
        s = actual.get(f["commodity"])
        value = s.get(pd.Period(f["target_period_end"][:7], freq="M")) if s is not None else None
        if value is None or not np.isfinite(value) or f.get("predicted_price") is None:
            skipped["정답 없음"] += 1
            continue
        a, last = round(float(np.exp(value)), 1), done.get(f["forecast_id"])
        if last and last["actual_price"] == a:
            skipped["그대로"] += 1
            continue
        error = f["predicted_price"] / a - 1
        rows.append({"forecast_id": f["forecast_id"], "revision": last["revision"] + 1 if last else 0, "previous_actual": last["actual_price"] if last else None, "evaluated_at": now.isoformat(timespec="seconds"),
                     "actual_price": a, "error_pct": round(error * 100, 3), "ape": round(abs(error) * 100, 3),
                     "inside_80": bool(f["predicted_p10"] <= a <= f["predicted_p90"]) if f.get("predicted_p10") else None})
    return rows, skipped


def snapshot(out: Path, live: Path, now: datetime) -> None:
    crops = pd.read_parquet(out / "scored_main.parquet").query("item not in ('pork', 'beef')")
    d = pd.concat([crops, pd.read_parquet(out / "scored_holdout.parquet")], ignore_index=True)  # 축산은 빈 구간까지 이은 자료로 배운 쪽
    crop = ~d["item"].isin(DEFINITION)
    for name, x in (("S_mtd", "mtd"), ("S_last", "last"), ("mtd_05", None)):
        d.loc[crop, name] = d.loc[crop, "oper"] + 0.5 * (d.loc[crop, x] - d.loc[crop, "oper_now"]) if x else np.nan
    d = d[pd.to_datetime(d.origin).dt.date == now.date()]
    band = pd.read_parquet(out / "interval_predictions.parquet").query("level == 0.8 and method == 'rolling24' and center in ('oper', 'adapt_smooth')")
    band = band[pd.to_datetime(band.month + "-01").dt.to_period("M") == pd.Period(now.date(), freq="M")]
    band = band[band.on == now.day].set_index(["item", "goal", "center"])
    for m in ("oper", "adapt_smooth"):
        d["band_" + m] = [((b := band.loc[(i, g, m)]).low - b.forecast, b.high - b.forecast) if (i, g, m) in band.index else None for i, g in zip(d["item"], d.goal, strict=True)]
    rows, refused = build(d, now, code_version(), read(live, "forecasts.jsonl"))
    print("새로 적은 줄", append(live, "forecasts.jsonl", rows, ("forecast_id",)), "거절", len(refused), refused[:5])


def score(data_dir: Path, live: Path, now: datetime) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "r4"))
    from base_monthly import prices

    rows, skipped = evaluate(read(live, "forecasts.jsonl"), prices(data_dir), now, read(live, "scores.jsonl"))
    print("새로 채점한 줄", append(live, "scores.jsonl", rows, ("forecast_id", "revision")), "건너뜀", skipped)


def status() -> pd.DataFrame:
    """차수마다 기록 수, 상태, 첫 채점 가능일. 앞 차수의 파일은 읽기만 한다."""
    out = []
    for r in range(3, 7):
        f = pd.DataFrame(read(ROOT / f"docs/research/round{r}/live", "forecasts.jsonl"))
        if len(f):
            state = f["evaluation_status"] if "evaluation_status" in f else pd.Series("기록 없음", f.index)
            for s, q in f.groupby(state):
                out.append({"round": f"R{r}", "status": s, "rows": len(q), "first_issued": q.issued_at.min() if "issued_at" in q else None, "first_actual_available_at": q.actual_available_at.min() if "actual_available_at" in q else None})
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("snapshot", "score", "verify", "status"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--live", type=Path, default=LIVE)
    args = parser.parse_args()
    now = datetime.now(KST)
    if args.command == "snapshot":
        snapshot(args.out, args.live, now)
    elif args.command == "score":
        score(args.data_dir, args.live, now)
    elif args.command == "verify":
        verify(args.live)
        print("ok")
    else:
        print(status().to_string(index=False))


if __name__ == "__main__":
    main()
