"""실전 예측 기록: 운영(champion), 통과 후보(challenger), 지켜보는 후보(shadow)의 예측을 만든 때에 남기고 정답이 나오면 채점한다.

    python scripts/research/r3/live.py snapshot --data-dir data [--new dl]     # 오늘 자료로 예측을 덧붙인다
    python scripts/research/r3/live.py score --data-dir data [--new dl]        # 정답이 나온 예측을 채점한다
    python scripts/research/r3/live.py status                                  # 요약과 성능 저하 경고

- forecasts.jsonl은 덧붙이기만 한다. 줄마다 앞 줄의 해시를 넣어 지난 예측을 고치면 verify가 멈춘다.
- 채점은 scores.jsonl에 따로 적는다. 통계가 고쳐져 정답이 바뀌면 지우지 않고 revision을 올려 새 줄을 덧붙인다.
- 같은 자료로 두 번 돌려도 새 줄이 생기지 않는다(forecast_id가 같다).
- 화면과 운영 예측에는 아무것도 쓰지 않는다. 예약 실행은 등록하지 않았다(live/README.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r2"))
sys.path.insert(0, str(Path(__file__).parent))
import daily as D  # noqa: E402
import monthly_mix as M  # noqa: E402
import operational as O  # noqa: E402
import periods as P  # noqa: E402
import short_term as S  # noqa: E402

ROOT = Path(__file__).parents[3]
LIVE = ROOT / "docs/research/round3/live"
NAMES = {"onion": ("양파", "양파 상품"), "garlic": ("깐마늘", "깐마늘(국산·대서) 상품"), "apple": ("사과", "후지 상품"), "pear": ("배", "신고 상품"),
         "pork": ("돼지", "탕박 등외 제외(제주 제외)"), "beef": ("한우", "거세 등외 제외")}
# 품목·예측 대상마다 기록할 모델과 역할. 판정은 MODEL_EVALUATION.md에 있다
ROLES = {"oper": "champion", "mtd": "challenger", "mix50": "challenger", "blend": "shadow", "last": "baseline", "ridge_heads": "shadow"}
PLAN = {("mtd", "current_month"): ("onion", "garlic", "pear", "apple"),
        ("mix50", "next_calendar_month"): ("onion", "garlic", "apple"), ("mix50", "month_2"): ("garlic",)}
FIELDS = ("forecast_id", "model_role", "model_name", "model_version", "commodity", "commodity_name", "product", "price_type", "unit",
          "target", "forecast_created_at", "prediction_origin", "last_observation_at", "data_cutoff_at", "target_period_start",
          "target_period_end", "actual_available_at", "predicted_price", "current_price", "predicted_direction", "input_hash",
          "prev_hash", "row_hash")
DEGRADE = 1.5  # 실전 MAPE가 과거 시험 값의 이 배수를 넘으면 경고한다
MIN_SCORED = 8


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def digest(row: dict) -> str:
    body = json.dumps({k: v for k, v in row.items() if k != "row_hash"}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


def verify(rows: list[dict]) -> None:
    before = ""
    for n, row in enumerate(rows, 1):
        if row["prev_hash"] != before or row["row_hash"] != digest(row):
            raise ValueError(f"{n}번째 예측이 만든 뒤에 바뀌었습니다: {row['forecast_id']}")
        before = row["row_hash"]


def append(path: Path, new: list[dict]) -> int:
    """이미 있는 forecast_id는 다시 쓰지 않는다. 앞 예측이 바뀌었으면 아무것도 쓰지 않고 멈춘다."""
    old = read(path)
    verify(old)
    seen, before, lines = {r["forecast_id"] for r in old}, old[-1]["row_hash"] if old else "", []
    for row in new:
        if row["forecast_id"] in seen:
            continue
        row = {**row, "prev_hash": before}
        row["row_hash"] = before = digest(row)
        seen.add(row["forecast_id"])
        lines.append(json.dumps(row, ensure_ascii=False))
    if lines:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return len(lines)


def version() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_row(model: str, item: str, target: str, origin: pd.Timestamp, last_seen: pd.Timestamp, value: float, now: float,
             inputs: str, created: str, unit: str = "원/kg") -> dict:
    period = P.target_period(origin.date(), target)
    move = value - now
    row = {"forecast_id": f"{origin.date()}:{item}:{target}:{model}", "model_role": ROLES[model], "model_name": model,
           "model_version": version(), "commodity": item, "commodity_name": NAMES[item][0], "product": NAMES[item][1],
           "price_type": "도매(5대 도시 중도매 평균)" if item not in ("pork", "beef") else "도매시장 경락가", "unit": unit, "target": target,
           "forecast_created_at": created, "prediction_origin": str(origin.date()), "last_observation_at": str(last_seen.date()),
           "data_cutoff_at": str(last_seen.date()), "target_period_start": str(period.start), "target_period_end": str(period.end),
           "actual_available_at": str(period.actual_available_at), "predicted_price": round(float(np.exp(value)), 1),
           "current_price": round(float(np.exp(now)), 1), "predicted_direction": P.direction(move), "input_hash": inputs}
    return row


def crop_rows(data_dir: Path, created: str) -> list[dict]:
    """양파·깐마늘·사과·배: 운영 값, 이번 달 추정(mtd), 반반 결합(mix50), 일별 모델, 현재 가격."""
    days = {i: D.load(data_dir, i) for i in D.SERIES}
    origin = min(d.index[-1] for d in days.values())
    table = O.table(data_dir, first=origin.to_period("M") - 2)
    rows = []
    for target, k in M.TARGETS.items():
        frames = {i: M.frame(d[:origin], i, target) for i, d in days.items()}
        p = S.run_target(frames, target, first=origin.year, last=origin.year)
        for item, d in days.items():
            g = p[(p["item"] == item) & (p.date == origin)]
            oper = O.by_date(table, item, k, pd.DatetimeIndex([origin]))
            if g.empty:
                continue
            now, blend = float(g.now.iloc[0]), float(g.blend.iloc[0])
            inputs = hashlib.sha256(d.price[:origin].round(6).to_json().encode()).hexdigest()[:12]
            values = {"last": now, "blend": blend}
            if np.isfinite(oper.oper.iloc[0]) and bool(oper.shown.iloc[0]):
                values |= {"oper": float(oper.oper.iloc[0]), "mix50": (float(oper.oper.iloc[0]) + blend) / 2}
            if k == 0:
                values["mtd"] = float(M.month_to_date(d.price[:origin]).mtd.iloc[-1])
            for model, value in values.items():
                if model in ("mtd", "mix50") and item not in PLAN.get((model, target), ()):
                    continue
                rows.append(make_row(model, item, target, origin, d.index[d.index <= origin][-1], value, now, inputs, created))
    return rows


def livestock_rows(data_dir: Path, new: Path, created: str) -> list[dict]:
    """돼지·한우: 현재 가격과 릿지(경매 마릿수 포함)의 7·30일 뒤, 다음 달 평균. 판정이 나지 않아 shadow다."""
    import livestock_r3 as L

    rows = []
    kill = pd.read_csv(data_dir / "raw/kmta/slaughter.csv")
    kill.index = pd.PeriodIndex(kill.month, freq="M")
    for item in ("pork", "beef"):
        if not (new / item).exists():
            continue
        old, fresh = L.series(L.raw(data_dir / "raw/ekape_auction" / item), item), L.series(L.raw(new / item), item)
        s = kill["pork" if item == "pork" else "hanwoo"]
        xo, xn, origin = L.features(old, s), L.features(fresh, s), fresh.index[-1]
        go, gn = D.targets(old.price), D.targets(fresh.price)
        inputs = hashlib.sha256(fresh.price.round(6).to_json().encode()).hexdigest()[:12]
        cols, now = L.SETS["ridge_heads"], float(fresh.price.iloc[-1])
        for target, name in (("d7", "target_day_7"), ("d30", "target_day_30"), ("next_month", "next_calendar_month")):
            yo, yn = (go[target] - old.price).to_numpy(), (gn[target] - fresh.price).to_numpy()
            seen = np.isfinite(yn) & (D.target_end(fresh.index, target) < origin)
            x = np.vstack([xo.loc[np.isfinite(yo), cols].to_numpy(), xn.loc[seen, cols].to_numpy()])
            move = S.ridge_fit(x, np.concatenate([yo[np.isfinite(yo)], yn[seen]]))(xn[cols].to_numpy()[-1:])[0]
            for model, value in (("last", now), ("ridge_heads", now + float(move))):
                rows.append(make_row(model, item, name, origin, origin, value, now, inputs, created))
    return rows


def actual(price: pd.Series, row: dict) -> float | None:
    """예측 대상의 실제 값(원/kg). 아직 다 나오지 않았으면 None."""
    start, end = pd.Timestamp(row["target_period_start"]), pd.Timestamp(row["target_period_end"])
    if row["target"].startswith("target_day"):
        v = D.at_or_after(price, pd.DatetimeIndex([end]))[0]
        return float(np.exp(v)) if np.isfinite(v) else None
    inside = price[start:end]
    if price.index[-1] <= end or len(inside) < M.MIN_DAYS:
        return None
    return float(np.exp(inside).mean())


def score(data_dir: Path, new: Path | None, today: str) -> int:
    forecasts, old = read(LIVE / "forecasts.jsonl"), read(LIVE / "scores.jsonl")
    verify(forecasts)
    latest = {}
    for s in old:
        latest[s["forecast_id"]] = s
    prices = {i: D.load(data_dir, i).price for i in D.SERIES}
    if new:
        import livestock_r3 as L

        prices |= {i: L.series(L.raw(new / i), i).price for i in ("pork", "beef") if (new / i).exists()}
    lines = []
    for f in forecasts:
        if f["commodity"] not in prices:
            continue
        a = actual(prices[f["commodity"]], f)
        before = latest.get(f["forecast_id"])
        if a is None or (before and abs(before["actual_price"] / a - 1) < 5e-4):
            continue
        move = np.log(a / f["current_price"])
        lines.append({"forecast_id": f["forecast_id"], "revision": (before["revision"] + 1) if before else 0, "scored_at": today,
                      "actual_price": round(a, 1), "ape_pct": round(abs(f["predicted_price"] / a - 1) * 100, 3),
                      "actual_direction": P.direction(move), "direction_hit": P.direction(move) == f["predicted_direction"],
                      "revised_from": before["actual_price"] if before else None})
    if lines:
        with (LIVE / "scores.jsonl").open("a", encoding="utf-8") as out:
            out.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    return len(lines)


def status() -> pd.DataFrame:
    """모델·품목·예측 대상마다 쌓인 예측 수, 채점 수, 실전 MAPE, 과거 시험 값, 경고."""
    f = pd.DataFrame(read(LIVE / "forecasts.jsonl"))
    if f.empty:
        return f
    s = pd.DataFrame(read(LIVE / "scores.jsonl"))
    if not s.empty:
        s = s.sort_values("revision").drop_duplicates("forecast_id", keep="last")
        f = f.merge(s, on="forecast_id", how="left")
    else:
        f = f.assign(ape_pct=np.nan, direction_hit=np.nan, revision=np.nan)
    expected = json.loads((LIVE / "expected.json").read_text(encoding="utf-8")) if (LIVE / "expected.json").exists() else {}
    g = f.groupby(["commodity", "target", "model_role", "model_name"])
    t = g.agg(forecasts=("forecast_id", "size"), scored=("ape_pct", "count"), live_mape=("ape_pct", "mean"),
              revised=("revision", lambda x: int((x > 0).sum())), first=("prediction_origin", "min"), last=("prediction_origin", "max")).reset_index()
    t["backtest_mape"] = [expected.get(f"{c}:{k}:{m}") for c, k, m in zip(t.commodity, t.target, t.model_name)]
    t["warning"] = np.where((t.scored >= MIN_SCORED) & (t.live_mape > DEGRADE * t.backtest_mape.astype(float)), "DEGRADED", "")
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("snapshot", "score", "status", "verify"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--new", type=Path, help="최근 축산 일별 자료 폴더(pork, beef)")
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    if args.command == "snapshot":
        created = now.isoformat(timespec="seconds")
        rows = crop_rows(args.data_dir, created) + (livestock_rows(args.data_dir, args.new, created) if args.new else [])
        print(f"덧붙인 예측 {append(LIVE / 'forecasts.jsonl', rows)}건 (만든 것 {len(rows)}건)")
    elif args.command == "score":
        print(f"채점 {score(args.data_dir, args.new, str(now.date()))}건")
    elif args.command == "verify":
        rows = read(LIVE / "forecasts.jsonl")
        verify(rows)
        print(f"예측 {len(rows)}건, 고친 흔적 없음")
    else:
        t = status()
        t.to_csv(LIVE / "status.csv", index=False)
        print(t.to_string())


if __name__ == "__main__":
    main()
