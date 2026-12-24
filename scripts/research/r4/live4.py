"""4차 실전 예측: 새 예측 기록, 공개 시각을 지키는 채점, 수정 통계 재채점, 누락·성능 저하 감지.

    python scripts/research/r4/live4.py build    --data-dir data --out out [--fm-python fm환경/bin/python]   # 오늘 자료로 now, short, base_monthly, uncertainty를 다시 만든다(약 3분)
    python scripts/research/r4/live4.py snapshot --data-dir data --out out   # 마지막 조사일의 예측을 덧붙인다
    python scripts/research/r4/live4.py score    --data-dir data             # 정답이 공개된 예측만 채점한다(2·3차 기록 포함)
    python scripts/research/r4/live4.py status                               # 누적 성능, 경고, 빠진 자료
    python scripts/research/r4/live4.py verify

- 2·3차 forecasts.jsonl은 읽기만 한다. 채점은 모두 round4/live/scores.jsonl에 덧붙인다.
- 채점하려면 (1) 오늘이 actual_available_at 이후이고 (2) 목표 기간의 자료가 다 들어왔고 (3) 월평균은 공식 월평균이 실제로 올라와 있어야 한다.
- 만든 때가 목표 기간이 끝난 뒤이거나, 쓴 자료의 공개일보다 앞서면 기록을 거부한다. 뒤늦게 만들어 넣을 수 없다.
- 화면과 운영 예측에는 아무것도 쓰지 않는다. 예약 실행은 등록하지 않았다(live/schedule.example.yml).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "r2"), str(Path(__file__).parents[1] / "r3")]
import daily as D  # noqa: E402
import live as L3  # noqa: E402
import official as O  # noqa: E402
import periods as P  # noqa: E402

ROOT = Path(__file__).parents[3]
LIVE = ROOT / "docs/research/round4/live"
OLD = {"R3": ROOT / "docs/research/round3/live/forecasts.jsonl", "R2": ROOT / "docs/research/round2/shadow/forecasts.jsonl"}
KST, VERSION = timezone(timedelta(hours=9)), "r4.1"
NAMES = {"onion": ("양파", "양파·햇양파"), "clove": ("깐마늘", "깐마늘(국산·대서)"), "bulb": ("통마늘", "피마늘 난지형"), "apple": ("사과", "후지(8월 쓰가루, 9·10월 홍로)"),
         "pear": ("배", "신고(8월 원황)"), "beef": ("한우", "거세"), "pork": ("돼지", "탕박")}
DAILY_NAME = {"onion": "onion", "garlic": "clove", "apple": "apple", "pear": "pear"}
ROLES = {"oper": "champion", "oper_monthly": "champion", "last": "baseline", "now_ridge": "challenger", "m_last": "challenger", "stack": "challenger", "gate": "shadow"}
TARGET = {"current_month": "current_month", "next_calendar_month": "next_calendar_month", "month_2": "month_2", "month_3": "month_3",
          "d7": "target_day_7", "d30": "target_day_30", "avg7": "next_7day_average", "avg30": "next_30day_average"}
FIELDS = ("forecast_id", "experiment_id", "origin", "commodity", "commodity_name", "variety", "grade", "region", "distribution_stage", "unit", "target",
          "target_definition", "target_period_start", "target_period_end", "model_role", "model_name", "model_version", "current_price", "predicted_price",
          "predicted_p10", "predicted_p50", "predicted_p90", "predicted_direction", "probability_up", "probability_flat", "probability_down", "risk_probability",
          "data_available_at", "issued_at", "actual_available_at", "evaluation_version", "prev_hash", "row_hash")
MIN_SCORED, DEGRADE, OVERDUE_DAYS = 8, 1.5, 10
MAX_AGE = 3  # 기준일에서 이보다 늦게 만든 일별 예측은 남기지 않는다(주말은 넘긴다). 뒤늦게 채워 넣는 일을 막는다
TOLERANCE = 5e-4  # 정답이 이보다 크게 바뀌면 수정으로 본다


def make(item: str, target: str, model: str, origin: date, period: P.Period, definition: str, available: date, issued: datetime, point: float, now: float,
         band: dict, version: str) -> dict:
    """point와 now, band의 p10~p90은 로그 가격이다."""
    issued_day = issued.astimezone(KST).date()
    if not origin <= available <= issued_day:
        raise ValueError(f"{item} {target}: 기준일 {origin}, 자료 공개일 {available}, 만든 날 {issued_day}의 순서가 맞지 않습니다")
    if issued_day > period.end:
        raise ValueError(f"{item} {target}: 목표 기간({period.end})이 끝난 뒤에는 예측을 남길 수 없습니다")
    level = lambda v: None if v is None or not np.isfinite(v) else round(float(np.exp(v)), 1)  # noqa: E731
    share = lambda k: None if not np.isfinite(band.get(k, np.nan)) else round(float(band[k]), 4)  # noqa: E731
    livestock = item in ("beef", "pork")
    return {"forecast_id": f"r4:{origin}:{item}:{target}:{model}", "experiment_id": f"R4-LIVE-{model}", "origin": str(origin), "commodity": item,
            "commodity_name": NAMES[item][0], "variety": NAMES[item][1], "grade": "등외 제외 평균" if livestock else "상품",
            "region": "전국(제주 제외)" if item == "pork" else "전국" if livestock else "5대 도시 평균", "distribution_stage": "도매시장 경락가" if livestock else "중도매",
            "unit": "원/kg", "target": target, "target_definition": definition, "target_period_start": str(period.start), "target_period_end": str(period.end),
            "model_role": ROLES[model], "model_name": model, "model_version": version, "current_price": level(now), "predicted_price": level(point),
            "predicted_p10": level(band.get("p10", np.nan)), "predicted_p50": level(band.get("p50", np.nan)), "predicted_p90": level(band.get("p90", np.nan)),
            "predicted_direction": P.direction(point - now), "probability_up": share("probability_up"), "probability_flat": share("probability_flat"),
            "probability_down": share("probability_down"), "risk_probability": share("risk_probability"), "data_available_at": str(available),
            "issued_at": issued.isoformat(timespec="seconds"), "actual_available_at": str(period.actual_available_at), "evaluation_version": VERSION}


def daily_rows(out: Path, last_days: dict[str, dict[str, pd.Timestamp]], issued: datetime, version: str) -> list[dict]:
    """양파·깐마늘·사과·배의 당월, 다음 달~석 달, 7·30일. 과거 시험과 같은 결과표에서 품목마다 마지막 조사일을 쓴다.

    last_days는 품목마다 {"any": 그 철 품종까지 본 마지막 조사일, "main": 주 품종의 마지막 조사일}. 8~10월에는 후지·신고 조사가 없어
    그 품목의 다음 달·7·30일 예측만 쉬고 나머지는 계속 남긴다.
    """
    now, short, band = (pd.read_parquet(out / f"{n}.parquet") for n in ("now", "short", "uncertainty"))
    band, rows, today = band[band.interval == "empirical"], [], issued.astimezone(KST).date()
    for name, days in last_days.items():
        n, m = now[now["item"] == name], short[(short["item"] == name) & short.target.isin(TARGET)]
        if n.date.max() != days["any"] or m.date.max() != days["main"]:
            raise ValueError(f"{name}: 결과표가 자료({days['any'].date()})와 맞지 않습니다. build를 먼저 돌리세요")
        for part, last, models in ((n.assign(target="current_month"), days["any"], ("oper", "now_ridge", "m_last")), (m, days["main"], ("oper", "last", "stack"))):
            if (today - last.date()).days > MAX_AGE:
                continue  # 조사가 끊긴 품목. missing()이 알린다
            b = band[(band["item"] == name) & (band.date == last)].set_index(["target", "method"])
            for r in part[part.date == last].itertuples():
                period = P.target_period(last.date(), TARGET[r.target])
                if period.end < today:
                    continue
                for model in models:
                    value = getattr(r, model)
                    if np.isfinite(value):
                        key = (r.target, model)
                        rows.append(make(DAILY_NAME[name], TARGET[r.target], model, last.date(), period, "official_month" if r.target in P.MONTH_TARGETS else "daily_mean",
                                         last.date(), issued, value, r.now, b.loc[key].to_dict() if key in b.index else {}, version))
    return rows


def monthly_rows(out: Path, published: pd.Period, issued: datetime, version: str) -> list[dict]:
    """일곱 가격의 1~13개월 운영 예측(이듬해 12월까지의 연말 고정 예측 포함)과 돼지 계절 이탈 후보."""
    d = pd.read_parquet(out / "base_monthly.parquet")
    d = d.assign(cut=pd.PeriodIndex(d.cut, freq="M"), month=pd.PeriodIndex(d.month, freq="M"))
    last, this = d.cut.max(), pd.Period(issued.astimezone(KST).date(), freq="M")
    if last != published:
        raise ValueError(f"월 예측표는 {last}까지인데 월 가격은 {published}까지 나왔습니다. build를 먼저 돌리세요")
    if (this - last).n > 2:
        raise ValueError(f"월 가격이 {last}에서 멈췄습니다. 묵은 값으로 새 예측을 남기지 않습니다")
    d["error"] = d.actual - d.oper
    # 보통 다음 달 3일에 나온다. 더 일찍 받았으면 받은 날(만든 날)을 공개일로 적는다
    released = min((last + 1).start_time.date() + timedelta(days=P.MONTHLY_RELEASE_DAY - 1), issued.astimezone(KST).date())
    old = d[(d.cut < last) & (d.month >= last - 60)].dropna(subset=["error"])
    rows, flat = [], np.log(1.03)
    gate = pd.read_parquet(out / "deviation.parquet").query("series == 'pork' and cut == @last_text", local_dict={"last_text": str(last)}).set_index("h").gate
    for r in d[(d.cut == last) & (d.month >= this)].itertuples():
        e = np.sort(old[(old.series == r.series) & (old.h - r.h).abs().le(1)].error.to_numpy())
        month = P.Period("", r.month.start_time.date(), r.month.end_time.date(), (r.month + 1).start_time.date() + timedelta(days=P.MONTHLY_RELEASE_DAY - 1))
        models = {"oper_monthly": r.oper, "last": r.last} | ({"gate": gate[r.h]} if r.series == "pork" and r.h in gate.index else {})
        for m, value in models.items():
            if not np.isfinite(value):
                continue
            band = {}
            if m == "oper_monthly" and len(e) >= 40:
                move = value + e - r.last
                band = dict(zip(("p10", "p50", "p90"), value + np.quantile(e, (0.1, 0.5, 0.9)))) | {
                    "probability_up": (move > flat).mean(), "probability_down": (move < -flat).mean(), "probability_flat": (np.abs(move) <= flat).mean(),
                    "risk_probability": (np.abs(np.expm1(-e)) > 0.10).mean()}
            rows.append(make(r.series, f"month:{r.month}", m, last.end_time.date(), month, "official_month", released, issued, value, r.last, band, version))
    return rows


def prices(data_dir: Path) -> tuple[dict, dict]:
    """(일별 로그 가격, 공식 월평균 로그 가격). 월평균은 원자료에 올라온 달만 있다."""
    from base_monthly import carried, prices as monthly

    m = monthly(data_dir)
    m["bulb"] = m["bulb"].drop(list(carried(data_dir)), errors="ignore")
    # 3차의 정의: 주 품종 도시 평균(기하). 4차의 정의: 공식 집계(산술). 저마다 만들 때의 정의로 채점한다
    return ({"R3": {DAILY_NAME[i]: D.load(data_dir, i).price for i in D.SERIES}, "R4": {DAILY_NAME[i]: np.log(O.series(data_dir, i)[O.group_of(i, 1)]) for i in D.SERIES}}, m)


NO_SURVEY = "목표일과 그 뒤 사흘에 조사가 없어 채점하지 않음"


def actual(row: dict, daily: dict[str, pd.Series], monthly: dict[str, pd.Series], today: date) -> tuple[float | None, str]:
    """(정답, 이유). 정답이 아직 공개되지 않았으면 None."""
    if today < date.fromisoformat(row["actual_available_at"]):
        return None, "공개 전"
    if row.get("target_definition") == "official_month":
        month, s = pd.Period(row["target_period_start"][:7], freq="M"), monthly.get(row["commodity"], pd.Series(dtype=float))
        return (float(np.exp(s[month])), "") if month in s.index and np.isfinite(s[month]) else (None, "공식 월평균이 아직 없음")
    price = daily.get(row["commodity"])
    if price is None or price.empty:
        return None, "자료 없음"
    if price.index[-1] < pd.Timestamp(row["target_period_end"]):
        return None, "목표 기간의 자료가 다 들어오지 않음"
    if row["target"].startswith("next_"):  # 7·30일 평균
        inside = price[pd.Timestamp(row["target_period_start"]):pd.Timestamp(row["target_period_end"])]
        least = 3 if "7day" in row["target"] else 15
        return (float(np.exp(inside).mean()), "") if len(inside) >= least else (None, "조사일이 모자람")
    end = pd.Timestamp(row["target_period_end"])
    if price.index[-1] > end + pd.Timedelta(days=D.MAX_WAIT) and price[end:end + pd.Timedelta(days=D.MAX_WAIT)].empty:
        return None, NO_SURVEY
    a = L3.actual(price, row)
    return (a, "") if a is not None else (None, "목표 기간의 자료가 다 들어오지 않음")


def adapt(row: dict, source: str) -> dict | None:
    """2·3차 줄을 채점에 쓸 모양으로 읽는다. 원본은 고치지 않는다."""
    if source == "R4":
        return {**row, "source": source}
    row = dict(row)
    if source == "R2":
        name = P.R2_NAMES.get(row["target_period"])
        if name is None or row["predicted_price"] is None:
            return None
        period = P.target_period(date.fromisoformat(row["data_cutoff_at"]), name)
        row |= {"target": name, "target_period_start": str(period.start), "target_period_end": str(period.end), "actual_available_at": str(period.actual_available_at),
                "model_name": row["model_id"], "current_price": None}
    row["commodity"] = DAILY_NAME.get(row["commodity"], row["commodity"])
    return {**row, "source": source, "target_definition": "daily_mean", "issued_at": row["forecast_created_at"], "origin": row["data_cutoff_at"]}


def everything() -> list[dict]:
    rows = [("R4", r) for r in L3.read(LIVE / "forecasts.jsonl")] + [(s, r) for s, path in OLD.items() for r in L3.read(path)]
    return [a for s, r in rows if (a := adapt(r, s))]


def evaluate(f: dict, a: float) -> dict:
    hit = None
    if f.get("current_price"):
        side = P.direction(np.log(a / f["current_price"]))
        hit = side == P.direction(np.log(f["predicted_price"] / f["current_price"]))
    low, high = f.get("predicted_p10"), f.get("predicted_p90")
    return {"ape_pct": round(abs(f["predicted_price"] / a - 1) * 100, 3), "direction_hit": hit, "inside_80": None if low is None or high is None else bool(low <= a <= high)}


def score(forecasts: list[dict], old: list[dict], daily: dict, monthly: dict, now: datetime) -> tuple[list[dict], list[dict]]:
    """(새 채점 줄, 아직 채점하지 못한 줄). 정답이 고쳐지면 revision을 올린 줄을 더한다."""
    today, latest = now.astimezone(KST).date(), {}
    for s in old:
        latest[s["forecast_id"]] = s
    new, waiting = [], []
    for f in forecasts:
        a, why = actual(f, daily["R4" if f["source"] == "R4" else "R3"], monthly, today)
        if a is None:
            waiting.append({"forecast_id": f["forecast_id"], "actual_available_at": f["actual_available_at"], "why": why})
            continue
        before = latest.get(f["forecast_id"])
        if before and abs(before["actual_price"] / a - 1) < TOLERANCE:
            continue
        new.append({"forecast_id": f["forecast_id"], "source": f["source"], "revision": before["revision"] + 1 if before else 0, "scored_at": now.isoformat(timespec="seconds"),
                    "actual_price": round(a, 1), "revised_from": before["actual_price"] if before else None, **evaluate(f, a), "evaluation_version": VERSION})
    return new, waiting


def append(path: Path, rows: list[dict]) -> int:
    """해시 사슬을 이어 덧붙인다. 앞 줄이 고쳐졌으면 멈춘다. scores는 forecast_id와 revision이 함께 열쇠다."""
    old = L3.read(path)
    L3.verify(old)
    key = lambda r: (r["forecast_id"], r.get("revision", 0))  # noqa: E731
    seen, before, lines = {key(r) for r in old}, old[-1]["row_hash"] if old else "", []
    for row in rows:
        if key(row) in seen:
            continue
        row = {**row, "prev_hash": before}
        row["row_hash"] = before = L3.digest(row)
        seen.add(key(row))
        lines.append(json.dumps(row, ensure_ascii=False) + "\n")
    if lines:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write("".join(lines))
    return len(lines)


def missing(forecasts: list[dict], scores: list[dict], days: dict[str, pd.DatetimeIndex], today: date, closed: frozenset = frozenset()) -> list[str]:
    """빠진 예측일과 늦은 채점. days는 품목마다 조사가 있던 날."""
    out, mine = [], pd.DataFrame([f for f in forecasts if f["source"] == "R4" and not f["target"].startswith("month:")])
    for item, d in days.items():
        if (today - d[-1].date()).days > 5:
            out.append(f"{NAMES[item][0]}: 일별 자료가 {d[-1].date()}에서 멈춤")
        if len(mine):
            got = set(mine[mine.commodity == item].origin)
            if got:
                gap = [str(t.date()) for t in d[d > pd.Timestamp(min(got))] if str(t.date()) not in got]
                if gap:
                    out.append(f"{NAMES[item][0]}: 조사는 있었으나 예측을 남기지 않은 날 {len(gap)}일({gap[0]}~{gap[-1]})")
    done = {s["forecast_id"] for s in scores} | closed
    late = [f for f in forecasts if f["forecast_id"] not in done and (today - date.fromisoformat(f["actual_available_at"])).days > OVERDUE_DAYS]
    if late:
        out.append(f"정답 공개 예정일이 {OVERDUE_DAYS}일 넘게 지났으나 채점되지 않은 예측 {len(late)}건")
    return out


def performance(forecasts: list[dict], scores: list[dict], expected: dict[str, float]) -> pd.DataFrame:
    f = pd.DataFrame(forecasts)
    f["group"] = np.where(f.target.str.startswith("month:"), "month_ahead", f.target)
    s = pd.DataFrame(scores, columns=["forecast_id", "revision", "ape_pct", "direction_hit", "inside_80"])
    f = f.merge(s.sort_values("revision").drop_duplicates("forecast_id", keep="last"), on="forecast_id", how="left")
    t = f.groupby(["source", "commodity", "group", "model_name"]).agg(
        forecasts=("forecast_id", "size"), scored=("ape_pct", "count"), live_mape=("ape_pct", "mean"), hit=("direction_hit", lambda x: x.dropna().astype(float).mean()),
        coverage80=("inside_80", lambda x: x.dropna().astype(float).mean()), revised=("revision", lambda x: int((x > 0).sum()))).reset_index()
    t["backtest_mape"] = [expected.get(f"{c}:{g}:{m}", np.nan) for c, g, m in zip(t.commodity, t.group, t.model_name)]
    bad = (t.scored >= MIN_SCORED) & (t.live_mape > DEGRADE * t.backtest_mape)
    narrow = (t.scored >= 20) & (t.coverage80 < 0.6)
    t["warning"] = np.select([bad & narrow, bad, narrow], ["DEGRADED, NARROW", "DEGRADED", "NARROW"], "")
    return t


def expected_errors(out: Path) -> dict[str, float]:
    """과거 시험 오차(2022~2026). 성능 저하 경고의 기준."""
    got = {}
    ape = lambda p, a: (np.exp(p - a) - 1).abs() * 100  # noqa: E731
    for name, models in (("now", ("oper", "now_ridge", "m_last")), ("short", ("oper", "last", "stack"))):
        d = pd.read_parquet(out / f"{name}.parquet")
        d = d.assign(target="current_month") if name == "now" else d[d.target.isin(TARGET)]
        d = d[d.date.dt.year.between(2022, 2026)]
        for m in models:
            for (i, t), v in ape(d[m], d.actual).groupby([d["item"], d.target]).mean().items():
                if np.isfinite(v):
                    got[f"{DAILY_NAME[i]}:{TARGET[t]}:{m}"] = round(float(v), 3)
    b = pd.read_parquet(out / "base_monthly.parquet")
    b = b[b.month.str[:4].astype(int).between(2022, 2026)]
    for m, col in (("oper_monthly", "oper"), ("last", "last")):
        got |= {f"{s}:month_ahead:{m}": round(float(v), 3) for s, v in ape(b[col], b.actual).groupby(b.series).mean().items()}
    return got


def seal(folder: Path = LIVE) -> None:
    """줄 수와 마지막 해시를 따로 남긴다. 끝 줄을 지우거나 사슬을 통째로 다시 계산해도 드러난다."""
    head = {n: {"rows": len(r), "last_hash": r[-1]["row_hash"] if r else ""} for n in ("forecasts", "scores") for r in [L3.read(folder / f"{n}.jsonl")]}
    (folder / "head.json").write_text(json.dumps(head, indent=1) + "\n", encoding="utf-8")


def check(folder: Path = LIVE) -> None:
    """채점과 기록 전에 부른다. 사슬이 끊겼거나 head.json과 다르면 멈춘다."""
    path = folder / "head.json"
    head = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for n in ("forecasts", "scores"):
        rows = L3.read(folder / f"{n}.jsonl")
        L3.verify(rows)
        known = head.get(n, {"rows": 0, "last_hash": ""})
        if len(rows) != known["rows"] or (rows[-1]["row_hash"] if rows else "") != known["last_hash"]:
            raise ValueError(f"{n}.jsonl이 마지막으로 봉한 상태와 다릅니다({len(rows)}줄, 봉할 때 {known['rows']}줄)")


def code_version() -> str:
    """연구 코드의 커밋. 커밋하지 않은 고침이 있으면 +dirty를 붙인다."""
    dirty = subprocess.run(["git", "status", "--porcelain", "scripts/research", "src"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    return L3.version() + ("+dirty" if dirty else "")


def build(data_dir: Path, out: Path, fm_python: str) -> None:
    """일별 표는 늘, 월 표는 새 달 가격이 나왔을 때만 다시 만든다. 월 표의 Chronos-2는 fm_python 환경에서 돈다."""
    here, run = Path(__file__).parent, lambda *a, python=sys.executable: subprocess.run([python, *map(str, a)], check=True)
    data = ("--data-dir", data_dir, "--out", out)
    (out / "oper4.parquet").unlink(missing_ok=True)  # 운영 값도 오늘 자료로 다시 만든다
    for name in ("now", "short"):
        run(here / f"{name}.py", *data)
    run(here / "uncertainty.py", "--out", out)
    table = out / "base_monthly.parquet"
    if not table.exists() or pd.Period(pd.read_parquet(table).cut.max(), "M") != last_month(data_dir):
        run(here / "base_monthly.py", *data, "--series-only")
        run(here / "fm.py", "--series", out / "monthly_series.parquet", "--out", out, "--models", "chronos2", python=fm_python)
        run(here / "base_monthly.py", *data)
        run(here / "monthly4.py", *data)


def last_month(data_dir: Path) -> pd.Period:
    """일곱 가격이 모두 나온 마지막 달."""
    from base_monthly import prices as monthly

    return min(s.index[-1] for s in monthly(data_dir).values())


def survey_days(data_dir: Path) -> dict[str, dict[str, pd.Timestamp]]:
    return {i: {"any": max(s.index[-1] for s in O.series(data_dir, i).values()), "main": O.series(data_dir, i)[O.group_of(i, 1)].index[-1]} for i in O.ITEMS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "snapshot", "score", "status", "verify"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fm-python", default=sys.executable, help="Chronos-2가 깔린 파이썬")
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    if args.command == "build":
        return build(args.data_dir, args.out, args.fm_python)
    if args.command != "status":
        check()
    if args.command == "snapshot":
        version = code_version()
        rows = daily_rows(args.out, survey_days(args.data_dir), now, version) + monthly_rows(args.out, last_month(args.data_dir), now, version)
        for r in rows:
            assert set(r) | {"prev_hash", "row_hash"} == set(FIELDS)
        print(f"덧붙인 예측 {append(LIVE / 'forecasts.jsonl', rows)}건 (만든 것 {len(rows)}건)")
        seal()
        (LIVE / "expected.json").write_text(json.dumps(expected_errors(args.out), ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return None
    if args.command == "verify":
        L3.verify(L3.read(OLD["R3"]))
        for path in (LIVE / "forecasts.jsonl", LIVE / "scores.jsonl", OLD["R3"]):
            rows = L3.read(path)
            print(f"{path.relative_to(ROOT)}: {len(rows)}줄, 고친 흔적 없음")
        return None
    forecasts, scores = everything(), L3.read(LIVE / "scores.jsonl")
    if args.command == "score":
        daily, monthly = prices(args.data_dir)
        new, waiting = score(forecasts, scores, daily, monthly, now)
        print(f"채점 {append(LIVE / 'scores.jsonl', new)}건, 기다리는 예측 {len(waiting)}건")
        seal()
        print(pd.Series([w["why"] for w in waiting]).value_counts().to_string())
        warn = missing(forecasts, scores + new, {i: s.index for i, s in daily["R4"].items()}, now.astimezone(KST).date(),
                       frozenset(w["forecast_id"] for w in waiting if w["why"] == NO_SURVEY))
        (LIVE / "warnings.txt").write_text("\n".join(warn) + "\n" if warn else "경고 없음\n", encoding="utf-8")
        print("\n".join(warn) or "경고 없음")
        return None
    path = LIVE / "expected.json"
    t = performance(forecasts, scores, json.loads(path.read_text(encoding="utf-8")) if path.exists() else {})
    t.to_csv(LIVE / "status.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
