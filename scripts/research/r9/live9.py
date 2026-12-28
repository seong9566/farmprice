"""9차 실전 운용: 자료가 새것인지 보고, 빠짐과 이상을 찾고, 예측을 적고, 정답이 나온 1~9차 기록을 채점하고, 성능이 나빠지면 알린다.

    python scripts/research/r9/live9.py status --work out/r9 --r8 out/r8                  # 자료 상태(관측일, 공개일, 며칠 지났나). 멈춰야 하면 끝 코드 2
    python scripts/research/r9/live9.py record --work out/r9 --r8 out/r8 --to docs/research/round9/live     # forecasts.jsonl 에 덧붙임(기존 줄은 절대 바꾸지 않음)
    python scripts/research/r9/live9.py score  --work out/r9 --r8 out/r8 --docs docs/research --to docs/research/round9/live   # scored.csv, live_summary.csv, 끝 코드 3이면 성능 저하

예약 실행은 등록하지 않았다. 등록할 때 쓸 예시는 docs/research/round9/live/schedule.example.yml 이다(현성 승인 뒤에만).

날짜의 뜻
  observed_at      마지막 조사일(관측일)             published_at     그 값이 공개된 것으로 보는 날(관측일 다음 날)
  collected_at     우리가 마지막으로 받은 때           issued_at        예측을 낸 때(발행일)
  target_start/end 목표 기간                         scoreable_from   정답이 공개되어 채점할 수 있는 첫날
'7일 뒤'는 관측일이 아니라 **발행일**에서 7일 뒤다. 자료가 며칠 묵었으면 그만큼 더 먼 예측이 되므로 앞뒤 기간 예측을 이어서(로그 가격의 직선 보간) 구한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

KST = timezone(timedelta(hours=9))
SPAN = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30}
AVG = {"a7": 7, "a30": 30}
MON = {"m0": 0, "m1": 1, "m2": 2, "m3": 3, "m6": 6, "m12": 12}
LABEL = {"d1": "1일 뒤", "d3": "3일 뒤", "d7": "7일 뒤", "d14": "14일 뒤", "d30": "30일 뒤", "a7": "앞으로 7일 평균", "a30": "앞으로 30일 평균", "m0": "이번 달 평균", "m1": "다음 달 평균", "m2": "2개월 뒤 달 평균",
         "m3": "3개월 뒤 달 평균", "m6": "6개월 뒤 달 평균", "m12": "12개월 뒤 달 평균"}
FRESH, STOP = 4, 10  # 관측일이 이보다 오래되면 '묵음' 표시, '발행 중단'
OFF_SEASON = 45  # 이보다 오래 조사가 없으면 비출하기로 보고 예측하지 않는다
WORSE = 1.5  # 실전 오차가 백테스트의 이 배수를 넘으면 성능 저하로 본다(채점 달 3개 이상일 때)


def now_kst() -> datetime:
    return datetime.now(KST)


def status(series: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """줄마다 관측일, 지난 날수, 빠진 조사일, 이상값, 판정."""
    rows = []
    for key, g in series.groupby("key"):
        x = g.set_index("date").x.sort_index()
        last = x.index[-1]
        age = (today - last).days
        step = x.diff().abs()
        usual = step.iloc[-250:].median() + 1e-4
        recent = step.iloc[-5:].max()
        due = pd.bdate_range(max(x.index[0], last - pd.Timedelta(days=28)), last)
        missing = len(due) - x.index.isin(due).sum()
        odd = recent > max(12 * usual, 0.35)
        state = "비출하기" if age > OFF_SEASON else "중단" if age > STOP else "이상값 확인" if odd else "묵음" if age > FRESH else "정상"
        rows.append({"key": key, "observed_at": last.date(), "published_at": (last + pd.Timedelta(days=1)).date(), "age_days": age, "missing_28d": int(missing), "last_jump_pct": np.expm1(recent) * 100, "state": state})
    return pd.DataFrame(rows)


def at_day(v: dict[int, float], h: float) -> tuple[float, bool]:
    """관측일에서 h일 뒤의 예상 로그 변화. 아는 기간 사이는 잇고, 30일을 넘으면 30일 값을 쓰며 그렇다고 표시한다."""
    hs = sorted(k for k in v if np.isfinite(v[k]))
    xs, ys = np.array([0, *hs], float), np.array([0.0, *[v[k] for k in hs]])
    return float(np.interp(h, xs, ys)), h > hs[-1]


def make(e: pd.DataFrame, st: pd.DataFrame, meta: pd.DataFrame, acc: pd.DataFrame, issued: datetime, version: str) -> list[dict]:
    """e: 줄마다 마지막 관측일의 9차 예측(now 대비 로그 변화 r9)."""
    today = pd.Timestamp(issued.date())
    out = []
    for key, g in e.groupby("key"):
        s = st.loc[key]
        if s.state in ("중단", "비출하기", "이상값 확인"):
            continue
        now, obs = g.now.iat[0], pd.Timestamp(s.observed_at)
        gap = (today - obs).days
        v = dict(zip(g.target, g.r9))
        got = {}
        for t, h in SPAN.items():
            y, far = at_day({SPAN[k]: v[k] for k in SPAN if k in v}, h + gap)
            got[t] = (y, today + pd.Timedelta(days=h), today + pd.Timedelta(days=h), far)
        for t, n in AVG.items():
            days = [at_day({SPAN[k]: v[k] for k in SPAN if k in v}, j + gap)[0] for j in range(1, n + 1)]
            got[t] = (float(np.log(np.mean(np.exp(days)))), today + pd.Timedelta(days=1), today + pd.Timedelta(days=n), n + gap > 30)
        shift = (today.year - obs.year) * 12 + today.month - obs.month
        for t, k in MON.items():
            src = next((c for c, m in MON.items() if m == k + shift), None)
            if src in v:
                goal = today.to_period("M") + k
                got[t] = (v[src], goal.start_time, goal.end_time.normalize(), False)
        for t, (y, a, b, far) in got.items():
            if not np.isfinite(y):
                continue
            state = "순수 미래" if a > today else "일부 경과"
            r = {"research_round": "R9", "series": key, "name": meta.ko[key], "unit": "원/" + ("kg" if str(meta.unit[key]).startswith("kg") else str(meta.unit[key])),
                 "price_stage": "경락가" if meta["cat"][key] == "live" else f"도매가(중도매인 판매가격, 조사 도시 {meta.cities[key] if 'cities' in meta else '?'}곳 평균)", "model_name": "r9", "model_version": version,
                 "observed_at": str(s.observed_at), "published_at": str(s.published_at), "issued_at": issued.isoformat(timespec="seconds"), "data_age_days": gap, "data_state": s.state,
                 "target_name": t, "target_label": LABEL[t], "target_start": str(a.date()), "target_end": str(b.date()), "scoreable_from": str((b + pd.Timedelta(days=4)).date()),
                 "current_price": round(float(np.exp(now)), 1), "predicted_price": round(float(np.exp(now + y)), 1), "beyond_30d": bool(far), "future_status": state}
            m = acc.get((key, t))
            if t in SPAN and m is not None:  # 자료가 묵은 만큼 더 먼 예측이므로 그 거리의 과거 오차를 적는다
                hs = [h for k, h in SPAN.items() if (key, k) in acc]
                m = np.interp(SPAN[t] + gap, hs, [acc[(key, k)] for k in SPAN if (key, k) in acc])
                r["effective_days_ahead"] = SPAN[t] + gap
            r["backtest_mape_pct"] = None if m is None else round(float(m), 2)
            r["forecast_id"] = f"r9:{today.date()}:{r['observed_at']}:{key}:{t}:{version[:6]}"
            out.append(r)
    return out


def append(path: Path, rows: list[dict]) -> int:
    """덧붙이기만 한다. 줄마다 앞줄의 해시를 이어 과거 줄이 바뀌면 드러난다. 끝을 자르거나 전부 다시 쓴 것은 git 기록으로만 알 수 있으므로 기록할 때마다 커밋한다."""
    old = [json.loads(x) for x in path.open(encoding="utf8")] if path.exists() else []
    verify(old)
    seen, prev = {r["forecast_id"] for r in old}, old[-1]["row_hash"] if old else ""
    new = 0
    with path.open("a", encoding="utf8") as h:
        for r in rows:
            if r["forecast_id"] in seen:
                continue
            r = {**r, "prev_hash": prev}
            r["row_hash"] = prev = digest(r)
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
            new += 1
    return new


def digest(r: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in r.items() if k != "row_hash"}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def verify(rows: list[dict]) -> None:
    prev = ""
    for i, r in enumerate(rows):
        if r["prev_hash"] != prev or r["row_hash"] != digest(r):
            raise SystemExit(f"실전 기록 {i + 1}번째 줄이 바뀌었다. 과거 기록은 고치지 않는다")
        prev = r["row_hash"]


# ---------------------------------------------------------------- 채점
def old_records(docs: Path) -> pd.DataFrame:
    """1~9차 실전 기록을 한 모양으로 읽는다(읽기만 한다)."""
    rows = []
    files = {"R2": "round2/shadow/forecasts.jsonl", **{f"R{n}": f"round{n}/live/forecasts.jsonl" for n in range(3, 10)}}
    for rnd, f in files.items():
        p = docs / f
        for line in p.open(encoding="utf8") if p.exists() else []:
            r = json.loads(line)
            key = r.get("series") or {"garlic": "clove"}.get(r["commodity"], r["commodity"])
            start = r.get("target_start") or r.get("target_period_start") or r.get("target_date")
            end = r.get("target_end") or r.get("target_period_end") or r.get("target_date")
            issued = r.get("issued_at") or r.get("forecast_created_at")
            name = str(r.get("target_name") or r.get("target") or r.get("target_period") or r.get("horizon_months"))
            if rnd == "R2" and name.startswith(("direction", "shock", "next_month")):
                continue  # 확률 기록과 목표 시작일이 없는 기록
            if rnd == "R2" and name.startswith("avg"):
                start = str((pd.Timestamp(end) - pd.Timedelta(days=int(name[3:]) - 1)).date())
            rows.append({"round": rnd, "forecast_id": r["forecast_id"], "key": key, "model": r.get("model_name") or r.get("model_id"), "target": name, "issued_at": issued, "start": start, "end": end,
                         "current": r.get("current_price"), "predicted": r.get("predicted_price"), "backtest": r.get("backtest_mape_pct"), "bulb": key == "bulb",
                         "version": r.get("model_version") if rnd == "R9" else None})
    d = pd.DataFrame(rows)
    t = pd.to_datetime(d.issued_at, utc=True).dt.tz_convert("Asia/Seoul").dt.tz_localize(None).dt.normalize()
    a, b = pd.to_datetime(d.start), pd.to_datetime(d.end)
    d["status"] = np.where(a > t, "순수 미래", np.where(b >= t, "일부 경과", "발행 전에 지난 날"))
    return d


def actual(x: pd.Series, a: pd.Timestamp, b: pd.Timestamp) -> float:
    """목표 기간의 실제 가격(원). 하루짜리는 사흘 안의 첫 조사일, 기간은 그 기간 조사일의 평균(끝까지 자료가 있어야 함)."""
    if a == b:
        if x.index[-1] < a:
            return np.nan
        q = x[a:a + pd.Timedelta(days=3)]
        return float(np.exp(q.iloc[0])) if len(q) else np.nan
    if x.index[-1] < b - pd.Timedelta(days=3):
        return np.nan
    q = x[a:b]
    need = 3 if (b - a).days < 10 else 5
    return float(np.exp(q).mean()) if len(q) >= need else np.nan


def score(series: pd.DataFrame, docs: Path) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    d = old_records(docs)
    x = {k: g.set_index("date").x.sort_index() for k, g in series.groupby("key")}
    d["actual"] = [actual(x[k], pd.Timestamp(a), pd.Timestamp(b)) if k in x else np.nan for k, a, b in zip(d.key, d.start, d.end)]
    d["ape"] = (d.predicted / d.actual - 1).abs() * 100
    d["ape_now"] = (d.current / d.actual - 1).abs() * 100
    d["version"] = d.version.fillna("")
    total = d.groupby(["round", "version", "status"]).agg(records=("forecast_id", "size"), scored=("ape", "count"), mape=("ape", "mean"), mape_now=("ape_now", "mean")).reset_index()
    q = d[(d["round"] == "R9") & (d.status == "순수 미래") & d.ape.notna() & d.backtest.notna()]
    bad = q.groupby(["key", "target"]).agg(ape=("ape", "mean"), base=("backtest", "mean"), months=("end", lambda s: s.str[:7].nunique()))
    worse = bad[(bad.months >= 3) & (bad.ape > WORSE * bad.base)]
    if len(worse):
        print("성능 저하:", worse.round(2).to_string())
    return d[d.ape.notna()], total, len(worse) > 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("status", "record", "score"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--r8", type=Path, required=True)
    ap.add_argument("--to", type=Path)
    ap.add_argument("--docs", type=Path)
    a = ap.parse_args()
    series = pd.read_parquet(a.r8 / "series8.parquet")
    issued = now_kst()
    st = status(series, pd.Timestamp(issued.date()))
    if a.cmd == "status":
        print(st.to_string())
        sys.exit(2 if (st.state == "중단").any() else 0)
    if a.cmd == "record":
        e = pd.read_parquet(a.work / "pred9.parquet")
        e = e[e.date == e.groupby("key").date.transform("max")]
        meta = pd.read_csv(a.r8 / "series_meta.csv").set_index("key")
        cities = a.work / "definition9.csv"
        if cities.exists():
            meta["cities"] = pd.read_csv(cities).set_index("key").cities_recent
        sc = pd.read_csv(a.work / "head_pool.csv")
        back = {v: k for k, v in {"d1": "D1", "d3": "D3", "d7": "D7", "d14": "D14", "d30": "D30", "a7": "A7", "a30": "A30", "m0": "CM", "m1": "NM", "m2": "M2", "m3": "M3", "m6": "M6", "m12": "M12"}.items()}
        acc = {(r.key, back[r.target]): r.r9_mape for r in sc[sc["view"] == "all"].itertuples()}
        version = hashlib.sha256(b"".join((Path(__file__).parent / n).read_bytes() for n in ("frame9.py", "model9.py", "score9.py"))).hexdigest()[:12]
        a.to.mkdir(parents=True, exist_ok=True)
        known = {k for k, _ in acc}  # 과거 시험을 못 한 줄은 예측을 내지 않는다
        rows = make(e[e.key.isin(known)], st.set_index("key"), meta, acc, issued, version)
        print("새 기록", append(a.to / "forecasts.jsonl", rows), "건, 후보", len(rows))
        sys.exit(2 if (st.state == "중단").any() else 0)
    if (a.to / "forecasts.jsonl").exists():
        verify([json.loads(x) for x in (a.to / "forecasts.jsonl").open(encoding="utf8")])
    s, total, bad = score(series, a.docs)
    a.to.mkdir(parents=True, exist_ok=True)
    s.round(3).to_csv(a.to / "scored.csv", index=False)
    total.round(3).to_csv(a.to / "live_summary.csv", index=False)
    print(total.to_string())
    sys.exit(3 if bad else 0)
