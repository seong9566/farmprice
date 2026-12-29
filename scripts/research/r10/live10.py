"""10차 채점 규칙: 공개일 전에는 채점하지 않고, 원자료가 고쳐지면 옛 채점을 둔 채 새 줄을 더한다. 1~9차 기록도 같은 규칙으로 채점한다(기록 파일은 읽기만 한다).

채점할 수 있는 때 = 오늘이 scoreable_from 이후이고, 받은 자료가 목표 기간의 끝을 지났을 때(둘 다).
  하루짜리: 목표일부터 사흘 안의 첫 조사일 가격. 기간 평균: 그 기간 조사일들의 평균(7일 3일 이상, 그 밖 5일 이상).
  부분육: 다봄이 공표한 그 주·그달의 값.
scores.jsonl 한 줄 = 예측 한 건의 채점 한 번. revision 0이 처음 채점, 원자료가 0.05% 넘게 고쳐지면 revision이 하나 오른 줄이 더해진다. 요약은 건마다 마지막 revision만 센다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9")]
LABEL = {"d1": "1일 뒤", "d3": "3일 뒤", "d7": "7일 뒤", "d14": "14일 뒤", "d30": "30일 뒤", "a7": "앞으로 7일 평균", "a30": "앞으로 30일 평균", "m0": "이번 달 평균", "m1": "다음 달 평균", "m2": "2개월 뒤 달 평균", "m3": "3개월 뒤 달 평균", "m6": "6개월 뒤 달 평균", "m12": "12개월 뒤 달 평균"}
CUT_LABEL = {"w7": "7일 뒤가 든 주의 평균", "w14": "14일 뒤가 든 주의 평균", "w30": "30일 뒤가 든 주의 평균", "m0": "이번 달 평균", "m1": "다음 달 평균", "m3": "3개월 뒤 달 평균", "m6": "6개월 뒤 달 평균"}
WAIT = {"price": 4, "cut_week": 10, "cut_month": 11}  # 기간이 끝난 뒤 정답이 공개되기까지(사흘 안의 첫 조사일 + 공개 하루, 부분육 주 9일·월 10일 + 하루)
REVISED = 0.0005
WORSE, LEAST_MONTHS = 1.5, 3


def scoreable(kind: str, end: pd.Timestamp) -> str:
    return str((end + pd.Timedelta(days=WAIT[kind])).date())


def actual(x: pd.Series, a: pd.Timestamp, b: pd.Timestamp) -> tuple[float, str]:
    """(가격, 못 정한 까닭). x: 로그 가격, 색인 날짜."""
    if a == b:
        q = x[a:a + pd.Timedelta(days=3)]
        if len(q):
            return float(np.exp(q.iloc[0])), ""
        return np.nan, "자료 대기" if x.index[-1] <= a + pd.Timedelta(days=3) else "목표일 사흘 안에 조사 없음"
    if x.index[-1] <= b:
        return np.nan, "자료 대기"
    q = x[a:b]
    need = 3 if (b - a).days < 10 else 5
    return (float(np.exp(q).mean()), "") if len(q) >= need else (np.nan, "기간 안 조사일 부족")


def records(engine, docs: Path | None) -> pd.DataFrame:
    """10차 기록과 1~9차 기록을 한 모양으로. prices는 모델 이름 → 예측 가격."""
    rows = [{**{k: r.get(k) for k in ("kind", "forecast_id", "series", "target_name", "target_start", "target_end", "issued_at", "scoreable_from", "future_status", "model_version", "algorithm_version", "basis", "observed_at", "interval", "past_mape", "recorded_at")}, "round": "R10(되짚기)" if r.get("replay") else "R10", "recorded_at": r.get("recorded_at", ""), "prices": r["prices"], "current": r["current_price"]} for r in engine.forecasts.rows()]
    if docs is not None:
        import live9

        ver = {}  # 2~9차 원본에 적힌 모델 버전
        for p in docs.glob("round*/*/forecasts.jsonl"):
            for line in p.open(encoding="utf8"):
                q = json.loads(line)
                ver[q["forecast_id"]] = str(q.get("model_version") or "")

        for r in live9.old_records(docs).to_dict("records"):
            b = pd.Timestamp(r["end"])
            rows.append({"kind": "price", "forecast_id": r["forecast_id"], "series": r["key"], "target_name": r["target"], "target_start": r["start"], "target_end": r["end"], "issued_at": r["issued_at"], "scoreable_from": scoreable("price", b), "future_status": r["status"], "model_version": r["version"] or ver.get(r["forecast_id"], ""), "algorithm_version": "", "interval": None, "past_mape": None, "recorded_at": "", "basis": None,
                         "observed_at": None, "round": r["round"], "prices": {r["model"]: r["predicted"]}, "current": r["current"]})
    return pd.DataFrame(rows)


def score_all(engine, s: pd.DataFrame, docs: Path | None) -> dict:
    d = records(engine, docs)
    if d.empty:
        return {"scored": 0}
    x = {k: g.set_index("date").x.sort_index() for k, g in s.groupby("key")}
    parts = engine.store.read("parts")
    pv = {(k, day): v for k, day, v in zip(parts.series, parts.day, parts.value)}
    done: dict[str, dict] = {}
    for r in engine.scores.rows():
        done[r["forecast_id"]] = r
    new, wait = [], []
    for r in d.itertuples():
        why, act = "", np.nan
        a, b = pd.Timestamp(r.target_start), pd.Timestamp(r.target_end)
        if str(engine.today.date()) < r.scoreable_from:
            why = "공개일 전"
        elif r.kind == "cut":
            freq = "W" if r.target_name.startswith("w") else "M"
            act = pv.get((f"pork|all|{r.series.split(':')[1]}|{freq}", str(a.date())), np.nan)
            why = "" if np.isfinite(act) else "자료 대기(다봄 화면 필요)"
        elif r.series not in x:
            why = "정답 자료 없음"
        else:
            act, why = actual(x[r.series], a, b)
        if why:
            wait.append((r.round, why))
            continue
        old = done.get(r.forecast_id)
        if old and abs(act / old["actual"] - 1) <= REVISED:
            continue
        rev = old["revision"] + 1 if old else 0
        ape = {m: round(abs(p / act - 1) * 100, 4) for m, p in {**r.prices, "now_kept": r.current}.items() if p}
        band = r.interval if isinstance(r.interval, dict) else {}
        inside = {f"in{lv}": bool(v[0] <= act <= v[1]) for lv, v in band.items()}
        new.append({"score_id": f"{r.forecast_id}#{rev}", "forecast_id": r.forecast_id, "revision": rev, "supersedes": f"{r.forecast_id}#{rev - 1}" if rev else None, "round": r.round, "model_version": r.model_version, "algorithm_version": r.algorithm_version, "kind": r.kind, "series": r.series, "basis": r.basis, "target_name": r.target_name, "target_start": r.target_start, "target_end": r.target_end,
                    "issued_at": r.issued_at, "future_status": r.future_status, "scoreable_from": r.scoreable_from, "scored_at": engine.stamp, "actual": round(float(act), 4), "ape": ape, "past_mape": r.past_mape, "recorded_at": r.recorded_at, **inside})
    n = engine.scores.append(new)
    summary(engine, pd.DataFrame(wait, columns=["round", "why"]), d)
    return {"records": len(d), "new_scores": n, "revised": sum(r["revision"] > 0 for r in new), "waiting": len(wait)}


def served(z: pd.DataFrame, home: Path) -> pd.DataFrame:
    """10차 줄에서 같은 날 두 번 넘게 낸 예측은 마지막에 낸 것만(값이 되돌아와 다시 낸 것 포함)."""
    last = z.recorded_at.fillna("") if "recorded_at" in z else pd.Series("", z.index)
    p = home / "ledger/reissued.jsonl"
    if p.exists():
        again = {i: r["at"] for r in map(json.loads, p.open(encoding="utf8")) for i in r["ids"]}
        last = last.combine(z.forecast_id.map(again).fillna(""), max)
    q = z.assign(day=z.issued_at.str[:10], basis=z.basis.fillna(""), last=last)
    ten = q["round"].str.startswith("R10")
    return pd.concat([q[~ten], q[ten].sort_values("last", kind="stable").drop_duplicates(["round", "day", "series", "basis", "target_name"], keep="last")])


def latest(scores) -> pd.DataFrame:
    out = {}
    for r in scores.rows():
        out[r["forecast_id"]] = r
    return pd.DataFrame(out.values())


def summary(engine, wait: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """회차 × 모델 버전 × 코드 버전 × 상태 × 기준 × 대상으로 따로. 같은 날 값이 고쳐져 두 번 낸 예측은 마지막 것만 센다.

    같은 목표 기간을 여러 날 예측한 것은 '서로 다른 목표 기간 수'(distinct_targets)로 함께 보인다. 모델끼리 견줄 때는 scored가 같은지 본다."""
    z = latest(engine.scores)
    rows = []
    if len(z):
        z = served(z.assign(algorithm_version=z.algorithm_version.fillna("")), engine.home)
        for (rnd, ver, code, st, kind, basis, target), g in z.groupby(["round", "model_version", "algorithm_version", "future_status", "kind", "basis", "target_name"], dropna=False):
            models = pd.DataFrame(list(g.ape), index=g.index)
            cover = g.in80.dropna().astype(float) if "in80" in g else pd.Series(dtype=float)
            for m in models:
                e = models[m].dropna()
                rows.append({"round": rnd, "model_version": ver, "algorithm_version": code, "future_status": st, "kind": kind, "basis": basis, "target_name": target, "model": m, "scored": len(e), "distinct_targets": g.loc[e.index, ["series", "target_start", "target_end"]].drop_duplicates().shape[0], "mape": e.mean(), "in80_pct": cover.mean() * 100 if len(cover) else np.nan, "revised": int((g.revision > 0).sum())})
    t = pd.DataFrame(rows)
    out = engine.home / "reports"
    out.mkdir(exist_ok=True)
    t.round(3).to_csv(out / "live_summary.csv", index=False)
    c = d.groupby("round").size().rename("records").to_frame()
    c["scored"] = z.groupby("round").size() if len(z) else 0
    w = wait.groupby(["round", "why"]).size().unstack(fill_value=0) if len(wait) else pd.DataFrame(index=c.index)
    c.join(w).fillna(0).astype(int).to_csv(out / "live_waiting.csv")
    return t


def watch(home: Path, scores, today: pd.Timestamp) -> dict:
    """성능 저하: 최종 모델의 실전 오차가 과거 시험 오차의 1.5배를 넘은 줄(온전히 미래인 것만, 서로 다른 달 3개 이상). 범위 포함률도 본다."""
    z, base = latest(scores), home / "history/backtest_mape.csv"
    if z.empty or not base.exists():
        return {"scored": len(z), "worse": []}
    z = z[(z["round"] == "R10") & (z.future_status == "순수 미래") & (z.kind == "price")]
    z = served(z, home) if len(z) else z
    if z.empty:
        return {"scored": 0, "worse": []}
    z = z.assign(e=[a.get("serve") for a in z.ape], m=z.target_end.str[:7], b=pd.to_numeric(z.past_mape))
    g = z.dropna(subset=["e", "b"]).groupby(["series", "target_name"]).agg(live=("e", "mean"), base=("b", "mean"), months=("m", "nunique"), n=("e", "size")).reset_index()
    q = z.dropna(subset=["in80"]) if "in80" in z else z.iloc[:0]
    cover = q.assign(v=q.in80.astype(float)).groupby("target_name").agg(in80_pct=("v", lambda v: v.mean() * 100), months=("m", "nunique"), n=("v", "size")) if len(q) else pd.DataFrame(columns=["in80_pct", "months"])
    off = cover[(cover.months >= LEAST_MONTHS) & ~cover.in80_pct.between(60, 95)]
    bad = g[(g.months >= LEAST_MONTHS) & (g.live > WORSE * g.base)]
    return {"scored": len(z), "worse": json.loads(bad.round(2).to_json(orient="records")), "range_off": json.loads(off.round(1).reset_index().to_json(orient="records"))}
