"""8차 실전 기록과 서비스 카드.

    python scripts/research/r8/live8.py record --out out/r8 --to docs/research/round8/live      # forecasts.jsonl 에 덧붙임(기존 줄은 바꾸지 않는다)
    python scripts/research/r8/live8.py blend --out out/r8 --to docs/research/round8/live       # 돼지 30일 뒤의 채택 후보(7차 기록과 평균)
    python scripts/research/r8/live8.py card --out out/r8                                       # service8.json, service8.md
    python scripts/research/r8/live8.py score --out out/r8 --to docs/research/round8/live       # 정답이 나온 줄 채점(series8.parquet 을 새로 만든 뒤)

기록 한 줄 = 줄(품목·품종) × 대상. 생성 시각, 자료 기준일(마지막 조사일), 목표일 또는 목표 달, 예측 가격(원), 80% 범위, 확률, 모델 이름.
가격은 도매가(농산물)·경락가(한우·돼지)다. 예약 실행은 등록하지 않았다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

KST = timezone(timedelta(hours=9))
SPAN = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30, "a7": 7, "a30": 30}
MON = {"m0": 0, "m1": 1, "m3": 3, "m6": 6}
LABEL = {"d1": "1일 뒤", "d3": "3일 뒤", "d7": "7일 뒤", "d14": "14일 뒤", "d30": "30일 뒤", "a7": "앞으로 7일 평균", "a30": "앞으로 30일 평균", "m0": "이번 달 평균", "m1": "다음 달 평균",
         "m3": "3개월 뒤 달 평균", "m6": "6개월 뒤 달 평균"}


def latest(out: Path) -> pd.DataFrame:
    """줄마다 마지막 조사일의 예측. 마지막 조사가 60일보다 오래된 줄(비출하기)은 뺀다."""
    p = pd.read_parquet(out / "pred8.parquet")
    last = p.groupby("key").date.transform("max")
    p = p[(p.date == last) & p.g8.notna()]
    return p[p.date >= p.date.max() - pd.Timedelta(days=60)]


def won(x: float) -> float | None:
    return None if not np.isfinite(x) else round(float(np.exp(x)), 1)


def records(out: Path) -> list[dict]:
    p, meta = latest(out), pd.read_csv(out / "series_meta.csv").set_index("key")
    now = datetime.now(KST).isoformat(timespec="seconds")
    version = hashlib.sha256((Path(__file__).parent / "model8.py").read_bytes()).hexdigest()[:12]
    rows = []
    for r in p.itertuples():
        if r.target in SPAN:
            start = r.date + pd.Timedelta(days=1 if r.target.startswith("a") else SPAN[r.target])
            end = r.date + pd.Timedelta(days=SPAN[r.target])
        else:
            m = r.date.to_period("M") + MON[r.target]
            start, end = m.to_timestamp(), m.to_timestamp(how="end").normalize()
        rec = {"research_round": "R8", "series": r.key, "name": meta.ko[r.key], "price_stage": "경락가" if r.cat == "live" else "도매가(중도매인 판매가격, 5개 도시 평균)",
               "unit": "원/" + ("kg" if meta.unit[r.key].startswith("kg") else meta.unit[r.key]), "model_name": "g8", "model_version": version, "issued_at": now,
               "data_cutoff": str(r.date.date()), "target_name": r.target, "target_label": LABEL[r.target], "target_period_start": str(start.date()), "target_period_end": str(end.date()),
               "current_price": won(r.now), "predicted_price": won(r.now + r.g8), "lower80": won(r.now + r.q10) if np.isfinite(r.q10) else None, "upper80": won(r.now + r.q90) if np.isfinite(r.q90) else None,
               "prob_spike_up": None if not np.isfinite(getattr(r, "p_up", np.nan)) else round(float(r.p_up), 3), "prob_spike_down": None if not np.isfinite(getattr(r, "p_dn", np.nan)) else round(float(r.p_dn), 3),
               "actual_price": None, "scored_at": None}
        today = pd.Timestamp(now[:10])
        rec["future_status"] = "순수 미래" if start > today else "일부 경과(목표 기간이 발행일 전에 시작)" if end >= today else "발행 전에 지난 날(실전 성적에서 뺌)"
        rec["forecast_id"] = f"r8:{rec['data_cutoff']}:{r.key}:{r.target}:{version[:6]}"
        rows.append(rec)
    return rows


def record(out: Path, to: Path) -> None:
    to.mkdir(parents=True, exist_ok=True)
    f = to / "forecasts.jsonl"
    seen = {json.loads(line)["forecast_id"] for line in f.open()} if f.exists() else set()
    new = [r for r in records(out) if r["forecast_id"] not in seen]
    with f.open("a") as h:
        for r in new:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"기록 {len(new)}건 추가, 모두 {len(seen) + len(new)}건")


def blend(to: Path, r7: Path) -> None:
    """돼지 30일 뒤의 채택 후보 g8b = 7차 실전 기록과 8차 g8의 기하 평균. 같은 자료 기준일·목표일끼리만 만든다."""
    f = to / "forecasts.jsonl"
    rows = [json.loads(x) for x in f.open(encoding="utf-8")]
    old = {(r["observation_time"], r["target_period_start"]): r for r in map(json.loads, r7.open(encoding="utf-8")) if r["commodity"] == "pork" and r["target_name"] == "D30"}
    seen, now = {r["forecast_id"] for r in rows}, datetime.now(KST).isoformat(timespec="seconds")
    new = []
    for r in rows:
        o = old.get((r["data_cutoff"], r["target_period_start"]))
        if r["series"] != "pork" or r["target_name"] != "d30" or r["model_name"] != "g8" or o is None:
            continue
        fid = r["forecast_id"] + ":g8b"
        if fid not in seen and r["target_period_start"] > now[:10]:
            new.append({**r, "model_name": "g8b", "issued_at": now, "predicted_price": round(float(np.sqrt(r["predicted_price"] * o["predicted_price"])), 1), "lower80": None, "upper80": None, "forecast_id": fid})
    with f.open("a", encoding="utf-8") as h:
        for r in new:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"g8b 기록 {len(new)}건 추가")


def score(out: Path, to: Path) -> None:
    """정답이 나온 줄을 채점해 scored.csv 로 쓴다. forecasts.jsonl 은 바꾸지 않는다."""
    f = pd.read_parquet(out / "frame8.parquet")
    rows = []
    for line in (to / "forecasts.jsonl").open():
        r = json.loads(line)
        g = f[(f.key == r["series"]) & (f.date == r["data_cutoff"])]
        y = g[f"y_{r['target_name']}"].iat[0] if len(g) else np.nan
        if np.isfinite(y):
            a = float(np.exp(y))
            rows.append({**{k: r.get(k) for k in ("forecast_id", "model_name", "future_status", "series", "name", "target_name", "data_cutoff", "target_period_end", "current_price", "predicted_price", "lower80", "upper80")},
                         "actual_price": round(a, 1), "ape_pct": abs(r["predicted_price"] / a - 1) * 100, "ape_now_pct": abs(r["current_price"] / a - 1) * 100,
                         "in80": None if r["lower80"] is None else bool(r["lower80"] <= a <= r["upper80"])})
    s = pd.DataFrame(rows)
    s.to_csv(to / "scored.csv", index=False)
    print(f"채점 {len(s)}건" + ("" if s.empty else f", 평균 오차 {s.ape_pct.mean():.2f}%, 현재 가격 그대로 {s.ape_now_pct.mean():.2f}%"))


def card(out: Path) -> None:
    """지시문 8절의 22가지를 줄마다. 줄 수 없는 것은 값 대신 사유를 적는다."""
    p, meta = latest(out), pd.read_csv(out / "series_meta.csv").set_index("key")
    sc = pd.read_csv(out / "pool_scores.csv")
    sc = sc[(sc.period == "head") & (sc["view"] == "all")]
    name = {"d1": "D1", "d3": "D3", "d7": "D7", "d14": "D14", "d30": "D30", "a7": "A7", "a30": "A30", "m0": "CM", "m1": "NM", "m3": "M3", "m6": "M6"}
    ann = pd.read_parquet(out / "ann8.parquet") if (out / "ann8.parquet").exists() else None
    cards = {}
    for key, g in p.groupby("key"):
        g = g.set_index("target")
        if key not in set(sc.key):  # 과거 시험을 못 한 줄(가지)은 예측을 내지 않는다
            cards[key] = {"name": meta.ko[key], "data_cutoff": str(g.date.iat[0].date()), "current_price": won(g.now.iat[0]), "forecasts": {"unavailable": "자료가 부족해 과거 시험을 하지 못했다. 정확도를 모르는 예측은 내지 않는다"}}
            continue
        c = {"name": meta.ko[key], "price_stage": "경락가" if g["cat"].iat[0] == "live" else "도매가", "data_cutoff": str(g.date.iat[0].date()), "current_price": won(g.now.iat[0]), "forecasts": {}}
        for t in LABEL:
            if t not in g.index:
                c["forecasts"][LABEL[t]] = {"unavailable": "이 대상의 예측이 없음(자료 부족)"}
                continue
            r = g.loc[t]
            acc = sc[(sc.key == key) & (sc.target == name[t])].set_index("method")
            e = {"price": won(r.now + r.g8), "change_pct": round(float(np.expm1(r.g8)) * 100, 1)}
            for lo, hi, lab in (("q25", "q75", "range50"), ("q10", "q90", "range80"), ("q05", "q95", "range90")):
                e[lab] = [won(r.now + r[lo]), won(r.now + r[hi])] if np.isfinite(r[lo]) else "과거 표본 밖 오차가 150건 미만이라 범위를 내지 않음"
            if "p_up" in r and np.isfinite(r.get("p_up", np.nan)):
                e |= {"prob_spike_up": round(float(r.p_up), 2), "prob_spike_down": round(float(r.p_dn), 2), "prob_up": round(float(r.pd_up), 2), "prob_down": round(float(r.pd_dn), 2),
                      "prob_flat": round(float(max(0.0, 1 - r.pd_up - r.pd_dn)), 2)}
            if "g8" in acc.index:
                e |= {"past_mape_pct": round(float(acc.mape["g8"]), 2), "past_mape_current_price_pct": round(float(acc.mape["now"]), 2), "past_top10_error_pct": round(float(acc.top10_mape["g8"]), 1)}
            else:
                e["past_mape_pct"] = "대표 기간에 채점된 줄이 없음"
            c["forecasts"][LABEL[t]] = e
        if ann is not None and key in set(ann.key):
            a = ann[(ann.key == key) & (ann.year == ann.year.max())]
            c["next_12_months"] = {"note": "12월 초 기준. 평년 계절 수준(지난 다섯 해 같은 달 평균). 8차의 되돌림 모델은 평년보다 낫지 않아 쓰지 않음", "months": {r.month: won(r.normal) for r in a.itertuples()}}
        else:
            c["next_12_months"] = {"unavailable": "월 가격이 5년 미만이거나 제철 품종이라 연간 경로를 내지 않음"}
        d30 = g.loc["d30"] if "d30" in g.index else None
        c["reasons"] = [] if d30 is None else [
            f"지난 해들의 같은 시기 30일 움직임: {np.expm1(d30.season_full - d30.ma7) * 100:+.1f}%",
            f"최근 30일 평균 대비 지금 가격: {np.expm1(-d30.ma30) * 100:+.1f}%"]
        c["previous_forecast_change"] = {"unavailable": "8차 실전 기록의 첫 회라 견줄 이전 예측이 없음"}
        c["confidence"] = "낮음" if not c["forecasts"].get("30일 뒤", {}).get("past_mape_pct") or not isinstance(c["forecasts"]["30일 뒤"].get("past_mape_pct"), float) else (
            "높음" if c["forecasts"]["30일 뒤"]["past_mape_pct"] < 5 else "보통" if c["forecasts"]["30일 뒤"]["past_mape_pct"] < 12 else "낮음")
        cards[key] = c
    (out / "service8.json").write_text(json.dumps(cards, ensure_ascii=False, indent=1))
    print(len(cards), "카드")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("record", "blend", "card", "score"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--to", type=Path)
    a = ap.parse_args()
    {"record": lambda: record(a.out, a.to), "blend": lambda: blend(a.to, Path(__file__).parents[3] / "docs/research/round7/live/forecasts.jsonl"), "card": lambda: card(a.out), "score": lambda: score(a.out, a.to)}[a.cmd]()
