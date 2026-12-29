"""실전 기록: (1) 2~10차 기록 가운데 정답이 공개된 것만 채점, (2) 11차 예측을 같은 시점의 10차 값과 나란히 기록.

    python scripts/research/r11/live11.py score --ledger <10차 home/ledger> --docs docs/research --today 2026-12-29
    python scripts/research/r11/live11.py record --ledger <10차 home/ledger> --today 2026-12-29 --out <11차 live 폴더>       # 협회·다봄 값이 들어 있어 저장소에 넣지 않는다
    python scripts/research/r11/live11.py score11 --ledger <11차 live 폴더> --today <날짜> --series <새 가격 파일>

규칙은 10차(live10)와 같다: 목표일부터 사흘 안의 첫 조사일 값, 그 뒤 하루까지 기다린 것만. 옛 기록 파일은 읽기만 한다. 예약 실행은 등록하지 않는다.
기록은 한 줄에 하나, 앞 줄의 해시를 담아 이어 붙인다. 같은 forecast_id는 두 번 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r10"), str(HERE.parent / "r9")]
import data11 as D

KST = timezone(timedelta(hours=9))


def ledger(folder: Path) -> list[dict]:
    return [json.loads(x) for x in (folder / "forecasts.jsonl").open(encoding="utf8")]


def score(a) -> None:
    import live10 as L

    eng = types.SimpleNamespace(forecasts=types.SimpleNamespace(rows=lambda: ledger(a.ledger)))
    d = L.records(eng, a.docs)
    s = pd.read_parquet(D.W / "r10start/baseline/series8.parquet")
    x = {k: g.set_index("date").x.sort_index() for k, g in s.groupby("key")}
    x |= {"bulb": x["bulb_daeseo"]} if "bulb" not in x and "bulb_daeseo" in x else {}
    rows, wait = [], []
    for r in d.itertuples():
        why = ""
        if str(a.today) < r.scoreable_from:
            why = "공개일 전"
        elif r.kind == "cut":
            why = "부분육 정답 대기"
        elif r.series not in x:
            why = "정답 자료 없음"
        else:
            act, why = L.actual(x[r.series], pd.Timestamp(r.target_start), pd.Timestamp(r.target_end))
        if why:
            wait.append({"round": r.round, "why": why, "first_scoreable": r.scoreable_from})
            continue
        for m, p in {**r.prices, "지금 값 유지": r.current}.items():
            if p:
                rows.append({"round": r.round, "forecast_id": r.forecast_id, "series": r.series, "target": r.target_name, "issued_at": r.issued_at, "target_start": r.target_start, "target_end": r.target_end, "status": r.future_status, "model": m, "predicted": p, "actual": act, "ape": abs(p / act - 1) * 100})
    w = pd.DataFrame(wait)
    t = w.groupby(["round", "why"]).agg(n=("why", "size"), first_scoreable=("first_scoreable", "min")).reset_index()
    t.to_csv(D.W / "r11/live_waiting.csv", index=False)
    print(len(d), "건 가운데 채점", len({r["forecast_id"] for r in rows}))
    print(t.to_string())
    z = pd.DataFrame(rows)
    z.to_csv(D.W / "r11/live_scored.csv", index=False)
    if len(z):
        print(z.groupby(["round", "status", "target", "model"]).ape.agg(["size", "mean"]).round(2).to_string())


def score_own(a) -> None:
    """11차 기록 채점(가격, 부위, 행동). 정답이 아직 없으면 기다림으로 센다. 같은 목표를 두 번 적은 날은 model_version으로 나눠 본다."""
    import behav11 as H
    import live10 as L

    s = pd.read_parquet(a.series)
    x = {k: g.set_index("date").x.sort_index() for k, g in s.groupby("key")}
    p = pd.read_csv(a.parts, dtype={"grade": str})
    p = p[(p.species == "pork") & (p.freq == "M")].drop_duplicates(["part", "start"], keep="last").set_index(["part", "start"]).won
    b = H.pork_base()
    b["use"] = b.kill * 0.0565 + b.imports - b.stock_dom.diff() - b.stock_imp.diff()
    rows, wait = [], 0
    for r in ledger(a.ledger):
        kind, _, name = r["series"].partition(":")
        act, lag = np.nan, {"pork_cut": 9, "pork_behavior": 60}.get(kind, 3)
        if str(a.today) >= str((pd.Timestamp(r["target_end"]) + pd.Timedelta(days=lag)).date()):
            m = pd.Period(r["target_start"][:7], "M")
            act = p.get((name, r["target_start"]), np.nan) if kind == "pork_cut" else b[name].get(m, np.nan) if kind == "pork_behavior" else L.actual(x[kind], pd.Timestamp(r["target_start"]), pd.Timestamp(r["target_end"]))[0]
        if not np.isfinite(act):
            wait += 1
            continue
        rows += [{"forecast_id": r["forecast_id"], "series": r["series"], "target": r["target_name"], "version": r.get("model_version", ""), "status": r["future_status"], "model": k, "predicted": v, "actual": act, "ape": abs(v / act - 1) * 100} for k, v in {**r["prices"], "지금 값 유지": r["current_value"]}.items()]
    print("채점", len({r["forecast_id"] for r in rows}), "건, 기다림", wait, "건")
    if rows:
        pd.DataFrame(rows).to_csv(D.W / "r11/live11_scored.csv", index=False)


def final(k: int, r10: float, sim: float, o: pd.Timestamp) -> float:
    """resid11의 모델 F를 오늘 한 줄에. 배우는 줄은 올해 1월 1일까지 정답이 나온 것."""
    import resid11 as R

    z = pd.read_parquet(D.W / "r11/head_onion.parquet")
    t = z[(z.k == k) & (z.known < pd.Timestamp(o.year, 1, 1))]
    x = pd.DataFrame([R.features(o)]).assign(sim_move=sim - np.log(r10))
    e = [R.ridge(t[c].to_numpy(float), (t.actual - t.A).to_numpy(), x[c].to_numpy(float), 1.0)[0] for c in (R.SETS[n] for n in "BCDE")]
    return float(np.exp(np.log(r10) + 0.5 * np.mean(e)))


def record(a) -> None:
    import behav11 as H
    import cut11 as C
    import onionfc11 as F
    import pork11 as P

    now = datetime.now(KST)
    o = pd.Timestamp(a.today) - pd.Timedelta(days=1)
    m = o.to_period("M")
    old = {(r["series"], r["target_name"], r.get("basis") or ""): r for r in ledger(a.ledger) if not r.get("replay")}
    ten = lambda s, t: next((r["prices"].get("serve", r["prices"].get("final10")) for (k, tt, _), r in old.items() if k == s and tt == t), None)
    rows = []

    def put(series, t, goal, cur, prices, unit, note):
        rows.append({"research_round": "R11", "series": series, "target_name": t, "target_start": str(goal.start_time.date()), "target_end": str(goal.end_time.date()), "issued_at": now.isoformat(timespec="seconds"), "observed_at": str(o.date()), "future_status": "순수 미래" if goal.start_time > pd.Timestamp(a.today) else "일부 관측", "unit": unit, "current_value": cur, "prices": {k: round(float(v), 4) for k, v in prices.items() if v is not None and np.isfinite(v)}, "note": note, "forecast_id": f"r11:{a.today}:{series}:{t}" + a.version, "model_version": "감사 뒤 고친 식" if a.version else ""})

    f = F.run([o], 7, paths=300, firms=20, rho=0.8, kappa=0.3).set_index("k")
    p = P.run([o] * 4, 7, 400).drop_duplicates("k").set_index("k")
    for item, q in (("onion", f), ("pork", p)):
        for k in (1, 3, 6):
            r10 = ten(item, f"m{k}")
            put(item, f"m{k}", m + k, float(np.exp(q.now.iloc[0])), {"R10": r10, "가상시장": np.exp(q.sim[k]), "R11 후보 F": final(k, r10, q.sim[k], o) if item == "onion" and r10 else None}, "원/kg", "채점에서 F가 10차를 이기지 못해 R11의 공식 값은 10차와 같다. 가상시장 범위 80%%: %.0f~%.0f" % (np.exp(q.lo[k]), np.exp(q.hi[k])))
    r, month, car = C.base_table("2099-12")
    q = C.structure(r, month, car)
    v = q[q.date == q.date.max()]
    for c in v.itertuples():
        put(f"pork_cut:{c.part}", "m1", pd.Period(c.goal, "M"), float(np.exp(c.last)), {"R10": ten(f"pork_cut:{c.part}", "m1"), "R10식 다시 계산": np.exp(c.c10), "ECM": np.exp(c.ecm), "R11": np.exp((c.ecm + c.st_stock) / 2)}, "원/kg", f"부분육 도매가. 관측 {c.date.date()}")
    b = H.pork_base().copy()
    b["use"] = b.kill * 0.0565 + b.imports - b.stock_dom.diff() - b.stock_imp.diff()
    org = [pd.Timestamp(x.year, x.month, 22) for x in pd.period_range("2011-06", m, freq="M")]
    for n, u in (("kill", "마리"), ("imports", "톤"), ("stock_dom", "톤"), ("stock_imp", "톤"), ("use", "톤")):
        t = H.walk(H.rows(n, b, org, n == "kill"))
        t = t[t.origin == t.origin.max()]
        for c in t.itertuples():
            put(f"pork_behavior:{n}", f"m{c.h}", pd.Period(c.goal, "M"), float(b[n].dropna().iloc[-1]), {"R11 행동(mix)": np.exp(c.mix), "평년식": np.exp(c.norm), "통계식": np.exp(c.ar), "전년 같은 달": np.exp(c.ly)}, u, "행동 예측. 값이 아니라 물량")
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "forecasts.jsonl"
    have = [json.loads(x) for x in path.open(encoding="utf8")] if path.exists() else []
    ids, prev = {r["forecast_id"] for r in have}, have[-1]["hash"] if have else "0" * 64
    n = 0
    with path.open("a", encoding="utf8") as fh:
        for r in rows:
            if r["forecast_id"] in ids:
                continue
            r["prev_hash"] = prev
            prev = r["hash"] = hashlib.sha256(json.dumps(r, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    print("새 기록", n, "건, 모두", len(have) + n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("score", "score11", "record"))
    ap.add_argument("--ledger", type=Path, required=True)
    ap.add_argument("--docs", type=Path, default=Path("docs/research"))
    ap.add_argument("--today", required=True)
    ap.add_argument("--series", type=Path, default=D.W / "r10start/baseline/series8.parquet", help="정답 가격(일별 로그). 채점할 때는 새로 받은 파일")
    ap.add_argument("--parts", type=Path, default="/mnt/project-files/data/processed/research-r10/results/parts.csv")
    ap.add_argument("--version", default="", help="같은 날 모델을 고쳐 다시 적을 때 붙이는 꼬리표. 앞 기록은 지우지 않는다")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    {"score": score, "score11": score_own, "record": record}[a.cmd](a)
