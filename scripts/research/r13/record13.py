"""13차 실전 예측 기록. 12차와 다른 예측을 내는 칸만 적는다(다음 달 여섯 품목, 기간 안 급등·급락 경보 7·14·30일).

    python scripts/research/r13/record13.py --issued 2026-12-30T20:30:00+09:00

다음 달: 이미 얼린 설정(frozen13.json)과 공개된 성적으로 배운 무게를, 그날 낼 수 있는 전문가들의 예측에 곱한다.
그날 값이 없는 전문가는 가운데 값으로 두고(시험 때와 같은 규칙), 몇 개가 비었는지 coverage에 적는다.
빈 전문가가 절반을 넘으면 시험 때와 다른 모델이 되므로 r13 값으로 12차를 쓰고 final에 "R12(전문가 부족)"이라고 적는다.
그날 쓴 전문가 값은 live/experts.jsonl에 남기고, 그 정답이 공식 채점되면(scores13.jsonl) 다음 달 무게를 배우는 데 쓴다.
원장은 덧붙이기만 하고 해시 사슬로 이어진다. 앞 회차 원장은 읽기만 한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import experts13 as E
import numpy as np
import pandas as pd
from common13 import HERE, OUT, SIX, W
from final13 import cands, rows
from live12 import append, read

CODE = ("record13.py", "final13.py", "experts13.py", "learn13.py", "memory13.py", "spike13.py", "frozen13.json")
D = pd.Timedelta(days=1)
IN12 = {"path12": "path12", "tab12": "tab12", "C11": "C11", "liv12": "liv12", "r2": "r2", "R10 최종 A": "A", "r12": "r12"}


def live_row(item: str, obs: pd.Timestamp, goal: str, r12: dict) -> dict:
    """그날 아는 전문가 예측 한 줄(로그)."""
    d = {"item": item, "name": "NM", "date": obs, "goal": goal, "actual": np.nan, "known": pd.Timestamp("2100-01-01"), "now": float(np.log(r12["current_price"]))}
    d |= {IN12[k]: float(np.log(v)) for k, v in r12["prices"].items() if k in IN12}
    a = pd.concat([pd.read_parquet(f, columns=["item", "origin", "k", "goal", *E.MON7, "last"]) for f in (W / "r7/mon7_pred.parquet", OUT / "mon7_live.parquet") if f.exists()])   # 뒤의 것은 old13이 만든 새 기준일
    a = a[(a["item"].astype(str) == item) & (a.k == 1) & (a.goal == goal) & (a.origin <= obs)].sort_values("origin")
    if len(a):
        z = a.iloc[-1]
        d |= {f"o_{c}": z[c] for c in E.MON7} | {"last": z["last"]}
    p = pd.read_parquet(W / "r10/pred10.parquet", columns=["key", "date", "target", "now", "c10", "g10"])
    p = p[(p.key == E.REP.get(item, item)) & (p.target == "m1") & (p.date <= obs)].sort_values("date")
    if len(p):
        d |= {c: float(p.iloc[-1].now + p.iloc[-1][c]) for c in ("c10", "g10") if np.isfinite(p.iloc[-1][c])}
    for f, cols in ((("learn_ridge_m1",), {"해마다": "ridge13"}), (("learn_tree_m1",), {"해마다": "tree13"}), (("memory_m1", "memory_m1_rep"), {"own": "mem_own", "cat": "mem_cat"})):
        q = pd.concat([pd.read_parquet(OUT / f"{n}.parquet", columns=["key", "date", "now", *cols]) for n in f])
        q = q[(q.key == E.REP.get(item, item)) & (q.date <= obs)].sort_values("date")
        if len(q):
            d |= {v: float(q.iloc[-1].now + q.iloc[-1][c]) for c, v in cols.items()}
    return d


def past(item: str, before: pd.Timestamp) -> list[dict]:
    """앞서 실제로 기록한 전문가 줄. 정답은 공식 채점에서만 가져온다. 시험과 같은 기준일(그달 12~22일)만, 한 달에 마지막 하나."""
    act = {r["forecast_id"]: r["actual"] for r in read(Path(os.environ.get("FARMPRICE_R13_SCORES", OUT / "live/scores13.jsonl"))) if r["round"] == "R13" and r["target"] == "m1" and r["state"] == "공식"}
    out = {}
    for r in read(OUT / "live/experts.jsonl"):
        d = pd.Timestamp(r["observed_at"])
        if r["series"] == item and d < before and 12 <= d.day <= 22 and r["forecast_id"] in act:
            known = pd.Period(r["goal"], "M").end_time.normalize() + 4 * D
            out[r["goal"]] = {"item": item, "name": "NM", "date": d, "goal": r["goal"], "actual": float(np.log(act[r["forecast_id"]])), "known": known, **r["experts"]}
    return [out[k] for k in sorted(out)]


def final(way: str, v: dict, have: int, n: int) -> tuple[float, str]:
    """빈 전문가가 절반을 넘으면 12차."""
    return (v["R12"], "R12(전문가 부족)") if have * 2 < n else (v[way], way)


def main(issued: str) -> None:
    ver = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in CODE)).hexdigest()[:12]
    pick = json.load(open(HERE / "frozen13.json"))["pick"]
    led = [r for r in read(Path(os.environ.get("FARMPRICE_R12_LEDGER", W / "r12/live/forecasts.jsonl"))) if r["kind"] == "price" and r["target_name"] == "m1"]
    g0, out, ex = rows(E.pool(), "NM"), [], []
    for item in SIX:
        r = [x for x in led if x["series"] == item][-1]
        obs, goal = pd.Timestamp(r["observed_at"]), r["target_start"][:7]
        way = pick[f"NM|{item}"]
        g = g0[g0["item"] == item].reset_index(drop=True)
        z = live_row(item, obs, goal, r)
        old = [x for x in past(item, obs) if x["goal"] not in set(g.goal)]
        g = pd.concat([g, pd.DataFrame([*old, z])], ignore_index=True)
        c, cols, w = cands(g, "NM")
        have = int(np.isfinite(g[cols].iloc[-1].astype(float)).sum())
        v = {k: round(float(np.exp(p.iloc[-1])), 1) for k, p in c.items()}
        best, way = final(way, v, have, len(cols))
        fid = f"r13:{r['observed_at']}:{item}:m1:{ver}"
        ex.append({"forecast_id": fid, "series": item, "observed_at": r["observed_at"], "goal": goal, "experts": {k: float(x) for k, x in z.items() if isinstance(x, (float, np.floating)) and np.isfinite(x)}})
        out.append({"research_round": "R13", "issued_at": issued, "model_version": ver, "kind": "price", "series": item, "target_name": "m1", "target_start": r["target_start"], "target_end": r["target_end"], "observed_at": r["observed_at"], "future_status": "순수 미래" if issued[:10] < r["target_start"] else "일부 관측", "scoreable_from": r["scoreable_from"], "unit": r["unit"], "current_price": r["current_price"], "prices": {"r13": best, "S": v["S"], "avgS": v["평균"], "Sfb": v["S+되먹임"], "r12": r["prices"]["r12"]}, "final": way, "coverage": f"{have}/{len(cols)}", "forecast_id": fid})
    for h in (7, 14, 30):
        d = pd.read_parquet(OUT / f"spike_{h}.parquet")
        z = d[d.date >= d.date.max() - 4 * D].sort_values("date").drop_duplicates("key", keep="last")
        for x in z.itertuples():
            e = x.date + h * D
            out.append({"research_round": "R13", "issued_at": issued, "model_version": ver, "kind": "alarm", "series": x.key, "target_name": f"alarm{h}", "target_start": str((x.date + D).date()), "target_end": str(e.date()), "observed_at": str(x.date.date()), "future_status": "일부 관측" if str((x.date + D).date()) <= issued[:10] else "순수 미래", "scoreable_from": str((e + 4 * D).date()), "unit": "확률", "current_price": round(float(np.exp(x.now)), 1), "prices": {"급등 확률": round(float(x.p_in_up), 4), "폭락 확률": round(float(x.p_in_dn), 4)}, "final": "in13", "cut": round(float(x.cut), 4), "alarm": [int(x.a50_in_up), int(x.a50_in_dn)], "forecast_id": f"r13:{x.date.date()}:{x.key}:alarm{h}:{ver}"})
    n = append(OUT / "live/forecasts.jsonl", out, "forecast_id")
    append(OUT / "live/experts.jsonl", ex, "forecast_id")
    print("새로 적은 줄", n, "/", len(out))
    for r in out[:6]:
        print(r["series"], r["target_start"], r["current_price"], r["prices"], r["final"], r["coverage"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--issued", required=True)
    main(ap.parse_args().issued)
