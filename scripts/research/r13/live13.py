"""13차 통합 실전 채점기. 1~12차의 모든 실전 기록(가격, 방향, 급등락 확률, 행동·물량)을 하나의 규칙으로 채점한다.

    python scripts/research/r13/live13.py audit   --out <폴더>                   # 목표 이름·날짜·버전·중복·정답 정의 전수 검사
    python scripts/research/r13/live13.py score   --today 2027-01-05 --out <폴더>  # scores13.jsonl에 덧붙이고 표를 다시 만든다
    python scripts/research/r13/live13.py verify  --out <폴더>                   # 해시 사슬
    python scripts/research/r13/live13.py selftest                              # 과거 값으로 채점기 자체를 시험

환경 변수: FARMPRICE_W(중간 결과), FARMPRICE_RAW(원자료), FARMPRICE_HOME(10차 저장소), FARMPRICE_R12_LEDGER(12차 원장).

약속
  - 옛 원장과 옛 채점 파일은 읽기만 한다. 고친 채점은 scores13.jsonl(해시 사슬)에만 적는다.
  - 모르는 목표 이름은 멈춘다. 짐작해서 하루 가격으로 채점하지 않는다.
  - 정답은 그 회차가 배운 정의로 만든다(공식 성적). 회차끼리 견줄 때는 aT 공식과 같은 산술 평균 하나로 옮긴 공통 성적을 쓴다.
  - 상태는 결과와 상관없이 날짜로만 정한다: 순수 미래 / 일부 관측(목표 기간의 일부가 발행 때 이미 나와 있었음) / 되짚기(발행 때 목표가 끝나 있었음).
  - 같은 목표에 판이 여럿이면 '목표 시작 전에 낸 마지막 판' 하나만 대표로 센다. 정답을 보고 고르지 않는다. 다른 판의 점수도 모두 남긴다.
  - 목표가 끝나고 나흘(부분육 9~11일, 물량 7일, 월 통계 45일) 뒤부터 공식. 그 전은 잠정이며 성적에 넣지 않는다. 정답이 0.05% 넘게 바뀌면 고친 줄을 더한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import targets13 as G
from truth13 import HERE, HOME, W, Truth

REPO = HERE.parents[2]
DOCS = REPO / "docs/research"
OUT13 = W / "r13/live"
R12 = Path(os.environ.get("FARMPRICE_R12_LEDGER", W / "r12/live/forecasts.jsonl"))
KEY = {"garlic": "clove", "양파": "onion", "깐마늘": "clove", "사과": "apple", "배": "pear", "한우": "beef", "돼지": "pork", "통마늘": "bulb"}
TOL = 5e-4
DAY = pd.Timedelta(days=1)


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open(encoding="utf8") if x.strip()] if p.exists() else []


def digest(row: dict, prev: str) -> str:
    return hashlib.sha256((prev + json.dumps({k: v for k, v in row.items() if k != "row_hash"}, ensure_ascii=False, sort_keys=True)).encode()).hexdigest()


def check(rows: list[dict]) -> None:
    prev = "0" * 64
    for i, r in enumerate(rows, 1):
        if r["prev_hash"] != prev or r["row_hash"] != digest(r, prev):
            raise SystemExit(f"scores13 {i}번째 줄이 만든 뒤에 바뀌었습니다. 아무것도 쓰지 않습니다.")
        prev = r["row_hash"]


def append(p: Path, new: list[dict]) -> int:
    old = read(p)
    check(old)
    prev, ids = old[-1]["row_hash"] if old else "0" * 64, {r["score_id"] for r in old}
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("a", encoding="utf8") as f:
        for r in new:
            if r["score_id"] in ids:
                continue
            r = {**r, "prev_hash": prev}
            r["row_hash"] = prev = digest(r, prev)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            ids.add(r["score_id"])
            n += 1
    return n


# ---------------------------------------------------------------- 모든 회차를 한 모양으로

def sources() -> dict[str, Path]:
    s = {"R2": DOCS / "round2/shadow/forecasts.jsonl", **{f"R2:{n}": DOCS / f"round2/shadow/{n}.jsonl" for n in ("beef_daily", "pork_daily", "pork_cuts")}}
    s |= {f"R{r}": DOCS / f"round{r}/live/forecasts.jsonl" for r in range(3, 10)}
    return s | {"R10": HOME / "ledger/forecasts.jsonl", "R11": W / "r11/live/forecasts.jsonl", "R12": R12, "R13": OUT13 / "forecasts.jsonl"}


def blame(p: Path) -> list[tuple[str, str]]:
    """git이 아는 줄마다의 (커밋, 처음 적힌 때 KST). 발행 시각이나 모델 버전이 없는 옛 줄을 메우는 데만 쓴다."""
    try:
        t = subprocess.run(["git", "-C", str(REPO), "blame", "--line-porcelain", str(p.relative_to(REPO))], capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, ValueError, FileNotFoundError):
        return []
    out, c = [], ""
    for line in t.splitlines():
        if re.match(r"[0-9a-f]{40} \d+ \d+", line):
            c = line[:10]
        elif line.startswith("committer-time "):
            when = pd.Timestamp(int(line.split()[1]), unit="s", tz="UTC").tz_convert("Asia/Seoul").isoformat()
        elif line.startswith("\t"):
            out.append((c, when))
    return out


def kst(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_convert("Asia/Seoul").tz_localize(None) if t.tzinfo else t


def first(r: dict, *k):
    return next((r[x] for x in k if r.get(x) not in (None, "")), None)


def unify(only: dict[str, Path] | None = None) -> pd.DataFrame:
    """한 줄 = 예측 하나 × 모델 하나 × 재는 것 하나(가격, 방향, 급등 확률 …)."""
    out = []
    for rnd, p in (only or sources()).items():
        rows = read(p)
        need = any(first(r, "issued_at", "forecast_created_at") is None or first(r, "model_version") is None for r in rows)
        seen = blame(p) if need and REPO in p.parents else []
        for i, r in enumerate(rows):
            name = first(r, "target_name", "target_period", "target")
            ser = str(first(r, "series", "commodity", "item") or "")
            ser = KEY.get(ser, ser)
            obs = first(r, "observed_at", "last_observation_at", "observation_time", "origin", "data_cutoff_at", "data_cutoff")
            iss, ver, guess = first(r, "issued_at", "forecast_created_at"), first(r, "model_version"), []
            if iss is None and i < len(seen):
                iss, _ = seen[i][1], guess.append("발행 시각(깃 기록)")
            if ver is None and i < len(seen):
                ver, _ = f"git:{seen[i][0]}", guess.append("모델 버전(깃 기록)")
            if ver is None:
                ver, _ = "버전 없음", guess.append("모델 버전 모름")
            a, b = first(r, "target_start", "target_period_start"), first(r, "target_end", "target_period_end", "target_date")
            base = {"round": rnd.split(":")[0], "file": rnd, "line": i + 1, "forecast_id": r.get("forecast_id") or f"{rnd}:{i + 1}", "series": ser, "target": str(name), "version": str(ver), "issued": kst(iss) if iss else pd.NaT, "guessed": ", ".join(guess), "replay": bool(r.get("replay")), "basis_name": r.get("basis") or ""}
            if rnd == "R2:pork_cuts":
                c = pd.Period(r["month"], "M")
                s = G.Spec("part_pct", c.start_time, c.end_time.normalize(), None, r["cut"])
                for m in ("by_part_pct", "flat_pct", "lag_pct", "ecm_pct"):
                    out.append({**base, "series": f"pork_cut:{r['part']}", "target": f"{r['cut']}->{r['month']}", "observed": pd.Period(r["cut"], "M").end_time.normalize(), "spec": s, "measure": "변화율", "model": m[:-4], "value": 1 + r[m] / 100, "now": 1.0})
                continue
            s = G.spec(name, obs, a, b, rnd)
            o = pd.Timestamp(str(obs)[:10])
            kind = r.get("kind") or ("behavior" if ser.startswith("pork_behavior:") else "price")
            add = lambda measure, model, value, sp=s, **k: out.append({**base, "observed": o, "spec": sp, "measure": measure, "model": model, "value": value, "now": first(r, "current_price", "current_value", "now"), **k})
            if kind == "behavior":
                if ser.startswith("pork_behavior:"):
                    s = G.Spec("total", s.start, s.end, None)
                elif ser.startswith("소매상"):
                    s = G.Spec("retail", s.start, s.end, 30)
                for m, v in r["prices"].items():
                    add("행동", m, v, s)
                continue
            if kind == "risk":
                add("급등 확률", "p12", r["prices"]["급등 확률"], alarm=r["alarm"][0], edge="log")
                add("폭락 확률", "p12", r["prices"]["폭락 확률"], alarm=r["alarm"][1], edge="log")
                continue
            if kind == "alarm":                                                    # 13차: 기간 안에 한 번이라도 문턱을 넘나
                add("급등 확률", "in13", r["prices"]["급등 확률"], s, alarm=r["alarm"][0], edge="log")
                add("폭락 확률", "in13", r["prices"]["폭락 확률"], s, alarm=r["alarm"][1], edge="log")
                continue
            if s.kind == "direction":
                add("방향", str(r["model_id"]).removeprefix("direction_"), [r[f"probability_{c}"] for c in ("down", "flat", "up")], flat=0.03)
                continue
            if s.kind == "shock":
                add("급등 확률" if s.arg == "up" else "폭락 확률", str(r["model_id"]).removeprefix("shock_"), r["risk_probability"], edge="shock")
                continue
            ps = r["prices"] if isinstance(r.get("prices"), dict) else {str(first(r, "model_name", "model_id", "model") or "모델"): first(r, "predicted_price", "predicted")}
            for m, v in ps.items():
                if v is not None:
                    lo, hi = first(r, "predicted_p10", "prediction_lower", "lower80"), first(r, "predicted_p90", "prediction_upper", "upper80")
                    if isinstance(r.get("interval"), dict) and "80" in r["interval"] and m in ("serve", "final10"):
                        lo, hi = r["interval"]["80"]
                    add("가격", m, float(v), lo=lo, hi=hi)
            # 가격 줄에 함께 적힌 확률(4·7·8·10차). 12차 채점기는 모두 빠뜨렸다
            m0 = next(iter(ps))
            if all(r.get(k) is not None for k in ("p_up", "p_flat", "p_down")):
                q = [float(r[k]) for k in ("p_down", "p_flat", "p_up")]
                t = sum(q)
                add("방향", "확률", [x / t for x in q] if t > 0 else None, flat=0.015 if rnd == "R7" and ser in ("clove", "beef") else 0.03)
            elif all(r.get(k) is not None for k in ("probability_up", "probability_flat", "probability_down")):
                add("방향", m0, [r[f"probability_{c}"] for c in ("down", "flat", "up")], flat=0.03)
            for c, lab in (("up", "급등 확률"), ("down", "폭락 확률")):
                v = first(r, f"p_spike_{c}", f"prob_spike_{c}")
                if v is not None:
                    add(lab, "확률", float(v) / (100 if rnd == "R7" else 1), edge="r7" if rnd == "R7" else "ratio")
    d = pd.DataFrame([x for x in out if x["value"] is not None])
    for c in ("lo", "hi", "alarm", "edge", "flat"):
        if c not in d:
            d[c] = np.nan
    d["kind"], d["start"], d["end"] = [s.kind for s in d.spec], pd.to_datetime([s.start for s in d.spec]), pd.to_datetime([s.end for s in d.spec])
    d["ready"] = d.end + pd.to_timedelta([G.CUT_MONTH_WAIT if s.startswith("pork_cut:") and k == "month" else G.WAIT[k] for s, k in zip(d.series, d.kind)], "D")
    # 발행일 당일의 값은 아직 공개 전으로 본다(10차와 같은 규칙)
    iss = d.issued.dt.normalize()
    d["status"] = np.select([d.replay | (iss > d.end), iss > d.start], ["되짚기", "일부 관측"], "순수 미래")
    d.loc[d.issued.isna(), "status"] = "발행 시각 모름"
    one = d.kind.isin(["mean", "month", "week", "flow", "retail", "shock"])
    d["seen_share"] = np.where(one, ((iss - d.start).dt.days / ((d.end - d.start).dt.days + 1)).clip(0, 1), 0.0)
    d["lead_obs"], d["lead_issue"] = (d.end - d.observed).dt.days, (d.end - iss).dt.days
    return pick(d)


def pick(d: pd.DataFrame) -> pd.DataFrame:
    """대표 판: 같은 회차·모델·줄·목표·관측일에서 목표 시작 전에 낸 마지막 판. 없으면 끝나기 전에 낸 마지막 판. 정답은 보지 않는다."""
    k = ["round", "file", "series", "target", "end", "measure", "model", "observed", "basis_name"]
    rank = d.status.map({"순수 미래": 2, "일부 관측": 1}).fillna(0)
    o = d.assign(_r=rank).sort_values(["_r", "issued", "line"], kind="stable")
    d["primary"] = False
    d.loc[o.drop_duplicates(k, keep="last").index, "primary"] = True
    d.loc[d.status.isin(["되짚기"]), "primary"] = False
    d["versions"] = d.groupby(k, dropna=False).forecast_id.transform("size")
    return d


# ---------------------------------------------------------------- 채점

def edge_log(r, T: Truth) -> float:
    """급등락의 문턱(로그)."""
    if r.edge == "shock":
        return float(np.log1p(0.05 if r.spec.days == 7 else 0.10 if r.spec.days == 14 else 0.15))
    if r.edge == "r7":
        return float(np.log1p(0.10 if r.series in ("onion", "apple", "pear") else 0.05))
    c = T.cuts.get(r.series, np.nan)
    return float(c if r.edge == "log" else np.log1p(c))              # 12차는 로그 변화를 문턱과 바로 견줬다. 배운 대로 채점한다


def judge(d: pd.DataFrame, T: Truth, today: pd.Timestamp) -> pd.DataFrame:
    rows, memo = [], {}
    for r in d.itertuples():
        s, b, why, act, com = r.spec, G.basis(r.round, r.kind, r.series), "", np.nan, np.nan
        q = {"basis": b}
        if r.measure == "행동":
            act, why = T.total(r.series.split(":")[1], s) if s.kind == "total" else T.shop(r.series.split(":")[1], s) if s.kind == "retail" else T.flow(*r.series.split(":"), s)
        elif s.kind == "part_pct":
            part = r.series.split(":")[1]
            a, z = (T.parts.get((f"pork|all|{part}|M", str(x)[:7] + "-01"), np.nan) for x in (s.end, s.arg))
            act, why = (a / z, "") if np.isfinite(a) and np.isfinite(z) else (np.nan, "자료 대기")
        elif b == "parts":
            act = T.parts.get((f"pork|all|{r.series.split(':')[1]}|{'W' if s.kind == 'week' else 'M'}", str(s.start.date())), np.nan)
            why = "" if np.isfinite(act) else "자료 대기"
        else:
            k = (b, r.series, s.kind, s.start, s.end)
            if k not in memo:
                memo[k] = T.window(T.series(b, r.series), G.Spec("mean", s.start, s.end, s.days) if s.kind == "shock" else s, today)
            act, why = memo[k]
        if today < s.end + DAY and not why:
            act, why = np.nan, "목표 기간이 아직 끝나지 않음"
        if why:
            rows.append({"i": r.Index, "why": why, **q})
            continue
        q |= {"actual": act}
        if r.measure in ("가격", "행동", "변화율"):
            q["ape"] = abs(r.value / act - 1) * 100
            q["now_ape"] = abs(float(r.now) / act - 1) * 100 if r.now not in (None, "") and r.now == r.now else np.nan
            if pd.notna(r.lo) and pd.notna(r.hi):
                q["in80"] = bool(r.lo <= act <= r.hi)
            if r.measure == "가격" and b == "geo5":                     # 공통 정의(산술 평균)로 옮긴 점수
                x, g = T.arith[r.series], T.geo[r.series]
                com, _ = T.window(x, s, today)
                o = min(r.observed, x.index[-1])
                q["ape_common"] = abs(r.value * np.exp(x.asof(o) - g.asof(o)) / com - 1) * 100
                q["actual_common"] = com
            elif r.measure == "가격":
                q["ape_common"], q["actual_common"] = q["ape"], act
        else:
            x = T.series(b, r.series)
            base = x.asof(r.observed)
            move = float(np.log(act) - base)
            if r.measure == "방향":
                f = np.log1p(r.flat)
                k = 2 if move > f else 0 if move < -f else 1
                p = np.array(r.value, float)
                q |= {"event": k, "brier": float(((p - np.eye(3)[k]) ** 2).sum()), "hit": bool(int(p.argmax()) == k)}
            else:
                c, sg = edge_log(r, T), 1 if r.measure == "급등 확률" else -1
                if s.kind == "shock":
                    w = x[s.start : s.end]
                    e = bool(len(w) and (sg * (w - base)).max() >= (c if sg > 0 or s.arg == "in" else -np.log(2 - np.exp(c))))
                else:
                    e = bool(sg * move > c) if np.isfinite(c) else None
                if e is None:
                    rows.append({"i": r.Index, "why": "문턱이 정해지지 않은 줄", **q})
                    continue
                q |= {"event": int(e), "brier": float((float(r.value) - e) ** 2)}
        rows.append({"i": r.Index, "why": "", **q})
    return d.join(pd.DataFrame(rows).set_index("i"))


def score(today: str, out: Path, T: Truth | None = None) -> pd.DataFrame:
    t, T = pd.Timestamp(today), T or Truth()
    d = judge(unify(), T, t)
    out.mkdir(parents=True, exist_ok=True)
    for c in ("event", "brier", "hit", "in80", "actual_common", "ape_common"):
        if c not in d:
            d[c] = np.nan
    d["state"] = np.where(d.why != "", "대기", np.where(d.ready <= t, "공식", "잠정"))
    done = d[d.state != "대기"]
    had, new = {}, []
    for r in read(out / "scores13.jsonl"):
        had[r["key"]] = r
    for r in done.itertuples():
        key = f"{r.file}|{r.forecast_id}|{r.line}|{r.model}|{r.measure}"
        old = had.get(key)
        if old and old["state"] == r.state and abs(r.actual / old["actual"] - 1) <= TOL:
            continue
        rev = old["revision"] + 1 if old else 0
        val = r.value if isinstance(r.value, list) else float(r.value)
        num = lambda v, n=4: None if v is None or v != v else round(float(v), n)
        new.append({"score_id": f"{key}#{rev}", "key": key, "revision": rev, "round": r.round, "forecast_id": r.forecast_id, "series": r.series, "target": r.target, "kind": r.kind, "measure": r.measure, "model": r.model, "version": r.version, "issued": str(r.issued), "observed": str(r.observed.date()), "target_start": str(r.start.date()), "target_end": str(r.end.date()), "status": r.status, "primary": bool(r.primary), "state": r.state, "basis": r.basis,
                    "predicted": val, "actual": num(r.actual), "ape": num(r.ape), "ape_common": num(r.ape_common), "now_ape": num(r.now_ape), "event": num(r.event), "brier": num(r.brier, 6), "in80": None if r.in80 != r.in80 else bool(r.in80), "scored_on": today})
    n = append(out / "scores13.jsonl", new)
    d.drop(columns="spec").assign(value=d.value.astype(str)).to_csv(out / "live13_all.csv", index=False)
    s = summary(d)
    s.to_csv(out / "live13_summary.csv", index=False)
    w = d[(d.state == "대기") & (d.status != "되짚기")].groupby(["round", "measure", "kind", "why"]).agg(n=("line", "size"), first_ready=("ready", "min"), last_ready=("ready", "max")).reset_index()
    w.to_csv(out / "live13_waiting.csv", index=False)
    print(f"기록 {len(d)}줄, 채점 {len(done)}줄(공식 {(d.state == '공식').sum()}, 잠정 {(d.state == '잠정').sum()}), 새로 적음 {n}")
    return d


def summary(d: pd.DataFrame) -> pd.DataFrame:
    """대표 판만, 상태·공식 여부별로. 한 목표일에 몰린 점수는 서로 독립이 아니므로 목표 끝날의 가짓수를 함께 적는다."""
    z = d[(d.state != "대기") & d.primary]
    if z.empty:
        return pd.DataFrame()
    g = z.groupby(["state", "status", "round", "measure", "kind", "target", "model"])
    return g.agg(n=("line", "size"), ends=("end", "nunique"), series=("series", "nunique"), ape=("ape", "mean"), ape_common=("ape_common", "mean"), now_ape=("now_ape", "mean"), brier=("brier", "mean"), in80=("in80", lambda x: pd.to_numeric(x, errors="coerce").mean())).reset_index()


# ---------------------------------------------------------------- 전수 검사

def audit(out: Path) -> pd.DataFrame:
    d = unify()
    one = d.drop_duplicates(["file", "line"])
    rows = []
    add = lambda no, what, rnd, n, detail="", fix="": rows.append({"no": no, "check": what, "round": rnd, "rows": int(n), "detail": detail, "fix": fix})
    p = d[(d.measure == "가격") & ~d.series.str.startswith("pork_cut") & (d["round"] != "R12") & (d.file.isin(sources()))]
    for rnd, g in p.groupby("round", sort=False):                      # 1. 12차 채점기가 평균을 하루 가격으로 읽은 줄
        avg = g[g.kind.isin(["mean", "month"])]
        bad = avg[[not G.old12_span(t) or (t == "next_month" and rnd == "R2") for t in avg.target]]
        add(1, "기간 평균 목표를 하루 가격으로 채점하던 이름", rnd, bad.drop_duplicates(["file", "line"]).shape[0], ", ".join(sorted({re.sub(r"\d{4}-\d{2}", "YYYY-MM", t) for t in bad.target})), "이름표(targets13)로 읽고 모르는 이름은 멈춤")
    for (rnd, m), g in d.groupby(["round", "measure"], sort=False):
        if m != "가격":
            add(2, "12차 채점기가 채점하지 않던 유형", rnd, len(g), m, "정답 수집과 채점을 만듦")
    for rnd, g in d[d.measure == "가격"].groupby("round", sort=False):
        add(3, "정답 가격의 정의", rnd, g.drop_duplicates(["file", "line"]).shape[0], ", ".join(sorted({G.basis(rnd, k, s) for k, s in zip(g.kind, g.series)})), "회차가 배운 정의로 채점하고 공통 정의 점수를 따로 적음")
    for rnd, g in one.groupby("round", sort=False):
        q = g[g.kind.isin(["point"]) & (g.replay == False)]  # noqa: E712
        gap = (q.end - q.observed).dt.days - pd.Series([s.days for s in q.spec], q.index, dtype=float)
        if len(q):
            add(4, "목표일이 '관측일 + 배운 기간'보다 먼 줄", rnd, (gap != 0).sum(), str(gap[gap != 0].astype(int).value_counts().to_dict()) if (gap != 0).any() else "", "목표는 적힌 날로 두고 실제 기간(lead_obs)을 함께 적음")
        lag = (g.issued.dt.normalize() - g.observed).dt.days
        add(5, "발행일과 자료 기준일이 이틀 넘게 벌어짐", rnd, (lag > 2).sum(), f"차이(일) {lag.dropna().astype(int).value_counts().sort_index().to_dict()}", "발행일 기준 남은 날(lead_issue)을 함께 적음")
        add(6, "모델 버전이나 발행 시각이 비어 있음", rnd, (g.guessed != "").sum(), ", ".join(sorted(set(g.guessed) - {""})), "깃에 처음 적힌 커밋·시각으로 메우고 짐작이라고 표시")
        add(7, "발행 때 목표가 이미 끝나 있던 예측", rnd, (g.status == "되짚기").sum(), "", "'되짚기'로 표시하고 성적에서 뺌")
        add(8, "목표 기간의 일부가 이미 지난 예측", rnd, (g.status == "일부 관측").sum(), f"지난 몫 가운데 값 {g[g.status == '일부 관측'].seen_share.median():.0%}" if (g.status == "일부 관측").any() else "", "순수 미래와 따로 셈")
    for rnd, g in d.groupby("round", sort=False):
        k = ["file", "series", "target", "end", "measure", "model", "observed", "basis_name"]
        z = g.groupby(k, dropna=False).forecast_id.size()
        add(9, "같은 관측일·목표에 판이 여럿", rnd, (z > 1).sum(), f"가장 많은 것 {z.max()}판", "목표 시작 전 마지막 판 하나만 대표로 셈(결과를 보지 않고 정한 규칙)")
        add(10, "같은 예측 번호가 두 번", rnd, one[one["round"] == rnd].forecast_id.duplicated().sum(), "", "")
    r = pd.DataFrame(rows).sort_values(["no", "round"], key=lambda s: s.str[1:].astype(int) if s.name == "round" else s, kind="stable")
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "live13_audit.csv", index=False)
    print(r.to_string())
    return r


# ---------------------------------------------------------------- 채점기 시험

def selftest() -> None:
    """정답을 아는 과거에 가짜 기록을 만들어, 배울 때 쓴 정답과 같은 값이 나오는지 본다."""
    T, bad = Truth(), []
    t = pd.Timestamp("2026-12-30")
    f = pd.read_parquet(W / "r10/pred10.parquet", columns=["key", "date", "target", "now", "y"])
    f = f[f.y.notna() & f.target.isin(["d1", "d3", "d7", "d14", "d30", "a7", "a30", "m0", "m1", "m3", "m6"])].sample(frac=1, random_state=13).groupby(["key", "target"]).head(6)
    e, n = [], 0
    for r in f.itertuples():
        a, _ = T.window(T.series("auction" if r.key in ("beef", "pork") else "arith5", r.key), G.spec(r.target, r.date), t)
        want = float(np.exp(r.y + r.now))
        e.append({"what": f"가격 {r.target}", "err": abs(a / want - 1) if np.isfinite(a) else np.nan})
    b = pd.read_parquet(W / "r12/behav_ship.parquet")
    b = b[b.y.notna() & (b.date > "2023-01-01")].groupby(["actor", "h"]).sample(80, random_state=13)
    for r in b.itertuples():
        a, _ = T.flow(r.actor, r.key, G.spec(f"b{r.h}", r.date))
        e.append({"what": f"{r.actor} b{r.h}", "err": abs(a / float(np.exp(r.y)) - 1) if np.isfinite(a) else np.nan})
    m = pd.read_parquet(W / "r12/behav_margin.parquet")
    m = m[m.y.notna()].groupby("key").sample(15, random_state=13)
    for r in m.itertuples():
        a, _ = T.shop(r.key, G.Spec("retail", r.date + DAY, r.date + 30 * DAY, 30))
        e.append({"what": "소매가 b30", "err": abs(a / float(np.exp(r.y)) - 1) if np.isfinite(a) else np.nan})
    q = pd.DataFrame(e)
    r = q.groupby("what").err.agg(n="size", no_answer=lambda x: x.isna().sum(), over_0_1pct=lambda x: (x > 1e-3).sum(), max="max")
    print(r.to_string())
    s = pd.DataFrame(read(DOCS / "round2/shadow/scores.jsonl")).set_index("forecast_id")       # 2차가 스스로 매긴 28건
    d = unify({"R2": sources()["R2"]})
    d = judge(d[d.forecast_id.isin(s.index)], T, t).set_index("forecast_id")
    a = d[d.measure == "가격"]
    print("2차 자체 채점과 같은 정답:", int((np.abs(a.actual / s.actual_price.reindex(a.index) - 1) < 1e-4).sum()), "/", len(a), " Brier 같은 줄:", int((np.abs(d.brier - s.brier.reindex(d.index)) < 1e-3).sum()), "/", int(s.brier.notna().sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("audit", "score", "verify", "selftest"))
    ap.add_argument("--today", default=str(pd.Timestamp.now(tz="Asia/Seoul").date()))
    ap.add_argument("--out", type=Path, default=W / "r13/live")
    a = ap.parse_args()
    if a.cmd == "audit":
        audit(a.out)
    elif a.cmd == "score":
        x = score(a.today, a.out)
        print(summary(x).round(3).to_string())
    elif a.cmd == "verify":
        R = read(a.out / "scores13.jsonl")
        check(R)
        print(len(R), "줄, 해시 사슬 이상 없음")
    else:
        selftest()
