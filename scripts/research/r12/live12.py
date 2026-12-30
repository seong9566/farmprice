"""실전 기록의 통합 점검·채점·12차 기록. 옛 원장은 읽기만 하고, 12차 원장은 덧붙이기만 한다. 예약 실행은 등록하지 않는다.

    python scripts/research/r12/live12.py audit                      # live12_audit.csv(문제 목록), live12_all.parquet(모든 회차를 한 모양으로)
    python scripts/research/r12/live12.py record --issued 2026-12-30T12:00:00+09:00   # r12/live/forecasts.jsonl에 덧붙임
    python scripts/research/r12/live12.py score --today 2026-12-30    # 공식(공개 대기 규칙을 지난 것)과 잠정을 따로. scores.jsonl에 덧붙임
    python scripts/research/r12/live12.py verify                     # 해시 사슬과 규칙 검사(하나라도 어기면 종료 코드 1)

규칙
  - 줄마다 앞 줄의 해시를 담는다. 같은 forecast_id는 다시 쓰지 않는다. 지난 줄이 바뀌었으면 아무것도 쓰지 않고 멈춘다.
  - 목표 기간은 '마지막 관측일'에서 센다(배울 때와 같음). 발행 때 이미 가격이 나온 목표는 적지 않는다. 일부가 지나간 평균 목표는 '일부 관측'으로 표시한다.
  - 공식 채점은 목표 기간이 끝나고 4일 뒤부터(10차와 같음). 그 전에 값이 나와 있으면 '잠정'으로만 적고 성적 합계에 넣지 않는다.
  - 같은 자료(관측일·모델 버전)로 다시 내면 id가 같아 새 줄이 생기지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common12 import HERE, OUT, RAW, SIX, W, ape

REPO = HERE.parents[2]
DOCS = REPO / "docs/research"
LIVE = OUT / "live"
SPAN = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d21": 21, "d30": 30, "d60": 60, "a7": 7, "a30": 30}
NAME = {"양파": "onion", "깐마늘": "clove", "garlic": "clove", "사과": "apple", "배": "pear", "한우": "beef", "돼지": "pork", "통마늘": "bulb"}
WAIT = 4


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open(encoding="utf8")] if p.exists() else []


def digest(row: dict, prev: str) -> str:
    return hashlib.sha256((prev + json.dumps({k: v for k, v in row.items() if k != "row_hash"}, ensure_ascii=False, sort_keys=True)).encode()).hexdigest()


def check(rows: list[dict]) -> None:
    prev = "0" * 64
    for i, r in enumerate(rows, 1):
        if r["prev_hash"] != prev or r["row_hash"] != digest(r, prev):
            raise SystemExit(f"{i}번째 줄이 만든 뒤에 바뀌었습니다. 아무것도 쓰지 않습니다.")
        prev = r["row_hash"]


def append(p: Path, new: list[dict], key: str) -> int:
    old = read(p)
    check(old)
    seen, prev = {r[key] for r in old}, old[-1]["row_hash"] if old else "0" * 64
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("a", encoding="utf8") as f:
        for r in new:
            if r[key] in seen:
                continue
            r = {**r, "prev_hash": prev}
            r["row_hash"] = prev = digest(r, prev)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            seen.add(r[key])
            n += 1
    return n


# ---------------------------------------------------------------- 옛 원장 모으기

def first(r: dict, *k):
    return next((r[x] for x in k if r.get(x) not in (None, "")), None)


def sources() -> dict[str, Path]:
    s = {f"R{p.parts[-3][5:]}" if p.parts[-2] == "live" else "R2": p for p in sorted(DOCS.glob("round*/*/forecasts.jsonl"))}
    s |= {"R10": W / "r10x/home/ledger/forecasts.jsonl", "R11": W / "r11/live/forecasts.jsonl"}
    s |= {f"R2:{n}": DOCS / f"round2/shadow/{n}.jsonl" for n in ("beef_daily", "pork_daily", "pork_cuts")}
    return dict(sorted(s.items(), key=lambda t: int(t[0].split(":")[0][1:])))


def unify() -> pd.DataFrame:
    out = []
    for rnd, p in sources().items():
        for i, r in enumerate(read(p)):
            t = first(r, "target_name", "target_period", "target", "target_month")
            ser = str(first(r, "series", "commodity", "item") or "")
            ps = r["prices"] if isinstance(r.get("prices"), dict) else {str(first(r, "model_name", "model_id", "model") or "모델"): first(r, "predicted_price", "predicted", "prediction")}
            iss = first(r, "issued_at", "forecast_created_at", "created_at", "made_at")
            end = first(r, "target_end", "target_period_end", "target_date", "goal")
            for m, v in ps.items():
                out.append({"round": rnd, "line": i + 1, "forecast_id": r.get("forecast_id", f"{rnd}:{i}"), "series": NAME.get(ser, ser), "target": str(t), "model": m, "role": r.get("model_role"), "version": first(r, "model_version", "code", "version"), "issued": iss, "observed": first(r, "observed_at", "last_observation_at", "data_cutoff", "data_cutoff_at", "observation_time", "prediction_origin", "origin", "date"), "start": first(r, "target_start", "target_period_start", "target_date", "goal"), "end": end, "scoreable_from": first(r, "scoreable_from", "actual_available_at"), "predicted": v, "current": first(r, "current_price", "current_value", "now"), "replay": bool(r.get("replay")), "status": r.get("future_status")})
    d = pd.DataFrame(out)
    for c in ("issued", "observed", "start", "end"):
        d[c + "_d"] = pd.to_datetime(d[c].astype(str).str.replace(r"(\+|Z).*$", "", regex=True).str[:10], errors="coerce", format="mixed")
    return d


def history(p: Path) -> tuple[int, str]:
    """git에 남은 지난 판이 지금 파일의 앞부분과 같은가(지난 예측을 고치지 않았는가)."""
    rel = p.relative_to(REPO)
    log = subprocess.run(["git", "-C", str(REPO), "log", "--format=%H", "--", str(rel)], capture_output=True, text=True).stdout.split()
    now = p.read_text(encoding="utf8").splitlines()
    for c in log:
        old = subprocess.run(["git", "-C", str(REPO), "show", f"{c}:{rel}"], capture_output=True, text=True).stdout.splitlines()
        if now[: len(old)] != old:
            return len(log), f"{c[:7]} 판과 다름"
    return len(log), "앞부분 같음"


def audit() -> None:
    d = unify()
    d.to_parquet(OUT / "live12_all.parquet")
    rows = []
    add = lambda no, what, rnd, n, detail, state: rows.append({"no": no, "check": what, "round": rnd, "count": n, "detail": detail, "state": state})
    one = d.drop_duplicates(["round", "line"])
    for rnd, g in one.groupby("round", sort=False):
        dup = int(g.forecast_id.duplicated().sum())
        add(1, "같은 예측 번호가 두 번", rnd, dup, "", "문제 없음" if dup == 0 else "문제")
    for rnd, p in sources().items():
        if REPO in p.parents:
            n, s = history(p)
            add(2, "지난 예측을 고쳤나(git 판 대조)", rnd, n, s, "문제 없음" if s == "앞부분 같음" else "문제")
        else:
            R = read(p)
            h = "row_hash" if "row_hash" in R[0] else "hash"
            bad = sum(b.get("prev_hash") != a.get(h) for a, b in zip(R, R[1:]))
            add(2, "지난 예측을 고쳤나(해시 사슬)", rnd, len(R), f"끊긴 곳 {bad}", "문제 없음" if bad == 0 else "문제")
    g = one[one.target.isin(SPAN) & one.end_d.notna() & one.observed_d.notna()]
    g = g.assign(gap=(g.end_d - g.observed_d).dt.days - g.target.map(SPAN), lag=(g.issued_d - g.observed_d).dt.days)
    for rnd, q in g.groupby("round", sort=False):
        off = q[q.gap != 0]
        add(3, "목표일이 '마지막 관측일 + 기간'과 다름", rnd, len(off), f"차이(일) {off.gap.value_counts().to_dict()}" if len(off) else "", "문제 없음" if off.empty else "정의 차이: 발행일에서 셈. 모델은 관측일에서 센 기간을 배웠으므로 그만큼 먼 날을 맞히는 셈")
    s = read(DOCS / "round2/shadow/scores.jsonl")
    m = one[one["round"] == "R2"].set_index("forecast_id")
    early = sum(pd.Timestamp(x["evaluated_at"]).tz_convert("Asia/Seoul").tz_localize(None) < pd.Timestamp(str(m.end[x["forecast_id"]])[:10]) + pd.Timedelta(days=WAIT) for x in s)
    add(4, "정답 공개 대기(목표 뒤 4일) 전에 채점", "R2", early, f"{len(s)}건 가운데. 값은 이미 나와 있었지만 뒤에 고쳐질 수 있다", "잠정 채점으로 다시 표시" if early else "문제 없음")
    ten = read(W / "r10x/home/ledger/scores.jsonl")
    add(4, "정답 공개 대기 전에 채점", "R10", 0, f"채점 {len(ten)}건의 상태: {pd.Series([str(x.get('status') or x.get('state')) for x in ten]).value_counts().to_dict()}", "발행 전에 지난 날을 맞힌 것이라 성적에서 뺌")
    for rnd, q in one.groupby("round", sort=False):
        n = int(q.version.isna().sum() + (q.version == "").sum())
        add(5, "모델 버전이 비어 있음", rnd, n, "", "문제 없음" if n == 0 else "버전 없이 남음. 옛 줄은 고치지 않고 회차 이름으로 구분")
    for rnd, q in one.groupby("round", sort=False):
        lag = (q.issued_d - q.observed_d).dt.days
        add(6, "발행일과 자료 기준일의 차이(일)", rnd, len(q), str(lag.value_counts().to_dict()), "기록 있음" if lag.notna().any() else "기준일이 적혀 있지 않음")
    c = d[(d["round"] == "R11")]
    add(7, "11차 행동 모델 C의 실전 기록", "R11", int(c.model.str.fullmatch("C|C11").sum()), "11차는 F와 가상시장만 적었다", "없음 → 12차 원장에 C11을 적음")
    add(8, "돼지 두 연구(2차 일별 릿지와 10차)를 합친 모델 기록", "R2·R10", 0, "", "없음 → 12차 원장에 mix12와 재료를 함께 적음")
    a = one[(one["round"] == "R10") & ~one.replay].observed.astype(str).str[:10].value_counts().to_dict()
    b = one[one["round"] == "R11"].observed.astype(str).str[:10].value_counts().to_dict()
    add(9, "10차와 11차의 자료 기준일", "R10·R11", 0, f"R10 {a} / R11 {b}", "기준일은 같음. 학습에 쓰는 '정답 확정일' 규칙은 다름(11차 parity11.ready). 12차 새 재료는 정답 확정 뒤에만 배운다")
    late = one[(one.issued_d > one.start_d) & ~one.replay]
    for rnd, q in late.groupby("round", sort=False):
        full = int((q.issued_d > q.end_d).sum())
        add(10, "발행일보다 목표 시작이 앞섬(지나간 구간이 섞임)", rnd, len(q), f"목표가 이미 다 끝난 것 {full}건", "평균 목표의 일부 관측" if full == 0 else "문제: 성적에서 뺌")
    for rnd, q in one[one.end_d.isna()].groupby("round", sort=False):
        add(12, "목표 끝날이 적혀 있지 않아 날짜 점검을 못 함", rnd, len(q), "", "점검 못 함(기간 이름으로만 채점 가능)")
    k = d[~d.replay].groupby(["round", "series", "target", "model", "observed"]).agg(n=("forecast_id", "nunique"), days=("issued_d", "nunique"), v=("predicted", "nunique")).reset_index()
    for rnd, q in k.groupby("round", sort=False):
        r = q[q.n > 1]
        add(11, "새 자료 없이 다시 낸 예측", rnd, len(r), f"값까지 같은 것 {int((r.v == 1).sum())}", "문제 없음" if r.empty else "같은 관측일의 판이 여럿. 성적은 마지막 판만 센다")
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "live12_audit.csv", index=False)
    print(r.to_string())
    print(one.groupby("round", sort=False).agg(n=("line", "size"), first=("issued_d", "min"), last=("issued_d", "max"), next_end=("end_d", "min")))


# ---------------------------------------------------------------- 정답

def truth() -> dict[str, pd.Series]:
    """2026-12-29까지의 로그 가격. 채소·과일은 새로 받은 지역 도매가(2차 정의)의 하루 변화를 10차 계열에 이어 붙인다(정의 차이 0.5% 안팎)."""
    sys.path.insert(0, str(HERE.parent / "r2"))
    import daily as D2
    from live12_model import wide

    f = pd.read_parquet(OUT / "frame10.parquet", columns=["key", "date", "now"])
    out = {k: g.set_index("date").now.sort_index() for k, g in f.groupby("key")}
    for i, k in (("onion", "onion"), ("garlic", "clove"), ("apple", "apple"), ("pear", "pear")):
        p, x = D2.load(RAW.parent, i).price, out[k]
        new = p[p.index > x.index[-1]]
        base = p.asof(x.index[-1])
        out[k] = pd.concat([x, new - base + x.iloc[-1]])
    for i in ("beef", "pork"):
        p, x = wide(RAW / "ekape_auction_recent" / i, i).price, out[i]
        out[i] = pd.concat([x, p[p.index > x.index[-1]]])
    return out


# ---------------------------------------------------------------- 12차 기록

def c11(o: pd.Timestamp, item: str, a: dict[int, float]) -> dict[int, float]:
    """11차 행동 모델 C를 오늘 한 줄에. a: k → A의 로그 가격."""
    sys.path[:0] = [str(HERE.parent / "r11")]
    import others11 as X
    import resid11 as R

    if item in ("onion", "pork"):
        z = pd.read_parquet(W / f"r11/head_{item}.parquet")
        if item == "onion":
            cols, f = R.C, R.features(o)
        else:
            import pork11 as P

            cols, f = ["b_ship", "b_mem", "b_import"], P.features(o)
    else:
        z = pd.read_parquet(W / "r11/head_others.parquet")
        z, cols, f = z[z["item"] == item], X.SETS[item][1], X.feats(item, o)
    x, out = np.nan_to_num(np.array([[f[c] for c in cols]], float)), {}
    for k, v in a.items():
        t = z[(z.k == k) & z.A.notna() & z.actual.notna() & (pd.PeriodIndex(z.goal, freq="M").end_time + pd.Timedelta(days=3) < pd.Timestamp(o.year, 1, 1))]
        out[k] = float(v + R.ridge(t[cols].fillna(0).to_numpy(float), (t.actual - t.A).to_numpy(), x, 1.0)[0])
    return out


def record(issued: str) -> None:
    ver = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(HERE.glob("*12*.py")) if p.name in ("path12.py", "tab12.py", "live12_model.py", "score12.py", "behav12.py", "risk12.py", "live12.py", "common12.py")) + (HERE / "choice12.csv").read_bytes()).hexdigest()[:12]
    ch = pd.read_csv(HERE / "choice12.csv").set_index(["item", "target"]).final
    c10 = pd.read_csv(HERE.parent / "r10/choice10.csv")
    c10 = {s: c10[c10.space == s].set_index(["key", "target"]).final for s in ("old", "pool")}
    p = pd.read_parquet(W / "r10/pred10.parquet", columns=["key", "date", "target", "now", "c10", "g10"])
    pa = pd.read_parquet(OUT / "path12.parquet", columns=["key", "date", "target", "now", "path12"])
    tb = pd.concat([pd.read_parquet(f) for f in [*OUT.glob("tab_*_*.parquet"), *OUT.glob("tablive_*.parquet")]])
    lv = pd.concat([pd.read_parquet(OUT / f"liv_{i}.parquet") for i in ("beef", "pork")])
    serve = {(r["series"], r["target_name"]): r["prices"].get("serve") for r in read(W / "r10x/home/ledger/forecasts.jsonl") if not r.get("replay")}
    r2 = pd.concat([pd.read_parquet(OUT / "r2new/livestock_formal.parquet"), pd.read_parquet(W / "r2/livestock_formal_pork.parquet")])  # 한우는 12-29 자료까지 같은 코드로 다시 돌린 것(지난 값과 모두 같음)
    T, rows = truth(), []
    LAB = {"d3": "D3", "d7": "D7", "d14": "D14", "d30": "D30", "a30": "A30", "m1": "NM", "m3": "M3", "m6": "M6"}
    unit = {"beef": "원/kg(거세 경락)", "pork": "원/kg(탕박 경락)"}
    put = lambda **k: rows.append({"research_round": "R12", "issued_at": issued, "model_version": ver, **k})
    for i in SIX:
        o = p[p.key == i].date.max()
        now = float(p[(p.key == i) & (p.date == o)].now.iloc[0])
        at = lambda d, t, c: next(iter(d[(d.key == i) & (d.date == o) & (d.target == t)][c]), np.nan)
        m = o.to_period("M")
        A = {}
        for t in LAB:
            if t[0] == "m":
                v = serve.get((i, t))
                A[t] = np.log(v) if v else now + at(p, t, "g10")
            else:
                src = c10["old"].get((i, LAB[t]), c10["pool"].get((i, LAB[t]), "g10" if i in ("beef", "pork") else "c10"))
                A[t] = now + at(p, t, src if src in ("c10", "g10") else "c10")
        C = c11(o, i, {k: A[f"m{k}"] for k in (1, 3, 6)})
        for t, lab in LAB.items():
            q = {"path12": now + at(pa, t, "path12"), "tab12": at(tb, t, "tab12"), "C11": C.get(int(t[1:])) if t[0] == "m" else np.nan}
            if i in ("beef", "pork"):
                l0 = at(lv, t, "now")
                q["liv12"] = at(lv, t, "liv12") - l0 + (now if t[0] != "m" else l0)
                e = r2[(r2["item"] == i) & (r2.date == o) & (r2.target == {"a30": "avg30", "m1": "next_month"}.get(t, t))]
                if len(e):
                    q["r2"] = float(e.ridge_heads.iloc[0] - e.now.iloc[0]) + (now if t[0] != "m" else float(e.now.iloc[0]))
            q = {k: float(v) for k, v in q.items() if v is not None and np.isfinite(v)}
            mix = float(np.mean([A[t], *q.values()]))
            fin = ch.get((i, lab), "A")
            a, b = (o + pd.Timedelta(days=1 if t[0] == "a" else SPAN[t]), o + pd.Timedelta(days=SPAN[t])) if t[0] != "m" else ((m + int(t[1:])).start_time, (m + int(t[1:])).end_time.normalize())
            if t[0] == "d" and b <= T[i].index[-1]:
                continue
            put(kind="price", series=i, target_name=t, target_start=str(a.date()), target_end=str(b.date()), observed_at=str(o.date()), future_status="일부 관측" if a <= pd.Timestamp(issued[:10]) else "순수 미래", scoreable_from=str((b + pd.Timedelta(days=WAIT)).date()), unit=unit.get(i, "원/kg(중도매인 판매가격)"), current_price=round(float(np.exp(now)), 1), prices={k: round(float(np.exp(v)), 1) for k, v in {"R10 최종 A": A[t], **q, "mix12": mix, "r12": mix if fin == "mix12" else A[t]}.items()}, final=fin, forecast_id=f"r12:{o.date()}:{i}:{t}:{ver}")
    for f, unit_ in (("ship", "하루 물량(로그의 지수)"), ("margin", "소매가(원)")):
        b = pd.read_parquet(OUT / f"behav_{f}.parquet")
        for (ac, k, h), g in b.groupby(["actor", "key", "h"]):
            z = g[g.date == g.date.max()].iloc[0]
            if pd.Timestamp(z.date) < pd.Timestamp("2026-12-15") or np.isfinite(z.y):
                continue
            e = z.date + pd.Timedelta(days=int(h))
            put(kind="behavior", series=f"{ac}:{k}", target_name=f"b{h}", target_start=str((z.date + pd.Timedelta(days=1)).date()), target_end=str(e.date()), observed_at=str(z.date.date()), future_status="일부 관측", scoreable_from=str((e + pd.Timedelta(days=7)).date()), unit=unit_, current_price=None, prices={c: round(float(np.exp(z[c])), 1) for c in ("beh12", "qty12", "last") if np.isfinite(z[c])}, final="beh12", forecast_id=f"r12:{z.date.date()}:{f}:{k}:b{h}:{ver}")
    for h in (7, 14, 30):
        u, d = (pd.read_parquet(OUT / f"risk_{h}_{s}.parquet") for s in ("up", "dn"))
        o = u.date.max()
        z = u[u.date >= o - pd.Timedelta(days=4)].sort_values("date").drop_duplicates("key", keep="last").merge(d[["key", "date", "p12", "alarm"]], on=["key", "date"], suffixes=("", "_dn"))
        for r in z.itertuples():
            e = r.date + pd.Timedelta(days=h)
            put(kind="risk", series=r.key, target_name=f"risk{h}", target_start=str(e.date()), target_end=str(e.date()), observed_at=str(r.date.date()), future_status="순수 미래", scoreable_from=str((e + pd.Timedelta(days=WAIT)).date()), unit="확률", current_price=round(float(np.exp(r.now)), 1), prices={"급등 확률": round(float(r.p12), 4), "폭락 확률": round(float(r.p12_dn), 4)}, final="p12", cut=round(float(r.cut), 4), alarm=[int(r.alarm), int(r.alarm_dn)], forecast_id=f"r12:{r.date.date()}:{r.key}:risk{h}:{ver}")
    n = append(LIVE / "forecasts.jsonl", rows, "forecast_id")
    k = pd.DataFrame(rows)
    print("새로 적은 줄", n, "/", len(rows), k.groupby("kind").size().to_dict())
    for r in rows[:48]:
        if r["target_name"] in ("d7", "d30", "m1"):
            print(r["series"], r["target_name"], r["current_price"], r["prices"])


def value(x: pd.Series, a: pd.Timestamp, b: pd.Timestamp) -> float:
    if x.index[-1] < b:
        return np.nan
    if a == b:
        q = x[a : a + pd.Timedelta(days=3)]
        return float(np.exp(q.iloc[0])) if len(q) else np.nan
    q = x[a:b]
    return float(np.exp(q).mean()) if len(q) >= (3 if (b - a).days < 10 else 5) else np.nan


def score(today: str) -> None:
    T, t = truth(), pd.Timestamp(today)
    d = unify()
    d = d[~d.replay & d.series.isin(T) & d.predicted.map(lambda v: isinstance(v, (int, float)) and v > 100)].copy()
    r12 = read(LIVE / "forecasts.jsonl")
    r12 = list({(r["kind"], r["series"], r["target_name"], r["observed_at"]): r for r in r12}.values())           # 같은 기준일의 판이 여럿이면 마지막 판만 성적으로 센다
    if r12:
        z = pd.DataFrame([{"round": "R12", "forecast_id": r["forecast_id"], "series": r["series"], "target": r["target_name"], "model": m, "issued": r["issued_at"], "observed_d": pd.Timestamp(r["observed_at"]), "issued_d": pd.Timestamp(r["issued_at"][:10]), "start_d": pd.Timestamp(r["target_start"]), "end_d": pd.Timestamp(r["target_end"]), "predicted": v, "current": r["current_price"]} for r in r12 if r["kind"] == "price" for m, v in r["prices"].items()])
        d = pd.concat([d, z], ignore_index=True)
    d = d.dropna(subset=["start_d", "end_d"])
    bad = d.issued_d > d.end_d
    d = d[~bad]
    span = d.target.isin(["a7", "a30", "avg7", "avg30"]) | d.target.str.match(r"m\d|next_month|\d{4}-\d{2}")
    d.loc[d.target.isin(["avg7", "avg30"]), "start_d"] = d.observed_d + pd.Timedelta(days=1)
    d["actual"] = [value(T[k], a if s else b, b) for k, a, b, s in zip(d.series, d.start_d, d.end_d, span)]
    done = d[d.actual.notna()].copy()
    done["state"] = np.where(done.end_d + pd.Timedelta(days=WAIT) <= t, "공식", "잠정")
    done["ape"] = np.abs(done.predicted / done.actual - 1) * 100
    done["now_ape"] = np.abs(pd.to_numeric(done.current, errors="coerce") / done.actual - 1) * 100
    done.to_csv(OUT / "live12_scored.csv", index=False)
    rows = [{"score_id": f"{r.round}|{r.forecast_id}|{r.model}|{r.state}", "round": r.round, "forecast_id": r.forecast_id, "model": r.model, "series": r.series, "target": r.target, "state": r.state, "predicted": float(r.predicted), "actual": round(float(r.actual), 2), "ape": round(float(r.ape), 4), "scored_on": today} for r in done.itertuples()]
    had = {(r["round"], r["forecast_id"], r["model"], r["state"]) for r in read(LIVE / "scores.jsonl")}      # 옛 번호에는 날짜가 들어 있어 내용으로 겹침을 본다
    n = append(LIVE / "scores.jsonl", [r for r in rows if (r["round"], r["forecast_id"], r["model"], r["state"]) not in had], "score_id")
    print("채점 줄", len(done), "새로", n, "/ 목표 날짜 종류", done.end_d.nunique(), "/ 발행일", sorted(done.issued_d.dt.date.astype(str).unique()))
    print(done.groupby(["state", "round", "target"]).agg(n=("ape", "size"), ape=("ape", "mean"), now=("now_ape", "mean")).round(2).to_string())
    w = d[d.actual.isna()].drop_duplicates(["round", "forecast_id"]).assign(when=lambda x: (x.end_d + pd.Timedelta(days=WAIT)))
    w.groupby(["round", "target"]).agg(n=("forecast_id", "size"), first=("when", "min")).reset_index().to_csv(OUT / "live12_waiting.csv", index=False)
    print("기다리는 예측", len(w), "가장 이른 공식 채점일", w.when.min().date() if len(w) else "-")


def verify() -> None:
    for n, k in (("forecasts.jsonl", "forecast_id"), ("scores.jsonl", "score_id")):
        R = read(LIVE / n)
        check(R)
        assert len({r[k] for r in R}) == len(R), "번호가 겹칩니다"
        if n == "forecasts.jsonl":
            assert all(r["target_end"] > r["observed_at"] for r in R), "이미 지난 목표가 있습니다"
            assert all(r["issued_at"][:10] >= r["observed_at"] for r in R)
            assert all(r["target_end"] >= r["issued_at"][:10] for r in R), "발행할 때 이미 끝난 목표가 있습니다"
        print(n, len(R), "줄, 해시 사슬과 번호 이상 없음")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("audit", "record", "score", "verify"))
    ap.add_argument("--issued", default=None)
    ap.add_argument("--today", default=None)
    a = ap.parse_args()
    {"audit": audit, "verify": verify, "record": lambda: record(a.issued or pd.Timestamp.now(tz="Asia/Seoul").isoformat(timespec="seconds")), "score": lambda: score(a.today or str(pd.Timestamp.now(tz="Asia/Seoul").date()))}[a.cmd]()
