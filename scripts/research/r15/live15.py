"""15차 실전 기록과 자동 채점.

    python live15.py inspect                                   # 14차 원장의 문제 찾기 -> live15_inspect.csv (원장은 읽기만)
    python live15.py record --issued 2026-12-31T14:00:00+09:00  # 15차 원장에 덧붙임(예정된 줄이 하나라도 비면 멈춤)
    python live15.py score --today 2027-02-05 [--series 파일]    # 14·15차 원장 채점 -> scores15.jsonl(덧붙이기만), 표
    python live15.py verify

지키는 것
  1. 원장과 채점은 덧붙이기만 하고 해시 사슬로 잇는다. 앞 줄이 바뀌었으면 아무것도 쓰지 않고 멈춘다.
  2. 기준일은 코드에 적지 않고 자료의 마지막 날에서 읽는다. 한 줄이 재료 여럿을 쓰면 재료마다 기준일을 적고, 줄의 기준일은 가장 늦은 것, oldest_observed_at은 가장 이른 것이다.
  3. 모든 가격 줄에 80% 범위를 적는다. 만들 수 없으면 null과 까닭을 적는다.
  4. 예정된 줄의 목록(EXPECT)과 견주어 빠진 품목을 missing에 적는다. 허락하지 않은 빠짐이면 기록하지 않는다.
  5. 정답은 목표 기간이 끝나고 공개를 기다린 날이 지난 뒤, 자료가 목표 끝날까지 차 있을 때만 붙인다. 아니면 '대기'와 까닭. 정답이 0.05% 넘게 바뀌면 고친 줄을 더한다(옛 줄은 남는다).
  6. 해가 바뀌어도 날짜에서만 계산한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common15 import HERE, KO, OUT, SIX, P, R, W

LIVE = Path(os.environ.get("FARMPRICE_R15_LIVE", OUT / "live"))
R14L = Path(os.environ.get("FARMPRICE_R14_LEDGER", "/mnt/project-files/data/processed/research-r14/live/r14_forecasts.jsonl"))
R12L = Path(os.environ.get("FARMPRICE_R12_LEDGER", "/mnt/project-files/data/processed/live-daily/r12_forecasts.jsonl"))
D = pd.Timedelta(days=1)
TOL = 5e-4
REP = {"apple": "apple_rep", "pear": "pear_rep"}
sha = lambda b: hashlib.sha256(b).hexdigest()


# ───────────────────── 원장 ─────────────────────
def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).open(encoding="utf8") if x.strip()] if Path(p).exists() else []


def digest(row: dict, prev: str) -> str:
    return sha((prev + json.dumps({k: v for k, v in row.items() if k != "row_hash"}, ensure_ascii=False, sort_keys=True)).encode())


def check(rows: list[dict], name="원장") -> None:
    prev = "0" * 64
    for i, r in enumerate(rows, 1):
        if r["prev_hash"] != prev or r["row_hash"] != digest(r, prev):
            raise SystemExit(f"{name} {i}번째 줄이 만든 뒤에 바뀌었습니다. 아무것도 쓰지 않습니다.")
        prev = r["row_hash"]


def append(p: Path, new: list[dict], key: str) -> int:
    old = read(p)
    check(old, p.name)
    tail_check(p, old)
    prev, ids, n = old[-1]["row_hash"] if old else "0" * 64, {r[key] for r in old}, 0
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf8") as f:
        for r in new:
            if r[key] in ids:
                continue
            r = {**r, "prev_hash": prev}
            r["row_hash"] = prev = digest(r, prev)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            ids.add(r[key])
            n += 1
    head(p).write_text(json.dumps({"rows": len(old) + n, "last": prev}), encoding="utf8")
    return n


def head(p: Path) -> Path:
    return p.with_suffix(".head.json")


def tail_check(p: Path, rows: list[dict]) -> None:
    """끝줄이 지워진 것까지 잡는다: 줄 수와 마지막 해시를 따로 적어 둔 것과 견준다."""
    if head(p).exists():
        h = json.loads(head(p).read_text(encoding="utf8"))
        if h["rows"] != len(rows) or (rows and rows[-1]["row_hash"] != h["last"]):
            raise SystemExit(f"{p.name}: 적어 둔 줄 수나 마지막 해시와 다릅니다. 아무것도 쓰지 않습니다.")


# ───────────────────── 정답 ─────────────────────
def load_series(p: Path | None = None) -> dict[str, pd.Series]:
    """일별 로그 가격. 앞 차수의 정답과 같은 줄(사과·배는 그달의 조사 품종)."""
    d = pd.read_parquet(p or W / "r13/series13.parquet", columns=["key", "date", "x"])
    s = {k: g.set_index("date").x.sort_index() for k, g in d.groupby(d.key.astype(str))}
    for a, b in REP.items():
        if b in s:
            s[a] = s[b]
    return s


def last_open(t: pd.Timestamp) -> pd.Timestamp:
    """t까지의 마지막 평일(쉬는 날 뺌)."""
    from common15 import OFF
    while t.weekday() >= 5 or t in OFF:
        t -= D
    return t


def month_truth(s: pd.Series, a: pd.Timestamp, b: pd.Timestamp) -> tuple[float, str]:
    """목표 달의 날별 값의 평균(원). 달 끝까지 자료가 차 있어야 한다. 제철이 아니어서 값이 없는 달은 '값 없음'."""
    if s.index[-1] < last_open(b):
        return np.nan, f"가격 자료가 {s.index[-1].date()}까지만 있음"
    q = np.exp(s[a:b])
    need = sum(last_open(t) == t for t in pd.date_range(a, b))
    return (float(q.mean()), "") if len(q) >= 0.8 * need else (np.nan, f"목표 달의 장날 {need}일 가운데 {len(q)}일만 있음(8할이 차야 채점)")


def event_truth(s: pd.Series, obs: pd.Timestamp, end: pd.Timestamp, cut: float) -> tuple[bool | None, bool | None, str]:
    """기준일 뒤 목표 끝날까지 새 급등·급락이 났나. 14차가 배운 셈법(risk14.zigzag) 그대로."""
    if s.index[-1] < last_open(end):
        return None, None, f"가격 자료가 {s.index[-1].date()}까지만 있음"
    z = zigzag()
    q = s[:end]
    day = q.index.to_numpy().astype("datetime64[D]").astype(int)
    dn, up, _, _ = z(q.to_numpy(), day, float(cut), float(cut))
    lo = int(np.datetime64(obs.date(), "D").astype(int))
    return any(day[i] > lo for i in up), any(day[i] > lo for i in dn), ""


def zigzag():
    sys.path.insert(1, str(R / "r14"))
    from risk14 import zigzag as z
    return z


def supply_truth() -> dict[str, pd.Series]:
    from herd15 import slaughter
    s = slaughter()
    out = {f"{i}_slaughter": s[i].dropna() for i in ("pork", "beef")}
    c = pd.read_parquet(OUT / "crop15_pred.parquet")
    for i, g in c[c.y.notna()].groupby(c["item"].astype(str)):
        q = g.drop_duplicates("g")
        out[f"{i}_inflow"] = pd.Series(q.y.to_numpy(), pd.PeriodIndex(q.g, freq="M")).sort_index()
    return out


# ───────────────────── 14차 원장 살피기 ─────────────────────
def inspect() -> pd.DataFrame:
    r = read(R14L)
    check(r, "14차 원장")
    s, out = load_series(), []
    add = lambda no, what, n, detail, fix: out.append({"번호": no, "문제": what, "해당 줄": n, "내용": detail, "15차에서 한 일": fix})
    pr = [x for x in r if x["kind"] == "price"]
    m1 = [x for x in pr if x["target_name"] == "m1"]
    longs = [x for x in pr if x["target_name"] != "m1"]
    add(1, "자동 채점 누락", len(r), "13차 채점기는 m2~m12와 event7~90이라는 목표 이름을 모르고 14차 원장의 파일 이름도 찾지 않음", "live15.py score가 14차 원장 702줄을 모두 읽어 채점하거나 기다리는 까닭을 적음. 14차 원장은 고치지 않음")
    add(2, "기준일을 코드에 적음", sum(x["observed_at"] == "2026-12-22" for x in r), "live14.py에 '2026-12-22'가 글자로 박혀 있어 다음 달에 돌리면 틀린 기준일이 적힘", "자료의 마지막 날에서 읽음. 시험으로 확인(test_research_r15)")
    mix = [x for x in m1 if x["observed_at"] != "2026-12-22" and x["series"] in SIX]
    add(3, "한 줄 안의 서로 다른 기준일", len(mix), "여섯 품목 다음 달 줄은 12·13차 값(12월 29일까지)과 해외 경험 값(12월 22일까지)을 함께 담고 기준일을 하나만 적음", "재료마다 observed_at을 적고 줄에는 가장 늦은 날과 가장 이른 날을 함께 적음")
    no = [x for x in pr if not x.get("interval")]
    add(4, "신뢰구간 누락", len(no), f"다음 달 줄 {len(m1)}개 가운데 {len(no)}개에 범위가 없음(여섯 품목 밖)", "모든 가격 줄에 지난 60달의 오차로 만든 80% 범위를 적음")
    add(5, "백테스트와 실전의 모델이 다름", len(longs), "3·6개월 백테스트의 최종값은 12·13차 조합인데 실전 줄은 '해외 함께' 모델 값", "15차 원장은 표에 적은 최종 조합이 고른 모델의 값을 적음. 고른 모델의 실전 값이 없어 대신한 줄은 model_id에 그렇게 적고, 범위도 대신한 모델의 오차로 만듦")
    have, full = {x["series"] for x in m1}, set(s) - set(REP.values())
    add(6, "품목 누락", len(full - have), f"63개 가격 가운데 다음 달 줄이 없는 것 {len(full - have)}개: " + ", ".join(sorted(full - have)), "빠진 품목과 까닭을 기록 때 missing에 적고, 예상 밖의 빠짐이면 기록을 멈춤. 위 품목은 기준일에 철이 끝나 최근 값이 없는 품종")
    hard = []
    for f in sorted((R / "r14").glob("*.py")) + sorted((R / "r13").glob("*.py")):
        k = [i for i, x in enumerate(f.read_text(encoding="utf8").splitlines(), 1) if "2027)" in x and "range" in x]
        hard += [f"{f.parent.name}/{f.name}:{i}" for i in k]
    add(7, "연도가 바뀌면 멈춤", len(hard), "마지막 해가 2026으로 박힌 곳: " + ", ".join(hard[:14]) + (" …" if len(hard) > 14 else ""), "15차 코드의 기록·채점은 날짜에서만 계산. 2027·2028년으로 옮긴 자료로 시험. 13·14차 모델 코드는 보존하고 다음 달에 돌릴 때는 끝 해를 바꿔 불러야 함(운영 승인 뒤)")
    d = pd.DataFrame(out)
    d.to_csv(OUT / "live15_inspect.csv", index=False)
    print(d.to_string())
    return d


# ───────────────────── 기록 ─────────────────────
def expect() -> set[str]:
    e = {f"{i}:m{h}" for i in SIX for h in (1, 2, 3, 6, 9, 12)} | {"pork:m6:H4"}
    return e | {f"{i}_slaughter:s{h}" for i in ("pork", "beef") for h in range(13)}


def versions() -> dict:
    code = sha(b"".join(f.read_bytes() for f in sorted(HERE.glob("*.py")) + [HERE / "frozen15.json"]))[:12]
    data = {n: sha((OUT / n).read_bytes())[:12] for n in ("final15_pred.parquet", "herd15_pred.parquet", "crop15_pred.parquet", "price15_pred.parquet", "anchor15_pred.parquet")}
    data |= {n: sha((W / n).read_bytes())[:12] for n in ("r13/series13.parquet", "r14/tr_6.parquet", *(f"r14/long_{h}.parquet" for h in (2, 9, 12)))}
    return {"model_version": code, "data_hashes": data}


def rows_now(issued: str) -> tuple[list[dict], dict]:
    from common15 import origin
    s, ver, out, missing = load_series(), versions(), [], {}
    f = pd.read_parquet(OUT / "final15_pred.parquet")
    o = P(max(pd.read_parquet(OUT / "herd15_pred.parquet").o))                    # 기준 달은 자료에서 읽는다
    cut = origin(o)
    old12 = read(R12L)
    st = lambda g: (g.start_time, g.end_time.normalize())
    seen = {i: s[i][:cut].index[-1] for i in SIX}
    base = {"research_round": "R15", "issued_at": issued, "origin_month": str(o), **ver, "answer": None, "answer_note": "정답은 scores15.jsonl에 따로 적음"}

    def fut(a):
        return "순수 미래" if pd.Timestamp(issued[:10]) <= a else "일부 관측"

    def price(i, h, val, w, comp, mid, tag=""):
        a, b = st(o + h)
        d = [pd.Timestamp(c["observed_at"]) for c in comp]
        k = f"{i}:m{h}{tag}"
        if val is None or not np.isfinite(val):
            missing[k] = "모델 값 없음"
            return
        e = lambda x: round(float(np.exp(x)), 1)
        out.append({**base, "kind": "price", "slot": k, "series": i, "name": KO[i], "target_name": f"m{h}", "target_start": str(a.date()), "target_end": str(b.date()), "observed_at": str(max(d).date()), "oldest_observed_at": str(min(d).date()), "future_status": fut(a), "scoreable_from": str((b + 4 * D).date()), "unit": "원/kg", "basis": "축산물품질평가원 도매시장 경락가 월평균" if i in ("pork", "beef") else "aT 5개 도시 중도매인 판매가격 월평균, 그달의 조사 품종", "current_price": e(s[i][: max(d)].iloc[-1]), "prediction": e(val), "interval80": [e(val - w), e(val + w)] if w == w else None, "interval_note": "" if w == w else "지난 오차가 24달보다 적음", "components": comp, "model_id": mid, "forecast_id": f"r15:{o}:{k}"})

    pk14 = json.loads((R / "r14/frozen14.json").read_text(encoding="utf8"))["final"]
    old14 = [x for x in read(R14L) if x["kind"] == "price" and x["issued_at"][:19] <= issued[:19]]
    pr = pd.read_parquet(OUT / "price15_pred.parquet")
    wk = json.loads((HERE / "frozen15.json").read_text(encoding="utf8"))["price"]["pick"]
    for i in SIX:
        for h in (1, 2, 3, 6, 9, 12):
            g = str(o + h)
            z = f[(f["item"] == i) & (f.h == h)]
            r, pick = z[z.goal == g], z["고른 것"].iloc[0]
            got = lambda L: next((x for x in reversed(L) if x.get("series") == i and x["kind"] == "price" and x["target_name"] == f"m{h}" and x["target_start"] == g + "-01"), None)
            v12, v14 = got([x for x in old12 if x["issued_at"][:19] <= issued[:19]]), got(old14)
            part = lambda n, v, d: {"name": n, "value": round(float(v), 1), "observed_at": str(d)[:10]}
            c12 = part("12차", v12["prices"]["r12"], v12["observed_at"]) if v12 else None
            comp, val, mid, err = [], np.nan, pick, "R15"
            if len(r) and np.isfinite(r.R15.iloc[0]):                                # 백테스트와 같은 코드가 새 기준 달까지 낸 값
                val = float(r.R15.iloc[0])
                comp = [part(pick, np.exp(val), seen[i].date())]
            elif pick.startswith("15차 가격 식"):
                q = pr[(pr["item"] == i) & (pr.h == h) & (pr.goal == g)]
                v = float(q[wk[f"{i}|{h}"].removesuffix("+12차")].iloc[0]) if len(q) else np.nan
                if pick.endswith("+12차") and c12:
                    val, comp = (v + np.log(c12["value"])) / 2, [part("15차 가격 식", np.exp(v), seen[i].date()), c12]
                elif not pick.endswith("+12차"):
                    val, comp = v, [part(pick, np.exp(v), seen[i].date())]
            elif pick.startswith("생산량 닻") and c12:
                import anchor15
                k, w = anchor15.one(o, h), float(pick.split()[-1])
                val, comp = np.log(c12["value"]), [c12]
                if k is not None:
                    val, comp = (1 - w) * val + w * k, [c12, part(f"생산량 닻(무게 {w})", np.exp(k), cut.date())]
            else:                                                                    # 14차 그대로: 14차가 백테스트에서 고른 모델의 실전 값
                n14 = pk14[f"{dict(zip((1, 3, 6), ('NM', 'M3', 'M6')))[h]}|{i}"]
                if n14 == "12차" and c12:
                    comp = [c12]
                elif v14 and v14["prices"].get(n14):
                    comp = [part(f"14차가 고른 {n14}", v14["prices"][n14], v14["observed_at"])]
                elif c12:                                                            # 고른 모델의 실전 값이 어느 원장에도 없음
                    comp, mid, err = [c12], f"12차로 대신함(14차가 고른 {n14}의 실전 값이 없음)", "r12"
                val = np.log(comp[0]["value"]) if comp else np.nan
            q = z[z.y.notna()].sort_values("goal").tail(60)
            e = np.sort((q[err] - q.y).abs().dropna().to_numpy())
            w80 = float(e[min(len(e) - 1, int(np.ceil(0.8 * (len(e) + 1))) - 1)]) if len(e) >= 24 else np.nan
            price(i, h, val, w80, comp or [{"name": "없음", "observed_at": str(cut.date())}], mid)
    # H4: 돼지 6개월 해외 전이 후보(14차에서 고정한 식). 국내 셋과 12차를 나란히 적는다
    t = pd.read_parquet(W / "r14/tr_6.parquet")
    t = t[t["item"].astype(str) == "pork"]
    r = t[t.goal == str(o + 6)]
    if len(r):
        a = t[t.actual.notna()].tail(60)
        e = np.sort((a["P|tree|전이 셋"] - a.actual).abs().to_numpy())
        d6 = str(seen["pork"].date())
        c12 = next(c for x in out if x["slot"] == "pork:m6" for c in x["components"] if c["name"] == "12차")
        price("pork", 6, float(r["P|tree|전이 셋"].iloc[0]), float(e[int(np.ceil(0.8 * (len(e) + 1))) - 1]), [{"name": "해외 전이 셋", "value": round(float(np.exp(r["P|tree|전이 셋"].iloc[0])), 1), "observed_at": d6}], "H4 해외 전이 셋(14차 frozen14)", ":H4")
        out[-1]["compare"] = {"국내 셋": round(float(np.exp(r["P|tree|한국만 셋"].iloc[0])), 1), "12차": c12["value"]}
        out[-1]["trial"] = {"rule": "2027년 1월 발행부터 12건: 12차보다 평균 오차 5% 넘게 작고 7건 이상 이기면 통과. 6건 시점에 10% 넘게 나쁘면 중단", "counts": str(o) >= "2027-01"}
    else:
        missing["pork:m6:H4"] = "해외 전이 모델의 새 기준 달 값이 없음"
    # 공급 예측
    h5 = pd.read_parquet(OUT / "herd15_pred.parquet")
    c5 = pd.read_parquet(OUT / "crop15_pred.parquet")
    for d, tail, unit, wait in ((h5, "slaughter", "마리", 24), (c5, "inflow", "kg", 7)):
        d = d.assign(item=d["item"].astype(str))
        for x in d[(d.o == str(o))].itertuples():
            a, b = st(P(x.g))
            if not np.isfinite(x.m):
                missing[f"{x.item}_{tail}:s{x.h}"] = "바탕이 되는 작년 값이 없음"
                continue
            q = d[(d["item"] == x.item) & (d.h == x.h) & d.y.notna() & d.m.notna()].tail(60)
            e = np.sort((q.m - q.y).abs().to_numpy())
            w = float(e[min(len(e) - 1, int(np.ceil(0.8 * (len(e) + 1))) - 1)]) if len(e) >= 24 else np.nan
            v = lambda z: float(np.round(np.exp(z)))
            out.append({**base, "kind": "supply", "slot": f"{x.item}_{tail}:s{x.h}", "series": f"{x.item}_{tail}", "name": KO.get(x.item, x.item) + {"slaughter": " 도축", "inflow": " 가락 반입"}[tail], "target_name": f"s{x.h}", "target_start": str(a.date()), "target_end": str(b.date()), "observed_at": str(cut.date()), "oldest_observed_at": str((o - 1).end_time.date()), "future_status": fut(a), "scoreable_from": str((b + wait * D).date()), "unit": unit, "basis": "도축 마릿수(전국)" if tail == "slaughter" else "가락시장 월 반입량", "prediction": v(x.m), "interval80": [v(x.m - w), v(x.m + w)] if w == w else None, "interval_note": "" if w == w else "지난 오차가 24달보다 적음", "compare": {"작년 같은 달×영업일": v(x.naive_cal)}, "components": [{"name": "15차 공급 식", "observed_at": str((o - 1).end_time.date())}], "model_id": "herd15" if tail == "slaughter" else "crop15", "forecast_id": f"r15:{o}:{x.item}_{tail}:s{x.h}"})
    return out, missing


CORR = "정정1"


def correct(issued: str, slots: list[str], why: str) -> None:
    """이미 적은 줄의 값이 틀렸을 때, 옛 줄은 그대로 두고 고친 줄을 덧붙인다. 목표 기간이 시작된 줄은 고칠 수 없다. 채점은 둘 다 하고 요약에서는 고친 줄만 센다."""
    if abs((pd.Timestamp(issued) - pd.Timestamp.now(tz="Asia/Seoul")).total_seconds()) > 3600 and not os.environ.get("FARMPRICE_R15_TEST"):
        raise SystemExit("발행 시각이 지금 시각과 한 시간 넘게 다릅니다.")
    old = {r["slot"]: r for r in read(LIVE / "forecasts.jsonl")}
    new = {r["slot"]: r for r in rows_now(issued)[0]}
    out = []
    for k in slots:
        a, b = old[k], new[k]
        if issued[:10] >= a["target_start"] or b["forecast_id"] != a["forecast_id"]:
            raise SystemExit(f"{k}: 목표 기간이 시작됐거나 기준 달이 달라 고칠 수 없습니다.")
        out.append({**b, "slot": f"{k}:{CORR}", "forecast_id": f"{a['forecast_id']}:{CORR}", "corrects": a["forecast_id"], "corrects_hash": a["row_hash"], "correction_reason": why, "missing": []})
    print("덧붙인 줄", append(LIVE / "forecasts.jsonl", out, "forecast_id"))
    for r in out:
        print(r["slot"], old[r["corrects"].split(":", 2)[2]]["prediction"], "->", r["prediction"], r["interval80"])


def record(issued: str, allow: bool = False) -> None:
    out, missing = rows_now(issued)
    lack = sorted(expect() - {r["slot"] for r in out})
    if lack and not allow:
        raise SystemExit(f"예정된 줄 {len(lack)}개가 비어 기록하지 않습니다: {lack[:10]} 까닭 {dict(list(missing.items())[:5])}")
    for r in out:
        r["missing"] = lack
    if abs((pd.Timestamp(issued) - pd.Timestamp.now(tz="Asia/Seoul")).total_seconds()) > 3600 and not os.environ.get("FARMPRICE_R15_TEST"):
        raise SystemExit("발행 시각이 지금 시각과 한 시간 넘게 다릅니다. 거슬러 적거나 앞당겨 적을 수 없습니다.")
    n = append(LIVE / "forecasts.jsonl", out, "forecast_id")
    print("새로 적은 줄", n, "/", len(out), "| 빠진 예정 줄", lack, "| 값을 못 만든 것", len(missing))
    for r in out:
        if r["kind"] == "price":
            print(r["slot"], r["prediction"], r["interval80"], r["observed_at"], r["oldest_observed_at"], [c["name"] for c in r["components"]])


# ───────────────────── 채점 ─────────────────────
def judge_row(r: dict, s: dict, sup: dict, today: pd.Timestamp) -> list[dict]:
    """한 줄의 결과. 채점하지 못하면 state='대기'와 까닭."""
    a, b = pd.Timestamp(r["target_start"]), pd.Timestamp(r["target_end"])
    if today < pd.Timestamp(r["scoreable_from"]):
        return [{"state": "대기", "why": f"{r['scoreable_from']}부터 채점"}]
    if r["kind"] == "supply":
        x = sup.get(r["series"], pd.Series(dtype=float)).get(a.to_period("M"), np.nan)
        if not np.isfinite(x):
            return [{"state": "대기", "why": "물량 통계가 아직 안 들어옴"}]
        act = float(np.exp(x))
        z = [{"state": "공식", "measure": "물량", "model": "최종", "predicted": r["prediction"], "actual": act}]
        z += [{"state": "공식", "measure": "물량", "model": k, "predicted": v, "actual": act} for k, v in r.get("compare", {}).items()]
    elif r["kind"] == "price":
        q = s.get(r["series"])
        if q is None:
            return [{"state": "대기", "why": "가격 줄 없음"}]
        act, why = month_truth(q, a, b)
        if why:
            return [{"state": "대기", "why": why}]
        ps = {**({"최종": r["prediction"]} if "prediction" in r else {"최종": r["prices"][r["final"]]}), **{k: v for k, v in {**r.get("prices", {}), **r.get("compare", {})}.items() if v is not None}}
        z = [{"state": "공식", "measure": "가격", "model": k, "predicted": v, "actual": act} for k, v in ps.items()]
    else:
        up, dn, why = event_truth(s[r["series"]], pd.Timestamp(r["observed_at"]), b, r["cut"])
        if why:
            return [{"state": "대기", "why": why}]
        z = [{"state": "공식", "measure": k, "model": r["final"], "predicted": v, "actual": float(e)} for k, v, e in (("새 급등 확률", r["prices"]["새 급등 확률"], up), ("새 급락 확률", r["prices"]["새 급락 확률"], dn)) if v is not None]
    iv = r.get("interval80") or (r.get("interval") or {}).get("80%")
    for x in z:
        x["error"] = (x["predicted"] - x["actual"]) ** 2 if r["kind"] == "alarm" else abs(x["predicted"] / x["actual"] - 1) * 100
        if x["model"] == "최종" and iv and iv[0] is not None:
            x["in80"] = bool(iv[0] <= x["actual"] <= iv[1])
    return z


def score(today: str, series: Path | None = None, ledgers: dict | None = None) -> pd.DataFrame:
    t, s, sup = pd.Timestamp(today), load_series(series), supply_truth()
    had = {}
    for r in read(LIVE / "scores15.jsonl"):
        had[r["key"]] = r
    new, state = [], []
    for rnd, p in (ledgers or {"R14": R14L, "R15": LIVE / "forecasts.jsonl"}).items():
        L = read(p)
        check(L, f"{rnd} 원장")
        tail_check(Path(p), L)
        fixed = {r["corrects"] for r in L if r.get("corrects")}
        for r in L:
            for z in judge_row(r, s, sup, t):
                state.append({"round": rnd, "kind": r["kind"], "series": r["series"], "target": r["target_name"], "slot": r.get("slot", ""), "scoreable_from": r["scoreable_from"], "status": "정정됨" if r["forecast_id"] in fixed else r["future_status"], **z})
                if z["state"] == "대기":
                    continue
                key = f"{rnd}|{r['forecast_id']}|{z['model']}|{z['measure']}"
                old = had.get(key)
                if old and abs(z["actual"] - old["actual"]) <= TOL * max(abs(old["actual"]), 1e-9):
                    continue
                rev = old["revision"] + 1 if old else 0
                new.append({"score_id": f"{key}#{rev}", "key": key, "revision": rev, "round": rnd, "forecast_id": r["forecast_id"], "forecast_hash": r["row_hash"], "series": r["series"], "target": r["target_name"], "status": r["future_status"], "scored_on": today, "data_until": str(s[r["series"]].index[-1].date()) if r["series"] in s else None, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in z.items()}})
    n = append(LIVE / "scores15.jsonl", new, "score_id") if new else 0
    d = pd.DataFrame(state)
    LIVE.mkdir(parents=True, exist_ok=True)
    d.to_csv(LIVE / "live15_state.csv", index=False)
    done = d[d.state != "대기"]
    print(f"{today}: 줄 {len(d)}, 채점 {len(done)}, 대기 {(d.state == '대기').sum()}, 새로 적음 {n}")
    if len(done):
        g = done[done.status == "순수 미래"].groupby(["round", "kind", "target", "measure", "model"]).agg(n=("error", "size"), error=("error", "mean"), in80=("in80", lambda x: pd.to_numeric(x, errors="coerce").mean()) if "in80" in done else ("error", "size")).reset_index()
        g.to_csv(LIVE / "live15_summary.csv", index=False)
    return d


def fresh(today: str, series: Path | None = None) -> list[str]:
    """누락 감지: 자료가 며칠째 안 들어왔는지, 이번 달 기록이 없는지, 때가 지났는데 채점되지 않은 줄이 있는지."""
    t, s, bad = pd.Timestamp(today), load_series(series), []
    for i in SIX:
        if (t - s[i].index[-1]).days > 7:
            bad.append(f"{KO[i]} 가격이 {s[i].index[-1].date()} 뒤로 안 들어옴")
    L = read(LIVE / "forecasts.jsonl")
    m = str(t.to_period("M")) if t.day >= 26 else str(t.to_period("M") - 1)
    if not any(r["origin_month"] == m for r in L):
        bad.append(f"{m} 기준 기록이 없음")
    f = LIVE / "live15_state.csv"
    if f.exists():
        d = pd.read_csv(f)
        k = d[(d.state == "대기") & (pd.to_datetime(d.scoreable_from) + 14 * D < t)]
        if len(k):
            bad.append(f"채점 날에서 두 주가 지났는데 기다리는 줄 {len(k)}개: {k.why.iloc[0]}")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("inspect", "record", "correct", "score", "verify", "fresh"))
    ap.add_argument("--issued", default=str(pd.Timestamp.now(tz="Asia/Seoul").floor("s").isoformat()))
    ap.add_argument("--today", default="")
    ap.add_argument("--slots", nargs="*", default=[])
    ap.add_argument("--why", default="")
    ap.add_argument("--series", type=Path)
    a = ap.parse_args()
    if a.cmd == "inspect":
        inspect()
    elif a.cmd == "record":
        record(a.issued)
    elif a.cmd == "correct":
        correct(a.issued, a.slots, a.why)
    elif a.cmd == "score":
        score(a.today, a.series)
    elif a.cmd == "fresh":
        print(fresh(a.today, a.series) or "이상 없음")
    else:
        for n in ("forecasts.jsonl", "scores15.jsonl"):
            r = read(LIVE / n)
            check(r, n)
            tail_check(LIVE / n, r)
            print(n, len(r), "줄, 해시 사슬 정상")
