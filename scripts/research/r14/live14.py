"""14차 실전 예측 기록. 앞 회차 원장은 읽기만 하고, 14차 원장(r14/live/forecasts.jsonl)에 덧붙인다.

    python live14.py record --issued 2026-12-31T10:00:00+09:00
    python live14.py verify

적는 것: 다음 달 평균(여섯 품목 최종값 + 63개 가격의 해외 경험 모델), 2~12달 뒤 평균과 80% 범위, 7·14·30·60·90일 안의 새 급등·급락 사건 확률.
줄마다 발행 시각, 마지막 관측일, 그 자료가 공개된 때, 모델 버전(코드와 설정의 해시), 자료 해시, 목표 기간, 가격 정의, 모델별 값, 근거, 빠진 전문가, 확률·범위를 적고 해시 사슬로 잇는다.
정답과 채점은 따로 적는다(scores14.jsonl, 채점기는 13차 live13.py의 규칙). 이 파일은 정답 칸을 비워 두고 고치지 않는다.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from common14 import HERE, KO, OUT, SIX, W, month_of
from live12 import append, check, read
from transfer14 import FZ, GROUP

LED = OUT / "live/forecasts.jsonl"
CODE = ("common14.py", "global14.py", "table14.py", "transfer14.py", "long14.py", "risk14.py", "prob14.py", "final14.py", "live14.py", "frozen14.json")
REP = {"apple_rep": "apple", "pear_rep": "pear"}
BASIS = {"live": "축산물품질평가원 도매시장 경락가 kg당 평균(한우 거세, 돼지 탕박)", "else": "aT 5개 도시 중도매인 판매가격 산술 평균 kg당, 그달의 조사 품종"}
D = pd.Timedelta(days=1)
sha = lambda b: hashlib.sha256(b).hexdigest()


def past_like(item: str, x: pd.DataFrame, k: int = 3) -> list[dict]:
    """근거: 지금과 숫자로 가장 닮은 과거 자리(국내외)와 그 뒤 한 달의 움직임."""
    r = x[x["_kr"] & (x["item"] == item) & (x.t == x["_t0"])]
    if r.empty:
        return []
    c = ["n1", "n2", "n3", "n4", "n5", "n6"]
    a = x[(x.grp == r.grp.iloc[0]) & x.y1.notna() & (x.t < r.t.iloc[0] - 8)]
    d = np.sqrt(((a[c].to_numpy() - r[c].to_numpy()) ** 2).sum(1))
    a = a.assign(d=d, yr=a.t // 48).sort_values("d").drop_duplicates(["country", "item", "yr"])
    return [{"나라": z.country, "품목": z.item, "때": str(month_of([z.t])[0]), "뒤 한 달(%)": round(float(np.expm1(z.y1)) * 100, 1)} for z in a.head(k).itertuples()]


def main(issued: str) -> None:
    ver = sha(b"".join((HERE / f).read_bytes() for f in CODE))[:12]
    dv = sha((OUT / "table14.parquet").read_bytes())[:12]
    pick, led = json.load(open(FZ))["final"], []
    for f in (Path(os.environ.get("FARMPRICE_R12_LEDGER", W / "r12/live/forecasts.jsonl")), Path(os.environ.get("FARMPRICE_R13_LEDGER", W / "r13/live/forecasts.jsonl"))):
        led.append([r for r in read(f) if r.get("kind") == "price" and r["target_name"] == "m1"])
    s = pd.read_parquet(W / "r13/series13.parquet")
    s["key"] = s.key.astype(str)
    last = s.sort_values("date").groupby("key").agg(date=("date", "last"), x=("x", "last"))
    f = pd.read_parquet(OUT / "table14.parquet", columns=["country", "item", "t", "p", "c1", "c4", "c12", "c48", "norm", "volr", "vol", "y1"])
    f["grp"], f["_kr"] = np.where(f.country == "KR", f["item"].map(GROUP), f["item"]), f.country == "KR"
    v = f.vol.clip(0.005, 0.5)
    for i, c in enumerate(("c1", "c4", "c12", "c48", "norm"), 1):
        f[f"n{i}"] = (f[c] / v / {1: 1, 2: 2, 3: 3.5, 4: 6, 5: 5}[i]).clip(-4, 4).fillna(0)
    f["n6"] = f.volr.fillna(0)
    T = pd.read_parquet(OUT / "tr_1.parquet")
    T = T[T.goal == T.goal.max()]
    t0 = int(T.t.iloc[0])
    f["_t0"] = t0
    prob = pd.read_parquet(OUT / "prob14.parquet")
    q0 = prob[(prob.target == "NM") & prob.actual.notna()]
    out = []
    head = {"research_round": "R14", "issued_at": issued, "model_version": ver, "data_version": dv, "answer": None, "answer_history": []}
    goal = str(T.goal.iloc[0])
    st, en = pd.Period(goal, "M").start_time, pd.Period(goal, "M").end_time.normalize()
    seen_until = "2026-12-22"
    for r in T.itertuples():
        k = r.item
        if k in ("apple", "pear"):
            continue
        name = REP.get(k, k)
        P = r._asdict()
        tr = float(np.exp(T.loc[r.Index, "P|tree|전이 셋"]))
        px = {"해외 경험(전이 셋)": round(tr, 1), "한국만": round(float(np.exp(T.loc[r.Index, "P|tree|한국만 셋"])), 1), "해외만": round(float(np.exp(T.loc[r.Index, "P|tree|해외만"])), 1), "지금 가격": round(float(np.exp(P["now"])), 1)}
        row = {**head, "kind": "price", "series": name, "name": KO.get(name, name), "target_name": "m1", "target_start": str(st.date()), "target_end": str(en.date()), "observed_at": seen_until, "data_published_at": "2026-12-23T09:00:00+09:00", "future_status": "순수 미래" if issued[:10] < str(st.date()) else "일부 관측", "scoreable_from": str((en + 4 * D).date()), "unit": "원/kg", "basis": BASIS["live" if name in ("beef", "pork") else "else"], "current_price": px["지금 가격"]}
        final, missing = "해외 경험(전이 셋)", None
        if name in SIX:
            way = pick[f"NM|{name}"]
            a = [x for x in led[0] if x["series"] == name and x["target_start"] == row["target_start"]]
            b = [x for x in led[1] if x["series"] == name and x["target_start"] == row["target_start"]]
            if a:
                px["12차"] = a[-1]["prices"]["r12"]
                row["observed_at"] = a[-1]["observed_at"]
                row["data_published_at"] = str((pd.Timestamp(a[-1]["observed_at"]) + D).date()) + "T09:00:00+09:00"
            if b:
                px["13차"], missing = b[-1]["prices"]["r13"], b[-1]["coverage"]
            final = way if way in px else "12차" if "12차" in px else final
            z = q0[q0["item"] == name].sort_values("date").iloc[-1]                  # 마지막으로 맞춘 범위의 폭을 옮겨 씀
            c = np.log(px[final])
            row["interval"] = {f"{a_:.0%}": [round(float(np.exp(c + z[f"q{(1 - a_) / 2:g}"] - z.r14)), 1), round(float(np.exp(c + z[f"q{1 - (1 - a_) / 2:g}"] - z.r14)), 1)] for a_ in (0.5, 0.8, 0.9, 0.95)}
        row |= {"prices": px, "final": final, "coverage": missing, "evidence": past_like(k, f)}
        row["forecast_id"] = f"r14:{row['observed_at']}:{name}:m1:{ver}"
        out.append(row)
    import long14 as L
    for h in range(2, 13):
        d = pd.read_parquet(OUT / f"long_{h}.parquet")
        d = L.quant(d, "tree|함께")
        d = d[d.t == t0]
        g = month_of([t0])[0] + h
        for r in d.itertuples():
            if r.item in ("apple", "pear"):
                continue
            name = REP.get(r.item, r.item)
            e = lambda x: round(float(np.exp(r.p + x)), 1) if np.isfinite(x) else None
            out.append({**head, "kind": "price", "series": name, "name": KO.get(name, name), "target_name": f"m{h}", "target_start": str(g.start_time.date()), "target_end": str(g.end_time.date()), "observed_at": seen_until, "data_published_at": "2026-12-23T09:00:00+09:00", "future_status": "순수 미래", "scoreable_from": str((g.end_time.normalize() + 4 * D).date()), "unit": "원/kg", "basis": BASIS["live" if name in ("beef", "pork") else "else"], "current_price": round(float(np.exp(r.p)), 1), "prices": {"해외 함께": e(d.loc[r.Index, "tree|함께"]), "한국만": e(d.loc[r.Index, "tree|한국만"]), "평년 계절": e(d.loc[r.Index, "계절"])}, "final": "해외 함께", "interval": {"80%": [e(r.lo80), e(r.hi80)], "50%": [e(r.lo50), e(r.hi50)]}, "coverage": None, "forecast_id": f"r14:{seen_until}:{name}:m{h}:{ver}"})
    for h in (7, 14, 30, 60, 90):
        d = pd.read_parquet(OUT / f"risk_{h}.parquet")
        d = d[(d.thr == "품목별") & (d.date >= d.date.max() - 4 * D)].sort_values("date").drop_duplicates("key", keep="last")
        for x in d.itertuples():
            e = x.date + h * D
            p = {"새 급등 확률": None if np.isnan(x.left_up) else round(float(x.p_zz_up), 4), "새 급락 확률": None if np.isnan(x.left_dn) else round(float(x.p_zz_dn), 4)}
            out.append({**head, "kind": "alarm", "series": x.key, "name": KO.get(x.key, x.key), "target_name": f"event{h}", "target_start": str((x.date + D).date()), "target_end": str(e.date()), "observed_at": str(x.date.date()), "data_published_at": str((x.date + D).date()) + "T09:00:00+09:00", "future_status": "일부 관측" if str((x.date + D).date()) <= issued[:10] else "순수 미래", "scoreable_from": str((e + 4 * D).date()), "unit": "확률", "basis": "꼭지와 바닥을 번갈아 찾는 셈법(risk14.zigzag)의 새 사건", "current_price": round(float(np.exp(x.now)), 1), "cut": round(float(x.tdn), 4), "left": {"급등까지": None if np.isnan(x.left_up) else round(float(x.left_up), 4), "급락까지": None if np.isnan(x.left_dn) else round(float(x.left_dn), 4)}, "prices": p, "final": "zz14", "coverage": None, "forecast_id": f"r14:{x.date.date()}:{x.key}:event{h}:{ver}"})
    n = append(LED, out, "forecast_id")
    print("새로 적은 줄", n, "/", len(out), "버전", ver, dv)
    for r in out:
        if r["series"] in SIX and r["target_name"] == "m1":
            print(r["name"], r["current_price"], r["prices"], r["final"], r["coverage"], r["interval"]["80%"], r["evidence"][:2])


def verify() -> None:
    r = read(LED)
    check(r)
    ids = [x["forecast_id"] for x in r]
    print("줄", len(r), "해시 사슬 정상, 겹친 번호", len(ids) - len(set(ids)), pd.Series([x["kind"] + "/" + x["future_status"] for x in r]).value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("record", "verify"))
    ap.add_argument("--issued", default="")
    a = ap.parse_args()
    main(a.issued) if a.cmd == "record" else verify()
