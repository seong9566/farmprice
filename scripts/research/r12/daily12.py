"""하루 한 번: 받은 새 가격(collect12의 live_input)을 넣고 10차 엔진 → 12차 재료 → 12차 기록 → 1~12차 채점 → 검사 → 보고 요약까지 돈다.

    python scripts/research/r12/daily12.py setup                          # 처음 한 번: 연구 폴더(W)를 건드리지 않는 실전 전용 폴더를 만든다
    python scripts/research/r12/daily12.py run --input live_input_YYYYMMDD.json   # 하루 전체
    python scripts/research/r12/daily12.py report                          # 오늘 새로 적은 예측·채점 요약(report_<날>.json)
    python scripts/research/r12/daily12.py month [--stale]                 # 매월 23일: 그날의 run이 끝난 뒤 13차 재료를 새로 만들고 13차 예측을 적는다
    python scripts/research/r12/daily12.py save [--base]                   # 원장과 상태를 프로젝트 파일에 보관(--base는 처음 한 번)
    python scripts/research/r12/daily12.py restore                         # 컴퓨터가 새로 만들어졌을 때 보관본으로 되살림

실전 폴더(FARMPRICE_LIVE, 기본 /home/user/live)
  w/    1~12차 중간 결과로 가는 연결과, 날마다 바뀌는 것(r10x/home, r10/pred10, r10start의 series8, r12)
  raw/  원자료로 가는 연결과, 새 줄이 더해지는 축평원 경락가
  log/  날마다의 단계 결과
예측 모델과 채점 코드는 고치지 않고 부르기만 한다. 새 자료가 없는 날에는 예측 번호가 같아 새 줄이 생기지 않는다.
한 단계가 실패해도 할 수 있는 뒤 단계는 계속하고, 실패한 단계 이름을 결과에 남긴다. 12차 재료가 하나라도 실패하면 12차 기록은 하지 않는다(재료가 빠진 결합을 정상 예측으로 적지 않으려고).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = Path(os.environ.get("FARMPRICE_LIVE", "/home/user/live"))
SRC_W, SRC_D = Path(os.environ.get("FARMPRICE_SRC_W", "/home/user/w")), Path(os.environ.get("FARMPRICE_SRC_D", "/home/user/d"))
W, RAW = LIVE / "w", LIVE / "raw"
PFN = os.environ.get("FARMPRICE_PFN", "/home/user/pfn/bin/python")
SCORER = Path(os.environ.get("FARMPRICE_SCORER", "/home/user/r13wt/scripts/research/r13/live13.py"))   # 13차 통합 채점기
STORE = Path(os.environ.get("FARMPRICE_LIVE_STORE", "/mnt/project-files/data/processed/live-daily"))
KST = timezone(timedelta(hours=9))
KEEP12 = ("behav_*.parquet", "risk_*_*.parquet", "tab_*_*.parquet", "tablive_*.parquet", "tab_rows.parquet", "path12.parquet", "liv_beef.parquet", "liv_pork.parquet", "frame10.parquet")


def link(a: Path, b: Path) -> None:
    if not b.exists() and not b.is_symlink():
        b.symlink_to(a)


def setup() -> None:
    if (W / "r12").exists():
        raise SystemExit("이미 만든 폴더다")
    for d in (W / "r12", W / "r10", W / "r10x", W / "r10start/baseline", RAW, LIVE / "log"):
        d.mkdir(parents=True)
    for p in SRC_W.iterdir():
        if p.name not in ("r12", "r10", "r10x", "r10start"):
            link(p, W / p.name)
    for a, b, own in ((SRC_W / "r10x", W / "r10x", {"home"}), (SRC_W / "r10x/results", W / "r10", {"pred10.parquet"}), (SRC_W / "r10start", W / "r10start", {"baseline"}), (SRC_W / "r10start/baseline", W / "r10start/baseline", {"series8.parquet"}), (SRC_D / "raw", RAW, {"ekape_auction_recent"})):
        for p in a.iterdir():
            if p.name not in own:
                link(p, b / p.name)
    for n in ("derived", "events", "factors"):
        link(SRC_D / n, LIVE / n)
    shutil.copytree(SRC_W / "r10x/home", W / "r10x/home")
    for n in ("pred10.parquet", "pred10_base.parquet"):
        shutil.copy(SRC_W / "r10x/results/pred10.parquet", W / "r10" / n)
    shutil.copy(SRC_W / "r10start/baseline/series8.parquet", W / "r10start/baseline/series8.parquet")
    shutil.copytree(SRC_D / "raw/ekape_auction_recent", RAW / "ekape_auction_recent")
    for g in KEEP12:
        for p in (SRC_W / "r12").glob(g):
            shutil.copy(p, W / "r12" / p.name)
    for n in ("r2new", "live"):
        shutil.copytree(SRC_W / "r12" / n, W / "r12" / n)
    print("만듦", LIVE)


# ---------------------------------------------------------------- 보관(컴퓨터가 새로 만들어져도 이어서 돌 수 있게)
SKIP = ("w/raw", "w/r4", "w/r5", "w/r6", "w/r7", "w/r8", "w/r9/before_audit", "w/r9/pred9*", "w/r9/experts9*", "w/r9/frame9*", "w/r11/parity*", "w/r11/pre_audit", "w/r11/audit", "w/r11/newdata", "w/r12/before_fix", "w/r10x/results", "raw/mafra_settlement", "raw/seoul_auction", "raw/at_auction", "raw/kamis_wholesale_all", "raw/isd", "raw/gsod", "raw/agri_weather*", "raw/r1*_newdata", "raw/krei_*", "raw/intl6", "raw/ekape_parts", "raw/livestock_farms", "raw/garak_volume", "raw/market_volume")
DAILY = ("w/r10x/home/ledger", "w/r10x/home/store.sqlite", "w/r10x/home/history", "w/r10x/home/reports", "w/r10x/home/service", "w/r10x/home/models", "w/r12/live", "w/r13/live", "w/r13/mon7_live.parquet", "w/r7/mon7_pred.parquet", "w/r7/day7_pred.parquet", "w/r12/main12_final.parquet", "scores13", "log", "raw/ekape_auction_recent")


def save(base: bool) -> None:
    """원장은 그대로, 나머지 상태는 묶어서 프로젝트 파일에 둔다. --base는 처음 한 번(바뀌지 않는 재료까지 모두)."""
    STORE.mkdir(parents=True, exist_ok=True)
    tmp = LIVE.parent / "live_save.tar.gz"
    cmd = ["tar", "-czhf", str(tmp), "-C", str(LIVE)] + ([f"--exclude=./{x}" for x in SKIP] + ["."] if base else [x for x in DAILY if (LIVE / x).exists()])
    subprocess.run(cmd, check=True)
    name = "base" if base else "state"
    with tmp.open("rb") as h:                                                    # 프로젝트 파일은 큰 파일 하나를 받지 않아 50MB로 나눈다
        n = 0
        while b := h.read(50_000_000):
            (STORE / f"{name}.tar.gz.{n:02d}").write_bytes(b)
            n += 1
    for old in STORE.glob(f"{name}.tar.gz.*"):
        if int(old.suffix[1:]) >= n:
            old.unlink()
    for a, n in ((W / "r10x/home/ledger/forecasts.jsonl", "r10_forecasts.jsonl"), (W / "r12/live/forecasts.jsonl", "r12_forecasts.jsonl"), (LIVE / "scores13/scores13.jsonl", "scores13.jsonl"), (W / "r13/live/forecasts.jsonl", "r13_forecasts.jsonl"), (W / "r13/live/experts.jsonl", "r13_experts.jsonl")):
        if not a.exists():
            continue
        b = STORE / n
        if b.exists() and not a.read_bytes().startswith(b.read_bytes()):
            raise SystemExit(f"{n}: 보관한 원장이 지금 원장의 앞부분이 아니다. 덮어쓰지 않고 멈춘다")
        shutil.copy(a, b)
    for p in (LIVE / "log").glob("*.json"):
        shutil.copy(p, STORE / p.name)
    print("보관", STORE, round(tmp.stat().st_size / 1e6), "MB")


def restore() -> None:
    if LIVE.exists():
        raise SystemExit("이미 폴더가 있다")
    LIVE.mkdir(parents=True)
    for n in ("base", "state"):
        tmp = LIVE.parent / f"live_{n}.tar.gz"
        with tmp.open("wb") as h:
            for p in sorted(STORE.glob(f"{n}.tar.gz.*")):
                h.write(p.read_bytes())
        subprocess.run(["tar", "-xzf", str(tmp), "-C", str(LIVE)], check=True)
    link(RAW, W / "raw")                                                         # 11차 코드는 원자료를 W/raw에서 읽는다
    print("되살림", LIVE)


# ---------------------------------------------------------------- 단계

def traded(rows: list[dict]) -> list[dict]:
    """경매가 없던 날은 가격 칸이 빠진 줄만 온다. 그런 날은 통째로 뺀다."""
    amt = {"beef": "CTotAmt", "pork": "c_1101eTotAmt"}
    ok = {(r["_item"], r["auctYmd"]) for r in rows if r["gradeNm"] == "등외제외" and r.get(amt[r["_item"]])}
    return [r for r in rows if (r["_item"], r["auctYmd"]) in ok]


def ingest(d: dict) -> dict:
    """축평원 원자료 줄을 날짜·등급마다 처음 본 값으로 더한다. 받은 날 당일의 줄은 아직 다 차지 않았을 수 있어 뺀다."""
    out, day = {}, d["to"].replace("-", "")
    for i in ("beef", "pork"):
        folder = RAW / "ekape_auction_recent" / i
        have = {(r["auctYmd"], r["gradeNm"]) for f in folder.glob("*.jsonl") for r in map(json.loads, f.open(encoding="utf8"))}
        new = [r for r in traded(d["auction"]) if r["_item"] == i and r["auctYmd"] < day and (r["auctYmd"], r["gradeNm"]) not in have]
        if new:
            with (folder / "live.jsonl").open("a", encoding="utf8") as h:
                h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
        out[i] = {"new_rows": len(new), "days": sorted({r["auctYmd"] for r in new})}
    return out


def engine(d: dict) -> dict:
    """10차 엔진을 그대로 돌린다. 인터넷 수집 함수만 받은 파일을 읽는 것으로 바꾼다(이상값·끊긴 품목 검사는 엔진이 한다)."""
    sys.path[:0] = [str(HERE.parent / "r10"), str(HERE.parents[2] / "src")]
    import engine10 as E
    import pandas as pd

    def need(name, make):
        if not d["status"][name]["ok"]:
            raise ConnectionError(f"수집 실패: {d['status'][name].get('error')}")
        return make()

    E.X.kamis = lambda *a, **k: need("kamis", lambda: pd.DataFrame(d["kamis"], columns=["series", "day", "value"]).assign(extra=float("nan")))
    E.X.auction = lambda *a, **k: need("auction", lambda: E.X.auction_rows(traded(d["auction"])))
    os.environ.setdefault("DATA_GO_KR_SERVICE_KEY", "받은 파일을 씀")
    e = E.Engine(W / "r10x/home")
    code = e.run(session=object(), docs=HERE.parents[2] / "docs/research")
    st = json.loads((W / "r10x/home/service/status.json").read_text())
    if code == 1:
        raise RuntimeError(f"10차 엔진이 예측을 내지 못함: {st['steps']}")
    return {"exit_code": code, "sources": st["sources"], "counts": st["counts"], "failed": [x for x in st["steps"] if x["status"] != "ok"]}


def tables() -> dict:
    """엔진의 새 줄로 12차가 읽는 표(series8, frame10, pred10)를 잇는다. pred10의 새 줄은 엔진이 오늘 낸 표본 밖 예측이다."""
    sys.path[:0] = [str(HERE.parent / "r10"), str(HERE.parents[2] / "src")]
    import engine10 as E
    import numpy as np
    import pandas as pd

    e = E.Engine(W / "r10x/home")
    got, build = {}, E.S.build
    E.S.build = lambda k: (got.setdefault("raw", E.S.load(k)), build(k))[1]       # 엔진이 이은 도시별 원자료를 그대로 받아 연구용 표(frame10)도 같은 자료로 만든다
    s, m = e.series()
    E.S.load = lambda _: got["raw"]
    s.to_parquet(W / "r10start/baseline/series8.parquet")
    f = E.F.build(s, m, None)
    f.to_parquet(W / "r12/frame10.parquet")
    p = pd.read_parquet(W / "r10/pred10_base.parquet")                            # 연구가 끝났을 때의 표본 밖 예측. 여기에 실전 날짜만 더한다
    o = pd.read_csv(W / "r10x/home/history/oos_live.csv", parse_dates=["date"]).drop_duplicates(["key", "date", "target"], keep="last")
    o = o[~pd.MultiIndex.from_frame(o[["key", "date", "target"]]).isin(pd.MultiIndex.from_frame(p[["key", "date", "target"]]))]
    x = f[["key", "date", "now", "kind"]].drop_duplicates(["key", "date"])
    o = o.merge(x, on=["key", "date"], how="inner")
    o["c10"] = o[list(E.M.EXPERTS)].mean(axis=1)
    o["g10"] = np.where(o.grp.notna(), (o.c10 + o.grp) / 2, o.c10)
    o["p10"] = o.c10
    q = pd.concat([p, o.reindex(columns=p.columns)], ignore_index=True)
    for t in q.target.unique():                                                  # 정답과 공개일은 새 표에서 다시 읽는다
        i = q.index[q.target == t]
        z = q.loc[i, ["key", "date"]].merge(f[["key", "date", f"y_{t}", f"known_{t}", "now"]].drop_duplicates(["key", "date"]), on=["key", "date"], how="left")
        new = q.y[i].isna().to_numpy() & z[f"y_{t}"].notna().to_numpy()
        q.loc[i[new], "y"] = (z[f"y_{t}"] - z.now).to_numpy()[new] if p.y.abs().median() < 1 else z[f"y_{t}"].to_numpy()[new]
        miss = q.known[i].isna().to_numpy()
        q.loc[i[miss], "known"] = z[f"known_{t}"].to_numpy()[miss]
    q.to_parquet(W / "r10/pred10.parquet")
    os.environ["FARMPRICE_W"], os.environ["FARMPRICE_RAW"] = str(W), str(RAW)
    sys.path.insert(0, str(HERE))
    import tab12

    tab12.rows()
    r = pd.read_parquet(W / "r12/tab_rows.parquet")                              # 마지막 거래일 줄은 뺀다. 그래야 tab12 --live가 그 줄을 '지금'으로 예측한다
    r[r.date < r.key.map(f.groupby("key").date.max())].to_parquet(W / "r12/tab_rows.parquet")
    return {"last": str(s.date.max().date()), "new_oos_rows": len(o), "six": {k: str(g.date.max().date()) for k, g in s.groupby("key") if k in ("onion", "clove", "apple", "pear", "beef", "pork")}}


def sh(*cmd: str, **env) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "FARMPRICE_W": str(W), "FARMPRICE_RAW": str(RAW), "OMP_NUM_THREADS": "1", "PYTHONWARNINGS": "ignore", **env})
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout)[-600:])
    return r.stdout[-1500:]


def many(cmds: list[tuple[str, ...]], **env) -> str:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as ex:
        return "\n".join(x[-300:] for x in ex.map(lambda c: sh(*c, **env), cmds))


def risk(h: str, side: str) -> None:
    """risk12.fit을 그대로 부르되 해 목록만 올해까지 늘린다(원래 코드는 2026년까지)."""
    sys.path.insert(0, str(HERE))
    import risk12 as R

    R.range = lambda a, b: range(a, max(b, datetime.now(KST).year + 1))
    R.fit(int(h), side)


def run(path: Path, only: list[str] | None, limit: float) -> int:
    d = json.loads(path.read_text(encoding="utf8"))
    now = datetime.now(KST)
    py, r12 = sys.executable, lambda n, *a: (sys.executable, str(HERE / n), *a)
    env13 = {"FARMPRICE_HOME": str(W / "r10x/home"), "FARMPRICE_R12_LEDGER": str(W / "r12/live/forecasts.jsonl")}
    log = {"run_at": now.isoformat(timespec="seconds"), "input": path.name, "collected": d["status"], "steps": {}}
    f = LIVE / "log" / f"day_{path.stem}.json"
    if f.exists():
        log = json.loads(f.read_text(encoding="utf8"))
    parts = {
        "경락가 더하기": lambda: ingest(d),
        "10차 엔진": lambda: json.loads(sh(py, __file__, "_engine", "--input", str(path)).splitlines()[-1]),
        "표 잇기": lambda: json.loads(sh(py, __file__, "_tables").splitlines()[-1]),
        "기간 맞춤(path12)": lambda: sh(*r12("path12.py")),
        "축산 새 모델(liv12)": lambda: many([r12("live12_model.py", "--item", i) for i in ("beef", "pork")]),
        "2차 릿지": lambda: many([(py, str(HERE.parent / "r2/livestock_formal.py"), "--data-dir", str(LIVE), "--monthly", str(W / "r3/livestock_monthly_predictions.csv"), "--items", i, "--out", str(W / "r12/r2new")) for i in ("beef", "pork")], PYTHONPATH=str(HERE.parents[2] / "src")),
        "TabPFN": lambda: many([(PFN, str(HERE / "tab12.py"), "--live", g, *t) for g, t in (("agri", ("d30", "a30", "m1")), ("live", ("d14", "d30", "a30", "m1")))], HF_HUB_DISABLE_XET="1", TABPFN_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="2"),
        "행동": lambda: sh(*r12("behav12.py", "--part", "ship")),
        "위험": lambda: many([(py, __file__, "_risk", "--h", h, "--side", s) for h in ("7", "14", "30") for s in ("up", "dn")]),
        "12차 기록": lambda: sh(*r12("live12.py", "record")),
        "12차 원장 검사": lambda: sh(*r12("live12.py", "verify")),
        "채점(1~12차)": lambda: sh(py, str(SCORER), "score", "--today", str(now.date()), "--out", str(LIVE / "scores13"), **env13),
        "채점 원장 검사": lambda: sh(py, str(SCORER), "verify", "--out", str(LIVE / "scores13"), **env13),
    }
    return go(parts, log, f, "12차 기록", only, limit)


def go(parts: dict, log: dict, f: Path, gate: str, only: list[str] | None = None, limit: float = 0) -> int:
    """단계를 차례로 돌리고 날마다의 결과 파일에 남긴다. gate(기록) 단계는 앞 단계가 모두 끝났을 때만 한다."""
    ready = lambda n: log["steps"].get(n, {}).get("ok")
    before = list(parts)[: list(parts).index(gate)]
    start, code = time.time(), 0
    for n, fn in parts.items():
        if (only and n not in only) or (ready(n) and not n.startswith(("채점", "12차 원장", "13차 원장"))):  # 끊겼다가 다시 돌리면 끝난 단계는 건너뛴다
            continue
        t = time.time()
        if n == gate and not all(map(ready, before)):
            log["steps"][n], code = {"ok": False, "skipped": f"끝나지 않은 앞 단계: {[x for x in before if not ready(x)]}"}, 2
            print(n, log["steps"][n], flush=True)
            continue
        if limit and t - start > limit:
            print("시간이 다 되어 멈춤. 같은 명령을 다시 돌리면 이어서 한다. 다음:", n, flush=True)
            return 3
        try:
            log["steps"][n] = {"ok": True, "sec": 0, "out": fn()}
        except Exception as e:  # noqa: BLE001
            log["steps"][n], code = {"ok": False, "error": f"{type(e).__name__}: {str(e)[-600:]}"}, 2
        log["steps"][n]["sec"] = round(time.time() - t, 1)
        print(n, log["steps"][n], flush=True)
        f.write_text(json.dumps(log, ensure_ascii=False, indent=1, default=str), encoding="utf8")
    return code


def chain(p: Path) -> str:
    """덧붙인 원장의 해시 사슬 검사(13차 원장과 전문가 값)."""
    sys.path.insert(0, str(HERE))
    os.environ["FARMPRICE_W"], os.environ["FARMPRICE_RAW"] = str(W), str(RAW)
    import live12

    rows = live12.read(p)
    live12.check(rows)
    return f"{p.name} {len(rows)}줄 정상"


def base13() -> None:
    """base13을 그대로 부르되 오늘 날짜의 값은 뺀다. 오전에 받은 오늘 경락가는 아직 다 차지 않은 값이고, 10차·12차도 당일 값을 쓰지 않는다."""
    sys.path.insert(0, str(SCORER.parent))
    import base13 as B
    import pandas as pd

    today, All = pd.Timestamp(datetime.now(KST).date()), B.Truth

    def cut() -> object:
        t = All(asof=today - pd.Timedelta(days=1))
        t.__dict__["kamis"] = t.kamis[t.kamis.date < today].reset_index(drop=True)
        return t

    B.Truth = cut
    B.main()


def own7() -> None:
    """13차 기록이 읽는 앞 회차 표를 실전 폴더에 따로 둔다. 그래야 save에 담긴다."""
    if (W / "r7").is_symlink():                                                  # 7차 표는 달마다 새 줄이 생기므로 연구 폴더의 것을 고치지 않게 따로 둔다
        src = (W / "r7").resolve()
        (W / "r7").unlink()
        (W / "r7").mkdir()
        for p in src.iterdir():
            shutil.copy(p, W / "r7" / p.name) if p.name in ("mon7_pred.parquet", "day7_pred.parquet") else link(p, W / "r7" / p.name)
    if not (W / "r12/main12_final.parquet").exists():
        shutil.copy(SRC_W / "r12/main12_final.parquet", W / "r12/main12_final.parquet")


def month(limit: float, stale: bool) -> int:
    """매월 23일의 13차 기록. 순서와 규칙은 13차 RESEARCH_STATE의 '매월 기록'을 따른다. 코드와 얼린 설정은 13차 것을 부르기만 한다."""
    now = datetime.now(KST)
    r13, py = SCORER.parent, sys.executable
    f = LIVE / "log" / f"month_{now:%Y%m}.json"
    log = json.loads(f.read_text(encoding="utf8")) if f.exists() else {"run_at": now.isoformat(timespec="seconds"), "steps": {}}
    if log["steps"].get("13차 기록", {}).get("ok"):
        print("이번 달은 이미 적었다", f)
        return 0
    if not stale:                                                                # 12차 값이 오늘 자료로 적힌 뒤에만 한다
        d = LIVE / "log" / f"day_live_input_{now:%Y%m%d}.json"
        if not d.exists() or not json.loads(d.read_text(encoding="utf8"))["steps"].get("12차 기록", {}).get("ok"):
            raise SystemExit("오늘의 12차 기록이 끝나지 않았다. run을 먼저 끝낸다")
    own7()
    env = {"FARMPRICE_HOME": str(W / "r10x/home"), "FARMPRICE_R12_LEDGER": str(W / "r12/live/forecasts.jsonl"), "FARMPRICE_R13_SCORES": str(LIVE / "scores13/scores13.jsonl"), "OMP_NUM_THREADS": "4"}
    do = lambda n, *a, **e: sh(py, str(r13 / f"{n}.py"), *a, **{**env, **e})

    def base() -> str:
        made = [W / "r13/series13.parquet", W / "r13/frame13.parquet"]
        for p in made:
            p.unlink(missing_ok=True)
        try:
            return sh(py, __file__, "_base", **env)
        except RuntimeError as e:                                                # 표를 다 만든 뒤 11차 표와 견주는 줄은 보관본에 그 표가 없으면 멈춘다. 만드는 일과는 상관없다
            if "parity_live" in str(e) and all(p.exists() for p in made):
                return "표는 만듦. 11차 표와의 견줌은 건너뜀"
            raise

    def old() -> str:
        """1~7차 모델의 새 기준일 값(old13). 실패해도 멈추지 않는다. 그때는 빈 전문가가 절반을 넘어 record13이 12차 값을 적는다."""
        try:
            x = do("old13", "run", "--limit", "3000")
        except RuntimeError as e:
            return f"실패(전문가 부족으로 적힌다): {str(e)[-400:]}"
        try:
            return x + do("old13", "save")
        except RuntimeError as e:
            return x + f" 보관 실패: {str(e)[-200:]}"

    parts = {
        "옛 전문가(old13)": old,
        "바탕 표(base13)": base,
        "릿지(learn13)": lambda: do("learn13", "ridge", "--t", "m1"),
        "나무(learn13)": lambda: do("learn13", "tree", "--t", "m1"),
        "시장 기억(memory13)": lambda: do("memory13", "--t", "m1") + do("memory13", "--t", "m1", "--keys", "apple_rep", "pear_rep", "--tag", "_rep"),
        **{f"경보 {h}일(spike13)": lambda h=h: do("spike13", "fit", "--h", h) for h in ("7", "14", "30")},
        "13차 기록": lambda: do("record13", "--issued", datetime.now(KST).isoformat(timespec="seconds")),
        "13차 원장 검사": lambda: [chain(W / "r13/live" / n) for n in ("forecasts.jsonl", "experts.jsonl")],
        "채점(1~13차)": lambda: sh(py, str(SCORER), "score", "--today", str(now.date()), "--out", str(LIVE / "scores13"), **env),
        "채점 원장 검사": lambda: sh(py, str(SCORER), "verify", "--out", str(LIVE / "scores13"), **env),
    }
    return go(parts, log, f, "13차 기록", None, limit)


def report(day: str | None) -> dict:
    """오늘 새로 적은 예측과 채점의 수, 성적. 성적은 공식이면서 대표 판이고 순수 미래인 줄만 센다."""
    import pandas as pd

    day = day or str(datetime.now(KST).date())
    rd = lambda p: [json.loads(x) for x in p.open(encoding="utf8")] if p.exists() else []
    ten, tw = rd(W / "r10x/home/ledger/forecasts.jsonl"), rd(W / "r12/live/forecasts.jsonl")
    sc = list({r["key"]: r for r in rd(LIVE / "scores13/scores13.jsonl")}.values())
    for r in sc:                                                                 # 13차 경보: 발행일 당일이 기간에 들어 있으면 일부 관측으로 본다(원장은 고치지 않고 셀 때만)
        if r["target"].startswith("alarm") and r["status"] == "순수 미래" and r["target_start"] <= r["issued"][:10]:
            r["status"] = "일부 관측"
    a, b = [r for r in ten if r["issued_at"][:10] == day], [r for r in tw if r["issued_at"][:10] == day]
    good = [r for r in sc if r["state"] == "공식" and r["primary"] and r["status"] == "순수 미래"]
    out = {"day": day, "R10 새 기록": len(a), "R12 새 기록": pd.Series([r["kind"] for r in b], dtype=object).value_counts().to_dict(), "R12 기준일": pd.Series([r["observed_at"] for r in b], dtype=object).value_counts().to_dict(), "오늘 새 채점": sum(r["scored_on"] == day for r in sc), "채점 상태": pd.Series([f"{r['state']}/{r['status']}" for r in sc], dtype=object).value_counts().to_dict(), "성적으로 세는 줄": len(good), "성적의 목표 끝날 가짓수": len({r["target_end"] for r in good})}
    (LIVE / "log" / f"report_{day}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    p = pd.DataFrame([r for r in good if r["measure"] == "가격"])
    if len(p):
        print(p.groupby(["round", "target", "model"]).agg(n=("ape", "size"), 날=("target_end", "nunique"), 오차=("ape_common", "mean"), 지금값그대로=("now_ape", "mean")).round(2).to_string())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("setup", "run", "month", "report", "save", "restore", "_engine", "_tables", "_risk", "_base"))
    ap.add_argument("--input", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--limit", type=float, default=0, help="이 초를 넘기면 다음 단계를 시작하지 않고 끝 코드 3으로 멈춘다")
    ap.add_argument("--day")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--stale", action="store_true", help="오늘의 run이 없어도 마지막 12차 기록으로 적는다")
    ap.add_argument("--h")
    ap.add_argument("--side")
    a = ap.parse_args()
    if a.cmd == "setup":
        setup()
    elif a.cmd == "run":
        raise SystemExit(run(a.input, a.only, a.limit))
    elif a.cmd == "month":
        raise SystemExit(month(a.limit, a.stale))
    elif a.cmd == "save":
        save(a.base)
    elif a.cmd == "restore":
        restore()
    elif a.cmd == "report":
        report(a.day)
    elif a.cmd == "_base":
        base13()
    elif a.cmd == "_risk":
        risk(a.h, a.side)
    else:
        r = engine(json.loads(a.input.read_text(encoding="utf8"))) if a.cmd == "_engine" else tables()
        print(json.dumps(r, ensure_ascii=False, default=str))
