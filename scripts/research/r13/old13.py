"""옛 전문가(1~7차 월 모델 18개)의 새 기준일 값을 만든다. record13이 새 목표 달을 예측하기 전에 돌린다.

    python scripts/research/r13/old13.py run  [--limit 500]     # 처음부터 끝까지. 끝 코드 3이면 같은 명령을 다시(끝낸 단계는 건너뜀)
    python scripts/research/r13/old13.py save                   # 시작 자료와 기반 모델 계산을 프로젝트 파일에 보관
    python scripts/research/r13/old13.py restore                # 새 컴퓨터에서 되살림
    python scripts/research/r13/old13.py run --asof 2026-11-22 --tag test   # 되짚기 시험: 그날까지의 자료만 쓰고 그 전달의 월 가격도 일별 값으로 만든다
    python scripts/research/r13/old13.py compare --tag test     # 7차 표(mon7_pred)와 견준다

4차(short, oper4, base_monthly) -> 6차(frame6, adapt6) -> 7차(frame7, fm7, model7)의 코드를 고치지 않고 차례로 부른다.
- 새 일별 값: 농산물은 10차 저장소(store.sqlite)의 aT 도시별 값, 축산은 raw/ekape_auction_recent.
- 새 월 가격: 공식 월 자료가 아직 없는 달은 일별 값으로 만든다(농산물은 도시·품종마다 단순 평균, 축산은 마릿수 가중 평균).
- 기반 모델(Chronos-2, TimesFM 2.5, Toto 2.0)은 아직 계산하지 않은 날짜만 돌린다.
결과는 r13/mon7_live.parquet에 새 기준일만 덧붙인다. 이미 있는 기준일은 고치지 않는다. 운영 코드와 원장은 건드리지 않는다.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES, SRC = HERE.parent, HERE.parents[2] / "src"
BASE = Path(os.environ.get("FARMPRICE_OLD13", "/home/user/old13"))
FMPY = os.environ.get("FARMPRICE_FM", "/home/user/fmenv/v/bin/python")
STORE = Path(os.environ.get("FARMPRICE_OLD13_STORE", "/mnt/project-files/data/processed/research-r13/old13"))
ITEM = {"onion": ("양파",), "garlic": ("깐마늘(국산)",), "garlic_bulb": ("피마늘",), "apple": ("사과",), "pear": ("배",)}
NEW6 = {"pork": "20250201", "beef": "20260101"}   # 6차가 쓴 축평원 일별 값의 첫날. 그 뒤에 받은 더 옛 값은 6차의 결합이 배우지 않았으므로 넣지 않는다
MODELS = ("chronos2", "timesfm25", "toto2")
FREE = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open(encoding="utf8")]


def dump(p: Path, rows: list[dict]) -> int:
    if rows:
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    return len(rows)


# ---------------------------------------------------------------- 자료

def crops(raw: Path, asof: pd.Timestamp) -> dict:
    """일별 새 줄과, 공식 월 자료가 없는 끝난 달의 월 가격."""
    from truth13 import Truth

    k, out = Truth(asof).kamis, {}
    k = k[k.date <= asof]
    k = k.assign(price=k.p * k.unit_sz.astype(float), size=k.unit_sz.astype(float).map(lambda v: f"{v:g}"))
    end = k.date.max()
    for name, items in ITEM.items():
        q = k[k.item_nm.isin(items) & k.grd_nm.isin(["상품", "중품"]) & (k.unit == "kg")]
        base = {"_item": name, "se_nm": "중도매"}
        if name != "garlic_bulb":
            folder = raw / "region_price" / name
            last = max(r["exmn_ymd"] for f in folder.glob("*.jsonl") for r in lines(f))
            new = q[q.date > pd.Timestamp(last)]
            out[name] = dump(folder / "zz_live.jsonl", [base | {"exmn_ymd": f"{r.date:%Y%m%d}", "sgg_cd": r.sgg_cd, "vrty_nm": r.vrty_nm, "grd_nm": r.grd_nm, "unit": r.unit, "unit_sz": r.size, "exmn_dd_avg_prc": f"{r.price:g}"} for r in new.itertuples()])
        folder = raw / "monthly_price" / name
        last = pd.Period(max(r["exmn_ym"] for f in folder.glob("*.jsonl") for r in lines(f)), "M")
        m = q.date.dt.to_period("M")
        g = q[(m > last) & (m < end.to_period("M"))].assign(ym=lambda d: d.date.dt.strftime("%Y%m")).groupby(["ym", "sgg_cd", "vrty_nm", "grd_nm", "unit", "size"]).price.mean().round(0).reset_index()
        out[name + "_월"] = sorted(g.ym.unique())
        dump(folder / "zz_live.jsonl", [base | {"exmn_ym": r.ym, "sgg_cd": r.sgg_cd, "vrty_nm": r.vrty_nm, "grd_nm": r.grd_nm, "unit": r.unit, "unit_sz": r.size, "pmm_avgprc": f"{r.price:g}"} for r in g.itertuples()])
    return out | {"농산물 마지막 날": str(end.date())}


def livestock(raw: Path) -> dict:
    out = {}
    for i, amt, tag in (("beef", "CTotAmt", {"judgeBreedNm": "한우", "judgeSexNm": "거세"}), ("pork", "c_1101eTotAmt", {"skinNm": "탕박"})):
        d = pd.DataFrame([r for f in sorted((raw / "ekape_auction_recent" / i).glob("*.jsonl")) for r in lines(f) if r["gradeNm"] == "등외제외"]).drop_duplicates("auctYmd")
        d = d.assign(p=pd.to_numeric(d[amt], errors="coerce"), n=pd.to_numeric(d[amt.replace("Amt", "Cnt")], errors="coerce"), ym=d.auctYmd.str[:6])
        d = d[(d.p > 0) & (d.n > 0)]
        folder = raw / "ekape_auction_month" / i
        last = max(f.name[:7].replace("-", "") for f in folder.glob("*.jsonl"))
        g = d[(d.ym > last) & (d.ym < d.ym.max())]
        s = (g.p * g.n).groupby(g.ym).sum() / g.groupby("ym").n.sum()
        dump(folder / "zz_live.jsonl", [{"_item": i, "gradeNm": "등외제외", "reqStartYmd": f"{m}01", amt: str(round(v))} | tag for m, v in s.items()])
        out[i] = {"마지막 날": d.auctYmd.max(), "만든 달": list(s.index)}
    return out


def data(run: Path, asof: pd.Timestamp, back: bool) -> dict:
    """시작 자료를 옮기고 asof까지의 새 값을 더한다. back(되짚기)이면 시작 자료에서도 그 뒤의 값과 그 전달의 공식 월 가격을 지운다."""
    from truth13 import RAW

    raw = run / "data/raw"
    shutil.rmtree(run, ignore_errors=True)
    shutil.copytree(BASE / "start", run / "data")
    shutil.rmtree(raw / "ekape_auction_recent")
    shutil.copytree(RAW / "ekape_auction_recent", raw / "ekape_auction_recent")
    for i, first in NEW6.items():
        (run / "new6" / i).mkdir(parents=True)
        dump(run / "new6" / i / "daily.jsonl", [r for f in sorted((raw / "ekape_auction_recent" / i).glob("*.jsonl")) for r in lines(f) if r["auctYmd"] >= first and r["auctYmd"] <= f"{asof:%Y%m%d}"])
    for r in ("research-r4", "research-r7"):
        shutil.rmtree(run / "data/processed" / r)
        (run / "data/processed" / r).mkdir()
    day, month = f"{asof:%Y%m%d}", str(asof.to_period("M") - 1).replace("-", "")
    cuts = [("region_price", "exmn_ymd", day), ("ekape_auction_recent", "auctYmd", day)] + ([("monthly_price", "exmn_ym", str(asof.to_period("M") - 2).replace("-", ""))] if back else [])
    for folder, col, end in cuts:
        for f in (raw / folder).glob("*/*.jsonl"):
            r = [x for x in lines(f) if x[col] <= end]
            f.unlink()
            dump(f, r)
    if back:
        for f in (raw / "ekape_auction_month").glob("*/*.jsonl"):
            if f.name[:7].replace("-", "") >= month:
                f.unlink()
    return crops(raw, asof) | livestock(raw)


# ---------------------------------------------------------------- 단계

def py(path: str, *a, one: bool = False, python: str = sys.executable) -> None:
    env = {k: v for k, v in os.environ.items() if k not in FREE} | {"PYTHONPATH": str(SRC), "PYTHONWARNINGS": "ignore"} | ({k: "1" for k in FREE} if one else {})
    subprocess.run([python, str(RES / path), *map(str, a)], check=True, env=env, stdout=subprocess.DEVNULL)


def cache(name: str) -> Path:
    return BASE / "start/fm" / f"{name}.parquet"


def fm(job: str, run: Path, budget: float) -> bool:
    """기반 모델 환경에서 이 파일의 fmrun을 부른다. 시간이 다 되면 거짓."""
    env = {k: v for k, v in os.environ.items() if k not in FREE} | {"HF_HUB_DISABLE_XET": "1", "PYTHONPATH": ""}
    return subprocess.run([FMPY, str(HERE / "old13.py"), "fmrun", "--job", job, "--dir", str(run), "--limit", str(int(budget))], env=env).returncode == 0


def fmrun(job: str, run: Path, limit: float) -> int:
    """job: r4(월 가격), r6(돼지 당월 어림), r7:<모델>(일별). 보관본에 없는 열쇠만 계산해 덧붙인다."""
    t0 = time.time()
    folder, model = ("r7", job.split(":")[1]) if ":" in job else ("r4", "chronos2")
    sys.path.insert(0, str(RES / folder))
    make = getattr(__import__("fm7" if folder == "r7" else "fm"), model)
    if job == "r4":
        import fm as F

        s = pd.read_parquet(run / "data/processed/research-r4/monthly_series.parquet")
        keys, xs = [], []
        for name, g in s.groupby("series", sort=False):
            price = np.exp(g.log_price.to_numpy()).astype(np.float32)
            for n in range(F.MIN_MONTHS, len(price) + 1):
                keys.append((name, g.month.iloc[n - 1]))
                xs.append(price[:n])
        cols, key, file = [f"h{h}" for h in range(1, F.HORIZON + 1)], ["series", "cut"], cache("r4_chronos2")
    elif job == "r6":
        q = pd.read_parquet(run / "r6/ai_inputs_main.parquet")
        keys, xs = [(m, str(pd.Timestamp(d).date())) for m, d in zip(q.month, q.date)], [np.asarray(x, np.float32) for x in q.history]
        cols, key, file = ["h1", "h2", "h3"], ["month", "date"], cache("r6_chronos2")
    else:
        z = np.load(run / "data/processed/research-r7/fm_inputs.npz")
        keys, xs = list(zip(z["item"].tolist(), z["date"].tolist())), [r[np.isfinite(r)] for r in z["x"]]
        cols, key, file = [f"c{j}" for j in range(1, 65)], ["item", "date"], cache(f"r7_{model}")
    old = pd.read_parquet(file)
    have = set(zip(old[key[0]].astype(str), old[key[1]].astype(str)))
    todo = [i for i, k in enumerate(keys) if (str(k[0]), str(k[1])) not in have]
    print(job, "새로 계산할 것", len(todo), flush=True)
    for a in range(0, len(todo), 100):
        if a and time.time() - t0 > limit:
            return 3
        part = todo[a:a + 100]
        p = make([xs[i] for i in part])[:, :len(cols)]
        base = np.array([xs[i][-1] for i in part])[:, None] if ":" in job else 1.0
        new = pd.DataFrame(np.log(np.maximum(p, 1.0) / base), columns=cols).astype(old[cols[0]].dtype)
        new.insert(0, key[1], [keys[i][1] for i in part])
        new.insert(0, key[0], [keys[i][0] for i in part])
        old = pd.concat([old, new], ignore_index=True)
        old.to_parquet(file, index=False)
    return 0


def steps(run: Path) -> list[tuple]:
    d, r4, r6, r7 = run / "data", run / "data/processed/research-r4", run / "r6", run / "data/processed/research-r7"
    a4, a6 = ("--data-dir", d, "--out", r4), ("--data-dir", d, "--new", run / "new6", "--kmta", d / "raw/kmta_daily", "--r4", r4, "--out", r6)

    def oper(_):
        """옛 달의 운영 예측은 그대로다(같은 값이 나오는 것을 확인함). 시작 자료의 마지막 두 달부터만 새로 만들어 잇는다."""
        old = pd.read_parquet(BASE / "start/processed/research-r4/oper4.parquet")
        first = old.month.max() - 2
        code = "import sys, pandas as pd\nfrom pathlib import Path\nsys.path.insert(0, sys.argv[1])\nimport oper4\noper4.table(Path(sys.argv[2]), pd.Period(sys.argv[3], 'M')).to_parquet(sys.argv[4])\n"
        env = {k: v for k, v in os.environ.items() if k not in FREE} | {"PYTHONPATH": str(SRC)}
        subprocess.run([sys.executable, "-c", code, str(RES / "r4"), str(d), str(first), str(r4 / "new_oper.parquet")], check=True, env=env)
        new = pd.read_parquet(r4 / "new_oper.parquet")
        pd.concat([old[old.month < new.month.min()], new], ignore_index=True).to_parquet(r4 / "oper4.parquet")

    def short(_):
        """4차 단기·월 모델. 2차 코드의 마지막 해가 2026으로 적혀 있어, 고치지 않고 부를 때만 자료의 해로 늘린다."""
        code = "import sys\nsys.path.insert(0, sys.argv.pop(1))\nimport short\nf = short.S.run_target\nf.__defaults__ = (f.__defaults__[0], max(f.__defaults__[1], int(sys.argv.pop(1))))\nshort.main()\n"
        env = {k: v for k, v in os.environ.items() if k not in FREE} | {"PYTHONPATH": str(SRC), "PYTHONWARNINGS": "ignore"}
        last = max(r["exmn_ymd"] for f in (d / "raw/region_price/onion").glob("*.jsonl") for r in lines(f))[:4]
        subprocess.run([sys.executable, "-c", code, str(RES / "r4"), last, *map(str, a4)], check=True, env=env, stdout=subprocess.DEVNULL)

    def ai6(left):
        if not fm("r6", run, left):
            return False
        q = pd.read_parquet(cache("r6_chronos2"))
        q.assign(date=pd.to_datetime(q.date)).to_parquet(r6 / "ai_main.parquet", index=False)

    def scored(_):
        a = pd.read_parquet(r6 / "adapt_main.parquet")                      # frame7이 읽는 세 후보(adapt_smooth, fixed_share, stacking)는 adapt6이 낸 그대로다
        a.to_parquet(d / "processed/research-r6/scored_main.parquet", index=False)

    def fm7(left):
        t = time.time()
        for m in MODELS:
            if not fm(f"r7:{m}", run, left - (time.time() - t)):
                return False
            shutil.copy(cache(f"r7_{m}"), r7 / f"fm_{m}.parquet")

    def fm4(left):
        if not fm("r4", run, left):
            return False
        shutil.copy(cache("r4_chronos2"), r4 / "fm_chronos2.parquet")

    return [("월 가격 줄", lambda _: py("r4/base_monthly.py", *a4, "--series-only")), ("4차 기반 모델", fm4), ("4차 월 예측", lambda _: py("r4/base_monthly.py", *a4)), ("4차 운영 예측", oper), ("4차 단기·월 모델", short),
            ("6차 입력", lambda _: (r6.mkdir(exist_ok=True), py("r6/frame6.py", "inputs", *a6))[1]), ("6차 기반 모델", ai6), ("6차 표", lambda _: py("r6/frame6.py", "build", *a6)), ("6차 적응 결합", lambda _: py("r6/adapt6.py", "--out", r6, one=True)), ("6차 결과", scored),
            ("7차 표", lambda _: py("r7/frame7.py", "--data-dir", d, "--out", r7)), ("7차 기반 모델 입력", lambda _: py("r7/fm7.py", "inputs", "--data-dir", d, "--out", r7)), ("7차 기반 모델", fm7), ("7차 결합", lambda _: py("r7/model7.py", "--out", r7, "--only", "mon", one=True))]


def go(tag: str, asof: str | None, limit: float, until: str | None = None) -> int:
    t0, run, day = time.time(), BASE / "run" / tag, pd.Timestamp(asof or until) if asof or until else pd.Timestamp.now("Asia/Seoul").tz_localize(None).normalize() - pd.Timedelta(days=1)   # 당일 값은 아직 다 차지 않아 뺀다
    mark = run / "done.json"
    from truth13 import RAW, Truth

    stamp = {"asof": asof, "kamis": str(Truth(day).kamis.date.max().date()), "auction": max(r["auctYmd"] for f in (RAW / "ekape_auction_recent").glob("*/*.jsonl") for r in lines(f) if r["auctYmd"] <= f"{day:%Y%m%d}")}
    done = json.loads(mark.read_text()) if mark.exists() else {}
    if done.get("stamp") != stamp:                                              # 새 자료가 들어왔으면 처음부터
        got = data(run, day, bool(asof))
        print(got, flush=True)
        done = {"stamp": stamp, "data": got, "steps": []}
        mark.write_text(json.dumps(done, ensure_ascii=False))
    for name, f in steps(run):
        if name in done["steps"]:
            continue
        if time.time() - t0 > limit:
            return 3
        t = time.time()
        if f(limit - (t - t0)) is False:
            return 3
        done["steps"].append(name)
        mark.write_text(json.dumps(done, ensure_ascii=False))
        print(f"{name}: {time.time() - t:.0f}초", flush=True)
    if asof is None and tag == "live":
        append(run)
    return 0


def append(run: Path) -> None:
    """새 기준일만 덧붙인다. 옛 기준일은 7차 표와 앞서 적은 값이 그대로 남는다."""
    from common13 import OUT, W

    new, to = pd.read_parquet(run / "data/processed/research-r7/mon7_pred.parquet"), OUT / "mon7_live.parquet"
    old = pd.read_parquet(W / "r7/mon7_pred.parquet", columns=["item", "origin"])
    had = pd.read_parquet(to) if to.exists() else None
    last = pd.concat([old, had[["item", "origin"]]] if had is not None else [old]).groupby("item").origin.max()
    add = new[(new["item"] != "bulb") & (new.origin > new["item"].map(last))]
    pd.concat([had, add] if had is not None else [add], ignore_index=True).to_parquet(to, index=False)
    print("덧붙인 줄", len(add), add.groupby("item").origin.max().astype(str).to_dict(), "목표", sorted(add[add.k == 1].goal.unique()))


def compare(tag: str) -> pd.DataFrame:
    """같은 기준일의 7차 표와 견준다(로그 차이의 %)."""
    import experts13 as E
    from common13 import W

    run = BASE / "run" / tag
    a, b = (pd.read_parquet(p, columns=["item", "origin", "k", "goal", *E.MON7, "last"]) for p in (W / "r7/mon7_pred.parquet", run / "data/processed/research-r7/mon7_pred.parquet"))
    m = a[a["item"] != "bulb"].merge(b, on=["item", "origin", "k", "goal"], suffixes=("", "_n"))
    m = m[(m.k == 1) & (m.origin >= m.origin.max() - pd.DateOffset(months=12))]
    out = []
    for new, g in m.groupby(m.origin.dt.to_period("M") == m.origin.max().to_period("M")):
        for c in [*E.MON7, "last"]:
            e = (g[c] - g[c + "_n"]).abs() * 100
            out.append({"기간": "새 달" if new else "앞선 11달", "전문가": c, "n": int(e.notna().sum()), "빈 칸 차이": int((g[c].isna() != g[c + "_n"].isna()).sum()), "가운데 %": e.median(), "가장 큰 %": e.max(), "품목": g["item"][e.idxmax()] if e.notna().any() else ""})
    r = pd.DataFrame(out)
    r.to_csv(run / "compare.csv", index=False)
    print(r.round(3).to_string())
    return r


def keep(back: bool) -> None:
    tar = STORE / "start.tar"
    if back:
        if (BASE / "start").exists():
            raise SystemExit("이미 폴더가 있다")
        BASE.mkdir(parents=True, exist_ok=True)
        with (BASE / "start.tar").open("wb") as h:
            for p in sorted(STORE.glob("start.tar.*")):
                h.write(p.read_bytes())
        subprocess.run(["tar", "-xf", BASE / "start.tar", "-C", BASE], check=True)
        return (BASE / "start.tar").unlink()
    STORE.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-cf", BASE / "start.tar", "-C", BASE, "start"], check=True)
    with (BASE / "start.tar").open("rb") as h:
        n = 0
        while b := h.read(50_000_000):
            Path(f"{tar}.{n:02d}").write_bytes(b)
            n += 1
    print("보관", STORE, n, "조각")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "compare", "save", "restore", "fmrun"))
    ap.add_argument("--asof")
    ap.add_argument("--day", help="이날까지의 값만 쓴다(기본은 어제)")
    ap.add_argument("--tag", default="live")
    ap.add_argument("--limit", type=float, default=500)
    ap.add_argument("--job")
    ap.add_argument("--dir", type=Path)
    a = ap.parse_args()
    if a.cmd == "run":
        if a.asof and a.tag == "live":
            raise SystemExit("--asof 시험은 --tag를 따로 준다")
        sys.exit(go(a.tag, a.asof, a.limit, a.day))
    if a.cmd == "fmrun":
        sys.exit(fmrun(a.job, a.dir, a.limit))
    compare(a.tag) if a.cmd == "compare" else keep(a.cmd == "restore")
