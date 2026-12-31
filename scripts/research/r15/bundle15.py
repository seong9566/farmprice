"""전체 묶음 ZIP. 커밋한 뒤에 돌린다(코드는 HEAD에서 뽑는다).  python bundle15.py --reports <보고서 폴더> [--parts <조각 폴더>]"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from common15 import HEAD, HERE, OUT, ape
from live15 import LIVE

ROOT, NAME = HERE.parents[2], "FARMPRICE_R15_20_FULL_BUNDLE"
SKIP = {"onionprod15_rows.csv", "herd15_krei.csv", "season15_rows.csv"}                              # 농업관측 월보에서 옮긴 숫자는 싣지 않는다
CHECK = '''"""묶음 안의 파일만으로 주요 숫자를 다시 계산해 결과 표와 맞춘다.  python reproduction/recompute.py  (pandas만 필요)"""
import hashlib
import json
from pathlib import Path

import pandas as pd

T = Path(__file__).resolve().parents[1]
rd = lambda f: pd.read_csv(T / f)
rows = []


def check(name, got, want, tol=0.01):
    rows.append((name, got, want, abs(got - want) <= tol))


p, f = rd("predictions/price.csv.gz"), rd("results/final15.csv")
for r in f.to_dict("records"):
    z = p[(p["item"] == r["item"]) & (p.h == r["h"])].dropna(subset=["ape_r12", "ape_r14", "ape_R15"])
    check(f"가격 {r['품목']} {r['h']}개월 15차", z.ape_R15.mean(), r["15차"])
    check(f"가격 {r['품목']} {r['h']}개월 14차", z.ape_r14.mean(), r["14차"])
s, h = rd("predictions/slaughter.csv.gz"), rd("results/herd15.csv")
for (i, k), z in s.groupby(["item", "h"]):
    q = h[(h["item"] == i) & (h.h == k)]
    if len(q):
        check(f"도축 {i} {k}개월", z.ape_15.mean(), q["cand"].iloc[0])
        check(f"도축 {i} {k}개월 작년", z.ape_last_year.mean(), q["ref"].max(), 0.02)
t = rd("predictions/pork_transfer.csv.gz")
q = rd("results/transfer15.csv")
q = q[(q["품목"] == "돼지") & (q["기간"] == "평가") & (q["견준 것"] == "국내만 배운 같은 모델")]
for r in q.to_dict("records"):
    z = t[t.h == r["몇 달 뒤"]]
    check(f"전이 돼지 {r['몇 달 뒤']}개월", z.ape_overseas.mean(), r["해외 전이(%)"])
for n in ("r15_forecasts.jsonl", "r14_forecasts.jsonl"):
    prev = "0" * 64
    for x in (T / "live" / n).read_text(encoding="utf8").splitlines():
        r = json.loads(x)
        assert r["prev_hash"] == prev, f"{n}의 사슬이 끊겼습니다"
        prev = r["row_hash"]
bad = 0
for x in (T / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
    s_, g = x.split("  ", 1)
    bad += not (T / g).exists() or hashlib.sha256((T / g).read_bytes()).hexdigest() != s_
d = pd.DataFrame(rows, columns=["무엇", "다시 계산", "결과 표", "같음"])
print(d[~d["같음"]].to_string() if (~d["같음"]).any() else "불일치 없음")
print(f"숫자 {len(d)}개 가운데 {int(d['같음'].sum())}개가 같음, 해시가 다른 파일 {bad}개, 원장 두 개의 사슬 정상")
raise SystemExit(int((~d["같음"]).any() or bad > 0))
'''


def predictions(out: Path) -> None:
    out.mkdir()
    d = pd.read_parquet(OUT / "final15_pred.parquet")
    d = d[d.goal.between(*HEAD) & d.y.notna()]
    z = pd.DataFrame({"item": d["item"], "h": d.h, "goal": d.goal, "pick": d["고른 것"], "won_actual": np.exp(d.y).round(1)})
    for c in ("r12", "r14", "R15"):
        z[f"won_{c}"], z[f"ape_{c}"] = np.exp(d[c]).round(1), ape(d[c], d.y).round(4)
    z.to_csv(out / "price.csv.gz", index=False)
    d = pd.read_parquet(OUT / "herd15_pred.parquet").assign(g=lambda x: x.g.astype(str), item=lambda x: x["item"].astype(str))
    d = d[d.g.between(*HEAD) & d.y.notna()].dropna(subset=["m", "naive_ly"])
    pd.DataFrame({"item": d["item"], "h": d.h, "goal": d.g, "ape_15": ape(d.m, d.y).round(4), "ape_last_year": ape(d.naive_ly, d.y).round(4)}).to_csv(out / "slaughter.csv.gz", index=False)
    from price15 import truth
    y, R = truth("pork"), []
    for h in (1, 3, 6, 9, 12):
        o = pd.read_parquet(OUT / f"tr/seed_{h}.parquet")
        o = o[(o["item"].astype(str) == "pork") & o.goal.between(*HEAD)]
        a = y.reindex(pd.PeriodIndex(o.goal, freq="M")).to_numpy()
        m = lambda k: o.p + o[[c for c in o if c.startswith(k)]].mean(axis=1)
        q = pd.DataFrame({"h": h, "goal": o.goal, "ape_overseas": ape(m("gl"), a).round(4), "ape_domestic": ape(m("kr"), a).round(4)})
        R.append(q[np.isfinite(a)])
    pd.concat(R).to_csv(out / "pork_transfer.csv.gz", index=False)


def public_ledger(p: Path) -> None:
    """공개해도 되는 원장 사본. 견줌 값에서 작년 물량 원값을 되돌려 셀 수 있어 공급 줄의 compare를 뺀다. 해시는 원본의 것을 그대로 둔다."""
    r = [json.loads(x) for x in (LIVE / "forecasts.jsonl").read_text(encoding="utf8").splitlines()]
    p.write_text("".join(json.dumps({k: v for k, v in x.items() if k != "compare" or x["kind"] != "supply"}, ensure_ascii=False) + "\n" for x in r), encoding="utf8")


def pack(z: Path, base: Path, files: list[Path]) -> None:
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as q:
        for f in files:
            q.write(f, f.relative_to(base))
    with zipfile.ZipFile(z) as q:
        assert q.testzip() is None
    print(z.name, round(z.stat().st_size / 1e6, 1), "MB", len(files), "개")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, required=True)
    ap.add_argument("--parts", type=Path)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        top = Path(td) / NAME
        shutil.copytree(a.reports, top / "reports", ignore=shutil.ignore_patterns("*.zip"))
        for d in ("results", "live", "reproduction"):
            (top / d).mkdir()
        for f in sorted(OUT.glob("*15*.csv")):
            if f.name not in SKIP and "_part" not in f.name:
                shutil.copy(f, top / "results" / f.name)
        shutil.copy(HERE / "frozen15.json", top / "results")
        public_ledger(top / "live/r15_forecasts.jsonl")
        shutil.copy(LIVE / "live15_state.csv", top / "live")
        shutil.copy("/mnt/project-files/data/processed/research-r14/live/r14_forecasts.jsonl", top / "live")
        predictions(top / "predictions")
        tar = subprocess.run(["git", "archive", "HEAD", "src", "tests", "scripts", "docs/research/round15", "pyproject.toml", "README.md", "AGENTS.md"], cwd=ROOT, capture_output=True, check=True).stdout
        tarfile.open(fileobj=io.BytesIO(tar)).extractall(top / "source", filter="data")
        rep = top / "reproduction"
        (rep / "recompute.py").write_text(CHECK, encoding="utf8")
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        frz = subprocess.run(["uv", "pip", "freeze", "--python", sys.executable], capture_output=True, text=True).stdout
        (rep / "environment.txt").write_text(f"python {sys.version.split()[0]}\ncommit {head}\n\n{frz}", encoding="utf8")
        (rep / "MISSING_DATA.md").write_text("""# 싣지 않은 자료

| 자료 | 까닭 | 얻는 곳 |
|---|---|---|
| 도매가·도축·수입 원자료, 1~14차 모델의 예측 | 크기. 드라이브의 원자료 폴더와 앞 차수 묶음에 있음 | 공공데이터포털, 관세청, 통계청 |
| 돼지 도축 마릿수의 실제값 | 협회 자료의 재배포 조건을 확인하지 못함. 오차만 실음 | 협회 누리집, 축산물품질평가원 |
| 실전 원장 공급 줄의 견줌 값(`compare`) | 작년 물량 원값을 되돌려 셀 수 있어 사본에서 뺌. 줄의 해시는 원본의 것이라 앞뒤 사슬은 이어지지만, 공급 줄의 내용 해시는 사본만으로 다시 셀 수 없음 | 프로젝트 파일의 원본 원장 |
| 농업관측 월보의 전망 숫자 | 재배포 조건을 확인하지 못함. 오차만 실음 | 한국농촌경제연구원 농업관측센터 누리집 |
| 가락시장 반입 원값 | 정산 자료의 재배포 조건 때문에 오차만 실음 | 공공데이터포털(농림축산식품부) |
| 2021년 10월까지의 돼지 가격 | 협회 값에서 온 구간 | 협회 누리집 |
| 해외 가격 자료 | 크기와 이용 조건 | 14차 묶음의 MISSING_DATA |
""", encoding="utf8")
        (top / "README.md").write_text(f"""# FARMPRICE R15 묶음

먼저 `reports/FARMPRICE_R15_01_COMPREHENSIVE_REPORT.md`의 첫 페이지를 읽으세요.

| 폴더 | 내용 |
|---|---|
| reports | 보고서, 엑셀, 그림 |
| results | 모든 결과 표. `experiments15.csv`가 실험 기록 |
| predictions | 가격·도축·돼지 전이의 개별 예측과 오차(2022-01~2026-11) |
| live | 15차와 14차 원장의 사본, 채점을 기다리는 상태 |
| source | 코드와 시험(커밋 {head[:7]}). 15차는 `scripts/research/r15` |
| reproduction | 다시 계산(`python reproduction/recompute.py`), 환경, 뺀 자료 |
""", encoding="utf8")
        files = sorted(f for f in top.rglob("*") if f.is_file())
        (top / "SHA256SUMS.txt").write_text("\n".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(top)}" for f in files) + "\n", encoding="utf8")
        files.append(top / "SHA256SUMS.txt")
        r = subprocess.run([sys.executable, str(rep / "recompute.py")], capture_output=True, text=True)
        print(r.stdout[-1500:], r.stderr[-800:])
        assert r.returncode == 0
        pack(a.reports / f"{NAME}.zip", Path(td), files)
        if a.parts:                                                             # 드라이브 커넥터의 크기 한도 때문에 저마다 열리는 ZIP으로 나눈다
            a.parts.mkdir(parents=True, exist_ok=True)
            comp = lambda f: f.stat().st_size * (1 if f.suffix in (".gz", ".png", ".xlsx") else 0.35)
            bins: list[list[Path]] = []
            for f in sorted(files, key=lambda f: -comp(f)):
                b = next((b for b in bins if sum(comp(q) for q in b) + comp(f) < 5.5e6), None)
                bins.append([f]) if b is None else b.append(f)
            for i, b in enumerate(bins, 1):
                pack(a.parts / f"{NAME}_part{i}of{len(bins)}.zip", Path(td), sorted(b))


if __name__ == "__main__":
    main()
