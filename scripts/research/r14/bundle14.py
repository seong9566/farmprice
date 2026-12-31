"""14차 그림 ZIP과 전체 묶음 ZIP. 커밋한 뒤에 돌린다(코드는 HEAD에서 뽑는다).

    python scripts/research/r14/bundle14.py --reports <보고서 폴더> [--parts <조각 폴더>]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from common14 import C, OUT

HERE = Path(__file__).resolve().parent
ROOT, NAME = HERE.parents[2], "FARMPRICE_R14_REPORT_BUNDLE"
LIVE = Path("/mnt/project-files/data/processed/live-daily")
SIX = ["onion", "clove", "apple", "pear", "beef", "pork"]
MISSING = [
    ("인도 AGMARKNET 일별 가격(814MB)", "크기. 이용 조건은 GODL-India", "Hugging Face DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026"),
    ("유럽연합 과일·채소와 도체 가격", "크기. 재사용 가능(출처 표시)", "api.tech.ec.europa.eu, 인자는 global14.py의 eu_plants·eu_meat"),
    ("FAOSTAT", "크기. CC BY 4.0", "Hugging Face yuiseki/faostat"),
    ("스리랑카 HARTI", "CC BY-NC 4.0. 비영리 조건이라 원본을 싣지 않음", "공개 저장소 사본"),
    ("멕시코 SNIIM, 미국 AMS 정리본", "사본의 재배포 조건을 확인하지 못함", "공개 저장소 사본, 원 기관 누리집"),
    ("NOAA GHCN-Daily", "크기. 공개", "noaa-ghcn-pds.s3.amazonaws.com"),
    ("한국 도매가 원자료, 1~13차 모델과 예측", "앞 차수 묶음과 드라이브의 원자료 폴더에 있음", "공공데이터포털"),
    ("돼지 가격 2019-07~2021-10", "협회 값에서 온 구간. 재배포 조건을 확인하지 못해 오차만 실음", "협회 누리집"),
]
CHECK = '''"""묶음 안의 파일만으로 주요 숫자를 다시 계산해 결과 표와 맞춘다.  python reproduction/recompute.py  (pandas만 필요)"""
import hashlib
import json
from pathlib import Path

import pandas as pd

T = Path(__file__).resolve().parents[1]
rows = []


def check(name, got, want, tol=0.006):
    if want == want:
        rows.append((name, got, want, "성공" if abs(got - want) <= tol else "불일치"))


rd = lambda f: pd.read_csv(T / f)
p = rd("predictions/price.csv.gz")
f14 = rd("results/final14.csv")
for r in f14.itertuples():
    z = p[(p.target == r.target) & (p["item"] == r.item)].dropna(subset=["ape_r12", "ape_r13", "ape_r14"])
    for m in ("r12", "r13", "r14"):
        check(f"최종 {r.target} {r.item} {m}", z[f"ape_{m}"].mean(), getattr(r, m))
t = rd("predictions/transfer_errors.csv.gz")
h = rd("results/h1_14.csv")
for r in h[(h["모델"].isin(["tree|함께", "tree|해외만", "tree|해외 먼저", "tree|비슷한 나라"])) & (h["견줌"] == "tree|한국만")].itertuples():
    z = t[t.h == r.h].dropna(subset=["tree|한국만", r.모델])
    check(f"전이 {r.h}달 {r.모델}", z[r.모델].mean(), r.cand)
    check(f"전이 {r.h}달 한국만", z["tree|한국만"].mean(), r.ref)
l = rd("predictions/long_errors.csv.gz")
k = rd("results/long14_h.csv")
for r in k[k["대상"] == "63개 가격"].itertuples():
    z = l[l.h == r[1]]
    for m in ("한국만", "해외만", "함께"):
        check(f"장기 {r[1]}달 {m}", z[m].mean(), getattr(r, m))
a = rd("predictions/annual_errors.csv.gz")
g = rd("results/annual14.csv")
for r in g[g["종류"] == "월별"].itertuples():
    z = a[(a["품목"] == r.품목) & (a.yr >= int(r.기간[:4]))]
    if r.함께 == r.함께:
        z = z.dropna(subset=["함께"])
        check(f"연간 {r.품목} {r.기간} 함께", z["함께"].mean(), r.함께)
    check(f"연간 {r.품목} {r.기간} 12차", z["12차"].mean(), r[5])
prev, n = "0" * 64, 0
for x in (T / "live/r14_forecasts.jsonl").read_text(encoding="utf8").splitlines():
    r = json.loads(x)
    assert r["prev_hash"] == prev, "실전 원장의 사슬이 끊겼습니다"
    prev, n = r["row_hash"], n + 1
rep = (T / "reports/FARMPRICE_R14_COMPREHENSIVE_REPORT.md").read_text(encoding="utf8")
nm = f14[f14.target == "NM"]
KO = {"onion": "양파", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}
for r in nm.itertuples():
    ok = f"{KO[r.item]} {r.r14:.2f}%" in rep
    rows.append((f"보고서 첫 페이지 {KO[r.item]}", r.r14, r.r14, "성공" if ok else "불일치"))
bad = 0
for x in (T / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
    s, f = x.split("  ", 1)
    q = T / f
    bad += not q.exists() or hashlib.sha256(q.read_bytes()).hexdigest() != s
t = pd.DataFrame(rows, columns=["무엇", "다시 계산", "보고값", "판정"])
print(t[t["판정"] != "성공"].to_string() if (t["판정"] != "성공").any() else "불일치 없음")
print(f"숫자 {len(t)}개 가운데 성공 {(t['판정'] == '성공').sum()}개, 해시가 다른 파일 {bad}개, 실전 원장 {n}줄 사슬 이상 없음")
raise SystemExit(int((t["판정"] != "성공").any() or bad > 0))
'''
ape = lambda p, y: (np.abs(np.expm1(p - y)) * 100).round(4)


def predictions(out: Path) -> None:
    out.mkdir()
    P = []
    for f in sorted(OUT.glob("final14_*.parquet")):
        d = pd.read_parquet(f)
        d["item"], d["goal"] = d["item"].astype(str), d.goal.astype(str)
        d = d[d["item"].isin(SIX) & d.actual.notna() & d.goal.between(*C)]
        z = pd.DataFrame({"target": f.stem.split("_")[1], "item": d["item"], "date": pd.to_datetime(d.date).dt.date, "goal": d.goal, "pick": d.pick14.astype(str)})
        for c in ("now", "r12", "r13", "r14"):
            z[f"won_{c}"], z[f"ape_{c}"] = np.exp(d[c]).round(1), ape(d[c], d.actual)
        z.loc[(z["item"] == "pork") & (z["date"] >= datetime.date(2019, 7, 1)) & (z["date"] < datetime.date(2021, 11, 1)), "won_now"] = np.nan  # 협회 값 구간은 원값을 싣지 않는다
        z["won_actual"] = np.exp(d.actual).round(1)
        P.append(z)
    pd.concat(P).to_csv(out / "price.csv.gz", index=False)
    R = []
    for h in (1, 3, 6, 12):
        d = pd.read_parquet(OUT / f"tr_{h}.parquet")                          # 정답과 마지막 가격이 이미 붙어 있다
        cs = [c[2:] for c in d if c.startswith("P|")]
        d = d[d.goal.astype(str).between(*C) & d.actual.notna()]
        R.append(pd.DataFrame({"h": h, "item": d["item"].astype(str), "goal": d.goal.astype(str)} | {c: ape(d[f"P|{c}"], d.actual) for c in cs}))
    pd.concat(R).to_csv(out / "transfer_errors.csv.gz", index=False)
    from common14 import month_of
    L = pd.concat([pd.read_parquet(OUT / f"long_{h}.parquet") for h in range(1, 14)])
    L["goal"] = (month_of(L.t) + L.h).astype(str)
    v = L[L.goal.between(*C) & L.y.notna()].dropna(subset=["tree|한국만", "tree|해외만", "tree|함께"])
    pd.DataFrame({"h": v.h, "item": v["item"].astype(str), "goal": v.goal} | {k: ape(v[f"tree|{k}"], v.y) for k in ("한국만", "해외만", "함께")}).to_csv(out / "long_errors.csv.gz", index=False)
    from common14 import KO
    a = pd.read_parquet(OUT / "annual14_pred.parquet")
    a = a[a.actual.notna() & (a.yr >= 2020)]
    pd.DataFrame({"품목": a["item"].map(lambda i: KO.get(i, i)).replace({"bulb": "통마늘"}), "month": a.month.astype(str), "yr": a.yr, "12차": ape(a.oper, a.actual), "13차": ape(a.r13, a.actual), "함께": ape(a["함께"], a.actual)}).to_csv(out / "annual_errors.csv.gz", index=False)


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
    pack(a.reports / "FARMPRICE_R14_CHARTS.zip", a.reports, sorted((a.reports / "charts").glob("*")))
    with tempfile.TemporaryDirectory() as td:
        top = Path(td) / NAME
        shutil.copytree(a.reports, top / "reports", ignore=shutil.ignore_patterns("*.zip"))
        for d in ("results", "events", "live", "logs", "reproduction", "audit"):
            (top / d).mkdir()
        for f in sorted(OUT.glob("*.csv")):
            shutil.copy(f, top / "results" / f.name)
        shutil.copy(HERE / "frozen14.json", top / "results")
        e = pd.read_parquet(OUT / "events14.parquet")
        e.to_csv(top / "events/events14.csv", index=False)
        shutil.copy(OUT / "live/forecasts.jsonl", top / "live/r14_forecasts.jsonl")
        for n in ("r10_forecasts.jsonl", "r12_forecasts.jsonl", "r13_forecasts.jsonl", "scores13.jsonl"):
            shutil.copy(LIVE / n, top / "live" / n)
        for f in sorted((OUT / "log").glob("*")):
            if f.is_file() and f.stat().st_size < 2e6:
                shutil.copy(f, top / "logs" / f.name)
        for f in sorted((OUT / "audit").rglob("*.py")):
            q = top / "audit" / f.relative_to(OUT / "audit")
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, q)
        predictions(top / "predictions")
        tar = subprocess.run(["git", "archive", "HEAD", "src", "tests", "scripts", "docs/research/round14", "pyproject.toml", "README.md", "AGENTS.md"], cwd=ROOT, capture_output=True, check=True).stdout
        tarfile.open(fileobj=io.BytesIO(tar)).extractall(top / "source", filter="data")
        rep = top / "reproduction"
        (rep / "recompute.py").write_text(CHECK, encoding="utf8")
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        frz = subprocess.run(["uv", "pip", "freeze", "--python", sys.executable], capture_output=True, text=True).stdout
        (rep / "environment.txt").write_text(f"python {sys.version.split()[0]}\ncommit {head}\n\n{frz}", encoding="utf8")
        (rep / "MISSING_DATA.md").write_text("# 싣지 않은 자료\n\n| 자료 | 까닭 | 얻는 곳 |\n|---|---|---|\n" + "".join(f"| {x} | {y} | {z} |\n" for x, y, z in MISSING), encoding="utf8")
        (rep / "README.md").write_text("""# 다시 하는 방법

1. `python reproduction/recompute.py`: 이 묶음만으로 최종 성적, 전이 학습, 장기, 연간의 오차와 원장 사슬, 파일 해시를 확인합니다. pandas만 있으면 됩니다.
2. `cd source && python -m pytest tests/test_research_r14.py`: 원장과 화면의 약속을 확인합니다. 원자료가 필요 없습니다.
3. 처음부터 다시 하려면 `MISSING_DATA.md`의 자료를 받아 `raw/` 아래에 두고 다음 순서로 돌립니다. 앞 차수의 결과(12·13차 예측)가 먼저 있어야 합니다.

```
global14.py → atlas14.py → table14.py → transfer14.py → lead14.py
→ events14.py → memory14.py → fail14.py → final14.py → pear14.py → expert14.py
→ risk14.py → prob14.py → long14.py table, fit, score → struct14.py → world14.py → biz14.py → extra14.py
→ decide14.py → dash14.py, charts14.py, write14.py
```

각 파일의 앞머리에 인자와 산출물이 적혀 있습니다. 설정은 채점 전에 커밋한 `results/frozen14.json`을 그대로 씁니다.
""", encoding="utf8")
        (top / "README.md").write_text(f"""# FARMPRICE R14 묶음

먼저 `reports/FARMPRICE_R14_EXECUTIVE_SUMMARY.md`, 다음으로 `reports/FARMPRICE_R14_COMPREHENSIVE_REPORT.md`를 읽으세요.

| 폴더 | 내용 |
|---|---|
| reports | 보고서, 엑셀, 그림, 화면 세 가지 |
| results | 모든 실험의 결과 표. `experiments14.csv`가 실험 기록 |
| events | 시장 사건 데이터베이스 |
| predictions | 개별 예측과 오차(2022-01~2026-11) |
| live | 14차 원장, 앞 차수 원장과 채점의 사본 |
| logs, audit | 실행 기록, 독립 감사가 쓴 코드 |
| source | 코드와 시험(커밋 {head[:7]}). 14차는 `scripts/research/r14` |
| reproduction | 다시 계산, 환경, 뺀 자료 |
""", encoding="utf8")
        files = sorted(f for f in top.rglob("*") if f.is_file())
        (top / "SHA256SUMS.txt").write_text("\n".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(top)}" for f in files) + "\n", encoding="utf8")
        files.append(top / "SHA256SUMS.txt")
        pack(a.reports / f"{NAME}.zip", Path(td), files)
        if a.parts:                                                          # 드라이브 커넥터의 크기 한도 때문에 저마다 열리는 ZIP으로 나눈다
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
