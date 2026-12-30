"""12차 그림 ZIP과 전체 묶음 ZIP: 보고서, 결과 표, 개별 예측, 실전 원장, 실행 기록, 코드, 다시 계산하는 스크립트, 뺀 자료의 까닭, 해시.

    python scripts/research/r12/bundle12.py --reports <보고서 폴더>     # 커밋한 뒤에 돌린다(코드는 HEAD에서 뽑는다)

협회 값에서 온 돼지 가격 구간(2019-07~2021-10)과 가락 반입·재고의 원값은 싣지 않고 오차만 싣는다.
"""

from __future__ import annotations

import argparse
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
from common12 import HERE, OUT, SIX
from score12 import views

ROOT, NAME = HERE.parents[2], "FARMPRICE_R12_REPORT_BUNDLE"
MISSING = [
    ("돼지 도축·재고의 원값", "한국육류유통수출협회. 재배포 조건을 확인하지 못함. 오차만 실음", "협회 누리집의 통계 화면"),
    ("돼지 가격 2019-07~2021-10에 낸 예측의 가격", "같은 협회 값에서 온 구간. 오차만 실음", "위와 같음"),
    ("가락시장 반입의 일별 물량", "재배포를 허락한 문구를 찾지 못함. 오차만 실음", "공공데이터포털 활용신청"),
    ("돼지 부위별 도매가 원값", "축산물품질평가원 다봄. 12차에서는 쓰지 않음", "허락을 받은 뒤 사용"),
    ("농촌경제연구원 월보 원문", "저작물", "aglook.krei.re.kr"),
    ("도매가 원자료, 1~11차 모델과 예측", "크기 때문에 뺌. 앞 차수 묶음과 드라이브의 원자료 폴더에 있음", "공공데이터포털"),
    ("언어 모델과 TabPFN의 가중치", "크기 때문에 뺌", "Hugging Face의 각 모델 페이지"),
]
CHECK = '''"""묶음 안의 파일만으로 주요 숫자를 다시 계산해 결과 표와 견준다.  python reproduction/recompute.py  (pandas만 필요)"""
import hashlib
import json
from pathlib import Path

import pandas as pd

T = Path(__file__).resolve().parents[1]
rows = []


def check(name, got, want, tol=0.005):
    rows.append((name, got, want, "성공" if abs(got - want) <= tol else "불일치"))


p = pd.read_csv(T / "predictions/price.csv.gz")
day = p[p.name.str[0].isin(["D", "A"])]
V = {"모든 거래일": day, "23일 9시": p[p.v22 == 1], "말일": p[p.vend == 1]}
for r in pd.read_csv(T / "results/head12_metrics.csv").itertuples():
    z = V[r.view]
    z = z[(z["item"] == r.item) & (z.name == r.target)]
    if "ape_" + r.model in z and z["ape_" + r.model].notna().any():
        check(f"{r.view} {r.item} {r.target} {r.model}", z["ape_" + r.model].mean(), r.mape)
k = pd.read_csv(T / "predictions/risk.csv.gz")
for r in pd.read_csv(T / "results/risk12.csv").itertuples():
    if r.group == "63개 줄":
        z = k[(k.h == r.h) & (k.side == r.side)]
        w, n1 = z.p12.rank(), z.hit.sum()
        check(f"위험 {r.h}일 {r.side} AUC", (w[z.hit == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(z) - n1)), r.p12_auc, 0.002)
prev = "0" * 64
for l in (T / "live/forecasts.jsonl").read_text(encoding="utf8").splitlines():
    r = json.loads(l)
    assert r["prev_hash"] == prev, "실전 원장의 사슬이 끊겼습니다"
    prev = r["row_hash"]
bad = 0
for l in (T / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
    s, f = l.split("  ", 1)
    q = T / f
    bad += not q.exists() or hashlib.sha256(q.read_bytes()).hexdigest() != s
t = pd.DataFrame(rows, columns=["무엇", "다시 계산", "보고값", "판정"])
print(t[t["판정"] != "성공"].to_string() if (t["판정"] != "성공").any() else "불일치 없음")
print(f"숫자 {len(t)}개 가운데 성공 {(t['판정'] == '성공').sum()}개, 해시가 다른 파일 {bad}개, 실전 원장 사슬 이상 없음")
raise SystemExit(int((t["판정"] != "성공").any() or bad > 0))
'''


def predictions(out: Path) -> None:
    out.mkdir()
    d = pd.read_parquet(OUT / "main12_final.parquet")
    d = d[(d.period == "head") & d["item"].isin(SIX)].reset_index(drop=True)
    v = views(d)
    z = pd.DataFrame({"item": d["item"], "name": d.name, "date": pd.to_datetime(d.date).dt.date, "goal": d.goal, "v22": d.index.isin(v["23일 9시"].index).astype(int), "vend": d.index.isin(v["말일"].index).astype(int), "actual_won": np.exp(d.actual).round(1)})
    for c in ("now", "base", "A", "path12", "tab12", "liv12", "liv12_plain", "r2", "C11", "mix12", "mix12_nob", "r12"):
        if c in ("A", "r12"):
            z[f"won_{c}"] = np.exp(d[c]).round(1)
        z[f"ape_{c}"] = (np.abs(np.expm1(d[c] - d.actual)) * 100).round(3)
    day = pd.to_datetime(d.date)
    hide = (d["item"] == "pork") & ((day.between("2019-07-01", "2021-10-31")) | d.goal.between("2019-07", "2021-10"))
    z.loc[hide, [c for c in z if c.startswith("won_") or c == "actual_won"]] = np.nan
    z.to_csv(out / "price.csv.gz", index=False)
    k = pd.concat([pd.read_parquet(OUT / f"risk_{h}_{s}.parquet").reindex(columns=["key", "date", "h", "side", "hit", "p10", "p12", "alarm", "goal"]).dropna(subset=["hit", "p12"]).query("goal >= '2022-01' and goal <= '2026-11'").drop(columns="goal") for h in (7, 14, 30) for s in ("up", "dn")])
    k.assign(date=pd.to_datetime(k.date).dt.date, hit=k.hit.astype(int), alarm=k.alarm.astype(int), p10=k.p10.round(4), p12=k.p12.round(5)).to_csv(out / "risk.csv.gz", index=False)
    b = pd.read_parquet(OUT / "behav_ship.parquet")
    b = b[pd.to_datetime(b.date) >= "2022-01-01"]
    q = b[["actor", "key", "date", "h"]].copy()
    for c in ("last", "avg", "ly", "norm", "qty12", "beh12"):
        q[f"ape_{c}"] = (np.abs(np.expm1(b[c] - b.y)) * 100).round(2)
    q.to_csv(out / "behaviour_errors.csv.gz", index=False)
    a = pd.read_parquet(OUT / "annual12_pred.parquet")
    q = a[["item", "cut", "month", "h"]].copy()
    for c in ("oper", "pool", "last", "normal", "last_year", "avg4"):
        q[f"ape_{c}"] = (np.abs(np.expm1(a[c] - a.actual)) * 100).round(3)
    q.to_csv(out / "annual_errors.csv.gz", index=False)
    e = pd.read_parquet(OUT / "expand12_pred.parquet")
    e = e[pd.to_datetime(e.date) >= "2022-01-01"]
    q = e[["key", "date", "target"]].copy()
    q["actual_won"] = np.exp(e.y).round(0)
    for c in ("now", "season", "lgb"):
        q[f"ape_{c}"] = (np.abs(np.expm1(e[c] - e.y)) * 100).round(2)
    q.assign(date=pd.to_datetime(q.date).dt.date).to_csv(out / "new_series.csv.gz", index=False)


def pack(z: Path, base: Path, files: list[Path]) -> None:
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as q:
        for f in files:
            q.write(f, f.relative_to(base))
    with zipfile.ZipFile(z) as q:
        assert q.testzip() is None
    print(z, round(z.stat().st_size / 1e6, 1), "MB", len(files), "개")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, required=True)
    a = ap.parse_args()
    pack(a.reports / "FARMPRICE_R12_CHARTS.zip", a.reports, sorted((a.reports / "charts").glob("*")))
    with tempfile.TemporaryDirectory() as td:
        top = Path(td) / NAME
        shutil.copytree(a.reports, top / "reports", ignore=shutil.ignore_patterns("*.zip"))
        for d in ("results", "results/before_fix", "live", "logs", "reproduction"):
            (top / d).mkdir()
        for f in sorted([*OUT.glob("*.csv"), OUT / "expand12_count.json"]):
            old = f.stem.endswith(("_v0", "_v1"))
            if not f.stem.startswith("calib_"):
                shutil.copy(f, top / ("results/before_fix" if old else "results") / f.name)
        for f in (OUT / "v0").glob("*.csv"):
            shutil.copy(f, top / "results/before_fix" / f"score_{f.name}")
        for f in (OUT / "live").glob("*.jsonl"):
            shutil.copy(f, top / "live" / f.name)
        for f in OUT.glob("*.log"):
            shutil.copy(f, top / "logs" / f.name)
        for f in OUT.glob("calib_*.csv"):
            shutil.copy(f, top / "logs" / f.name)
        predictions(top / "predictions")
        tar = subprocess.run(["git", "archive", "HEAD", "src", "tests", "scripts", "docs/research/round12", "pyproject.toml", "README.md", "AGENTS.md"], cwd=ROOT, capture_output=True, check=True).stdout
        tarfile.open(fileobj=io.BytesIO(tar)).extractall(top / "source", filter="data")
        rep = top / "reproduction"
        (rep / "recompute.py").write_text(CHECK, encoding="utf8")
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        (rep / "environment.txt").write_text(f"python {sys.version.split()[0]}\ncommit {head}\n\n" + subprocess.run([sys.executable, "-m", "pip", "freeze", "--exclude-editable"], capture_output=True, text=True).stdout, encoding="utf8")
        (rep / "MISSING_DATA.md").write_text("# 싣지 않은 자료\n\n| 자료 | 까닭 | 얻는 곳 |\n|---|---|---|\n" + "".join(f"| {x} | {y} | {z} |\n" for x, y, z in MISSING), encoding="utf8")
        (top / "README.md").write_text(f"""# FARMPRICE R12 묶음

먼저 `reports/FARMPRICE_R12_EXECUTIVE_SUMMARY.md`, 다음으로 `reports/FARMPRICE_R12_COMPREHENSIVE_REPORT.md`를 읽으세요.

| 폴더 | 내용 |
|---|---|
| reports | 보고서, 엑셀, 그림, 가상 거래소 화면 |
| results | 모든 실험의 결과 표(CSV). `before_fix`는 독립 검증과 오류 수정 전의 값 |
| predictions | 개별 예측과 실제값, 또는 오차(정답 2022-01~2026-11) |
| live | 실전 예측 원장과 채점(뒤에 고칠 수 없게 해시로 이음) |
| logs | 실행 기록과 가상 거래소 맞추기 기록 |
| source | 코드와 시험(커밋 {head[:7]}). 12차는 `scripts/research/r12` |
| reproduction | 다시 계산, 환경, 뺀 자료 |

## 다시 확인하기

1. `python reproduction/recompute.py`: 이 묶음만으로 주요 오차, 위험 AUC, 파일 해시, 실전 원장을 확인합니다. pandas만 있으면 됩니다.
2. `cd source && pip install -e . numba pytest && python -m pytest tests/test_research_r12.py`: 가상 거래소의 장부와 실전 원장의 시험입니다. 원자료가 필요 없습니다.
3. 처음부터 다시 하려면 원자료가 필요합니다. 실행 순서는 `source/docs/research/round12/RESEARCH_STATE.md`에 있습니다.
""", encoding="utf8")
        files = sorted(f for f in top.rglob("*") if f.is_file())
        (top / "SHA256SUMS.txt").write_text("\n".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(top)}" for f in files) + "\n", encoding="utf8")
        pack(a.reports / f"{NAME}.zip", Path(td), [*files, top / "SHA256SUMS.txt"])


if __name__ == "__main__":
    main()
