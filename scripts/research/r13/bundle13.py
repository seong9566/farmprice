"""13차 그림 ZIP과 전체 묶음 ZIP: 보고서, 결과 표, 개별 예측, 실전 원장, 실행 기록, 코드, 다시 계산하는 스크립트, 뺀 자료의 까닭, 해시.

    python scripts/research/r13/bundle13.py --reports <보고서 폴더>     # 커밋한 뒤에 돌린다(코드는 HEAD에서 뽑는다)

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
from common13 import B, KO, OUT, SIX
from learnscore13 import feedback, goal

HERE = Path(__file__).resolve().parent
ROOT, NAME = HERE.parents[2], "FARMPRICE_R13_REPORT_BUNDLE"
MISSING = [
    ("돼지 도축·재고의 원값", "한국육류유통수출협회. 재배포 조건을 확인하지 못함. 오차만 실음", "협회 누리집의 통계 화면"),
    ("돼지 가격 2019-07~2021-10에 낸 예측의 가격", "같은 협회 값에서 온 구간. 오차만 실음", "위와 같음"),
    ("가락시장 반입의 일별 물량", "재배포를 허락한 문구를 찾지 못함. 오차만 실음", "공공데이터포털 활용신청"),
    ("돼지 부위별 도매가 원값", "축산물품질평가원 다봄. 재배포 허락을 받지 않음. 오차와 합친 비용만 실음", "허락을 받은 뒤 사용"),
    ("농촌경제연구원 월보 원문", "저작물", "aglook.krei.re.kr"),
    ("도매가 원자료, 1~12차 모델과 예측", "크기 때문에 뺌. 앞 차수 묶음과 드라이브의 원자료 폴더에 있음", "공공데이터포털"),
]
CHECK = '''"""묶음 안의 파일만으로 주요 숫자를 다시 계산해 결과 표와 견준다.  python reproduction/recompute.py  (pandas만 필요)"""
import hashlib
import json
from pathlib import Path

import pandas as pd

T = Path(__file__).resolve().parents[1]
rows = []


def check(name, got, want, tol=0.005):
    if want != want:      # 빠진 날이 있어 보고서에 싣지 않은 칸
        return
    rows.append((name, got, want, "성공" if abs(got - want) <= tol else "불일치"))


rd = lambda f: pd.read_csv(T / f)
p = rd("predictions/price.csv.gz")
for r in rd("results/final13.csv").itertuples():
    z = p[(p.target == r.target) & (p["item"] == r.item) & (p.goal >= "2022-01") & (p.goal <= "2026-11")]
    z = z[z.ape_r13.notna() & z.ape_r12.notna()]
    for m in ("r13", "r12", "now"):
        check(f"가격 {r.target} {r.item} {m}", z[f"ape_{m}"].mean(), getattr(r, m))
l = pd.concat([pd.read_csv(f) for f in sorted((T / "predictions").glob("learning_errors_*.csv.gz"))])
for r in rd("results/learn13.csv").itertuples():
    if r.period == "B":
        z = l[(l.model == r.model) & (l.target == r.target) & (l.six | (r.group == "63개 줄"))]
        check(f"배우기 {r.model} {r.target} {r.group} {r.policy}", z[r.policy].mean(), r.cand)
k = rd("predictions/alarms.csv.gz")
for r in rd("results/spike13_bench.csv").itertuples():
    if r.rule == "13차 모델":
        z = k[(k.h == r.h) & (k.six | (r.group == "63개 줄"))]
        z = z[z[f"a{r.aim}_{r.event}"] == 1]
        check(f"경보 날 수 {r.h} {r.event} {r.group} {r.aim}", len(z), r.alarm_days)
        check(f"경보 정밀도 {r.h} {r.event} {r.group} {r.aim}", z[r.event].mean() * 100, r.day_precision)
w = rd("predictions/purchase_week.csv.gz")
for r in rd("results/purchase13.csv").itertuples():
    check(f"구매 {r.way}", w[w.way == r.way].saving_pct.sum(), r.saving_pct)
a = rd("predictions/annual_errors.csv.gz")
for r in rd("results/annual13.csv").itertuples():
    y0, y1 = r.period.split("~")
    z = a[(a["item"] == r.item) & (a.yr >= int(y0)) & (a.yr <= int(y1))] if r.item in set(a["item"]) else a.iloc[:0]
    if len(z):
        check(f"연간 {r.item} {r.period}", z.ape_r13.mean(), r.cand)
prev = "0" * 64
for x in (T / "live/forecasts.jsonl").read_text(encoding="utf8").splitlines():
    r = json.loads(x)
    assert r["prev_hash"] == prev, "실전 원장의 사슬이 끊겼습니다"
    prev = r["row_hash"]
bad = 0
for x in (T / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
    s, f = x.split("  ", 1)
    q = T / f
    bad += not q.exists() or hashlib.sha256(q.read_bytes()).hexdigest() != s
t = pd.DataFrame(rows, columns=["무엇", "다시 계산", "보고값", "판정"])
print(t[t["판정"] != "성공"].to_string() if (t["판정"] != "성공").any() else "불일치 없음")
print(f"숫자 {len(t)}개 가운데 성공 {(t['판정'] == '성공').sum()}개, 해시가 다른 파일 {bad}개, 실전 원장 사슬 이상 없음")
raise SystemExit(int((t["판정"] != "성공").any() or bad > 0))
'''


def predictions(out: Path) -> None:
    out.mkdir()
    ape = lambda p, y: (np.abs(np.expm1(p - y)) * 100).round(3)
    P = []
    for f in sorted(OUT.glob("final_*.parquet")):
        d = pd.read_parquet(f)
        d = d[d["item"].isin(SIX)]
        z = pd.DataFrame({"target": f.stem.removeprefix("final_"), "item": d["item"], "date": pd.to_datetime(d.date).dt.date, "goal": d.goal.astype(str), "pick": d.pick, "won_now": np.exp(d.now).round(1), "won_r12": np.exp(d.r12).round(1), "won_r13": np.exp(d.r13).round(1), "won_actual": np.exp(d.actual).round(1)})
        for c in ("now", "r12", "r13", "S", "avgS", "Sfb"):
            z[f"ape_{c}"] = ape(d[c], d.actual)
        day = pd.to_datetime(d.date)
        hide = (d["item"] == "pork") & (day.between("2019-07-01", "2021-10-31") | d.goal.astype(str).between("2019-07", "2021-10"))      # 협회 값에서 온 구간
        z.loc[hide, [c for c in z if c.startswith("won_")]] = np.nan
        P.append(z)
    pd.concat(P).to_csv(out / "price.csv.gz", index=False)
    for f in sorted(OUT.glob("learn_*_*.parquet")):
        d = pd.read_parquet(f)
        t = f.stem.split("_")[2]
        d["goal"] = goal(d, t)
        d["해마다 + 실패 되먹임"] = feedback(d, "해마다")
        if "날마다" in d:
            d["날마다 + 실패 되먹임"] = feedback(d, "날마다")
        d = d[d.y.notna() & d.goal.between(*B)]
        pol = [c for c in d if any(k in c for k in ("마다", "최근", "반감기", "멈춤"))]
        pd.DataFrame({"model": f.stem.split("_")[1], "target": t, "key": d.key, "six": d.key.isin(SIX), "date": pd.to_datetime(d.date).dt.date} | {c: ape(d[c], d.y) for c in pol}).to_csv(out / f"learning_errors_{t}_{f.stem.split('_')[1]}.csv.gz", index=False)
    k = pd.concat([pd.read_parquet(OUT / f"spike_{h}.parquet") for h in (7, 14, 30)])
    k = k[k.date >= "2021-11-01"]
    k = k[["h", "key", "date", *(f"{a}{e}" for e in ("in_up", "in_dn") for a in ("", "p_", "sea_", "a50_", "a70_"))]].assign(six=k.key.isin(SIX), date=pd.to_datetime(k.date).dt.date)
    k.round(4).to_csv(out / "alarms.csv.gz", index=False)
    for t in ("NM", "D30"):
        o = pd.read_parquet(OUT / f"failure13_{t}.parquet").drop(columns="res")
        o.to_csv(out / f"failure_{t}.csv.gz", index=False, float_format="%.3f")
    e = pd.read_parquet(OUT / "expert_pred_head_NM.parquet")
    e.assign(ape=ape(e.pred, e.actual), date=pd.to_datetime(e.date).dt.date)[["target", "item", "date", "goal", "state", "method", "ape"]].to_csv(out / "expert_errors.csv.gz", index=False)
    a = pd.read_parquet(OUT / "annual13_pred.parquet")
    q = a[["item", "cut", "month", "yr"]].copy()
    for c in ("oper", "pool", "r13"):
        q[f"ape_{c}"] = ape(a[c], a.actual)
    q["item"] = q["item"].replace({**KO, "bulb": "통마늘"})
    q.to_csv(out / "annual_errors.csv.gz", index=False)
    c = pd.read_parquet(OUT / "cut13_pred.parquet")
    c.assign(date=pd.to_datetime(c.date).dt.date, ape_c10=ape(c.c10, c.actual), ape_r13=ape(c.r13, c.actual))[["part", "date", "target", "goal", "view", "ape_c10", "ape_r13"]].to_csv(out / "pork_part_errors.csv.gz", index=False)
    g = pd.read_parquet(OUT / "agent13_price.parquet")
    g.assign(ape_sim=ape(g.sim, g.actual), ape_r12=ape(g.A, g.actual))[["item", "way", "origin", "k", "goal", "ape_sim", "ape_r12"]].to_csv(out / "virtual_market_errors.csv.gz", index=False)
    w = pd.read_parquet(OUT / "purchase13_week.parquet")
    base = w[w.way == "주 1회 고정"].set_index("date").cost                                              # 도매가 수준이 드러나지 않게 아낀 몫(전체 비용의 %)만 싣는다
    w["saving_pct"] = (w.date.map(base) - w.cost) / base.sum() * 100
    w[["date", "way", "saving_pct", "waste_kg", "buy_kg", "short_kg"]].to_csv(out / "purchase_week.csv.gz", index=False, float_format="%.5f")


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
    ap.add_argument("--parts", type=Path)
    a = ap.parse_args()
    pack(a.reports / "FARMPRICE_R13_CHARTS.zip", a.reports, sorted((a.reports / "charts").glob("*")))
    with tempfile.TemporaryDirectory() as td:
        top = Path(td) / NAME
        shutil.copytree(a.reports, top / "reports", ignore=shutil.ignore_patterns("*.zip"))
        for d in ("results", "results/before_fix", "live", "logs", "reproduction"):
            (top / d).mkdir()
        for f in sorted(OUT.glob("*.csv")):
            if not f.stem.startswith("calib_"):
                old = f.stem.endswith(("_v0", "_before_audit"))
                shutil.copy(f, top / ("results/before_fix" if old else "results") / f.name)
        shutil.copy(HERE / "frozen13.json", top / "results")
        shutil.copy(OUT / "live/forecasts.jsonl", top / "live")
        shutil.copy("/mnt/project-files/data/processed/live-daily/scores13.jsonl", top / "live")
        for f in sorted([*OUT.glob("log/*.log"), *OUT.glob("calib_*.csv")]):
            shutil.copy(f, top / "logs" / f.name)
        for f in sorted((OUT / "audit").rglob("*")):
            if f.suffix in (".md", ".py") and f.name != "body.md":
                (top / "audit" / f.parent.relative_to(OUT / "audit")).mkdir(parents=True, exist_ok=True)
                shutil.copy(f, top / "audit" / f.relative_to(OUT / "audit"))
        predictions(top / "predictions")
        tar = subprocess.run(["git", "archive", "HEAD", "src", "tests", "scripts", "docs/research/round13", "pyproject.toml", "README.md", "AGENTS.md"], cwd=ROOT, capture_output=True, check=True).stdout
        tarfile.open(fileobj=io.BytesIO(tar)).extractall(top / "source", filter="data")
        rep = top / "reproduction"
        (rep / "recompute.py").write_text(CHECK, encoding="utf8")
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        (rep / "environment.txt").write_text(f"python {sys.version.split()[0]}\ncommit {head}\n\n" + subprocess.run([sys.executable, "-m", "pip", "freeze", "--exclude-editable"], capture_output=True, text=True).stdout, encoding="utf8")
        (rep / "MISSING_DATA.md").write_text("# 싣지 않은 자료\n\n| 자료 | 까닭 | 얻는 곳 |\n|---|---|---|\n" + "".join(f"| {x} | {y} | {z} |\n" for x, y, z in MISSING), encoding="utf8")
        (top / "README.md").write_text(f"""# FARMPRICE R13 묶음

먼저 `reports/FARMPRICE_R13_EXECUTIVE_SUMMARY.md`, 다음으로 `reports/FARMPRICE_R13_COMPREHENSIVE_REPORT.md`를 읽으세요.

| 폴더 | 내용 |
|---|---|
| reports | 보고서, 엑셀, 그림, 다시보기 화면 |
| results | 모든 실험의 결과 표(CSV). `before_fix`는 독립 검증과 오류 수정 전의 값 |
| predictions | 개별 예측과 실제값, 또는 오차(정답 2022-01~2026-11) |
| live | 실전 예측 원장과 채점(뒤에 고칠 수 없게 해시로 이음) |
| logs | 실행 기록과 가상 시장 맞추기 기록 |
| audit | 독립 감사 셋의 원문(고치기 전 보고서 기준)과 스크립트 |
| source | 코드와 시험(커밋 {head[:7]}). 13차는 `scripts/research/r13` |
| reproduction | 다시 계산, 환경, 뺀 자료 |

## 다시 확인하기

1. `python reproduction/recompute.py`: 이 묶음만으로 주요 오차, 경보 정밀도, 파일 해시, 실전 원장을 확인합니다. pandas만 있으면 됩니다.
2. `cd source && pip install -e . numba pytest && python -m pytest tests/test_research_r13.py`: 채점 규칙, 가상 시장 이어 돌리기의 시험입니다. 원자료가 필요 없습니다.
3. 처음부터 다시 하려면 원자료가 필요합니다. 실행 순서는 `source/docs/research/round13/RESEARCH_STATE.md`에 있습니다.
""", encoding="utf8")
        files = sorted(f for f in top.rglob("*") if f.is_file())
        (top / "SHA256SUMS.txt").write_text("\n".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(top)}" for f in files) + "\n", encoding="utf8")
        files.append(top / "SHA256SUMS.txt")
        pack(a.reports / f"{NAME}.zip", Path(td), files)
        if a.parts:                                                                       # 드라이브 커넥터의 파일 크기 한도 때문에 저마다 열리는 ZIP으로 나눈다
            bins = []
            for f in sorted(files, key=lambda f: -f.stat().st_size):
                b = next((b for b in bins if sum(q.stat().st_size for q in b) + f.stat().st_size < 7e6), None)
                bins.append([f]) if b is None else b.append(f)
            for i, b in enumerate(bins, 1):
                pack(a.parts / f"{NAME}_part{i}of{len(bins)}.zip", Path(td), sorted(b))


if __name__ == "__main__":
    main()
