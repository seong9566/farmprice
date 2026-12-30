"""9차 결과를 외부 검토용 묶음(ZIP)으로 만든다.

    python scripts/research/r9/bundle9.py --work out/r9 --r8 out/r8 --to <둘 폴더>

싣지 않는 것: 농업관측 월보 원문과 정리한 숫자, 가락시장 일별 물량(정산정보), 협회 일별 값과 그 값이 든 줄, 부분육 도매가(지수로만). 다시 받는 법은 data/missing_data_report.csv.
묶음 안의 reproduction/recompute.py가 개별 예측 줄에서 주요 숫자를 다시 계산해 결과 표와 견준다.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
from bundle8 import KMTA
from score9 import MON, NAME, PERIOD, SPAN

ROOT = HERE.parents[2]
DOCS, TOP, LIMIT = ROOT / "docs/research/round9", "FARMPRICE_R9_REPORT_BUNDLE", 45_000_000
MISSING = {
    "농업관측 월보 원문·정리한 숫자": "한국농촌경제연구원. 원문 재게시를 피함. aglook.krei.re.kr에서 다시 받아 source/r9/krei9.py로 정리한다. 묶음에는 채점 결과(data/outlook_check.csv)만 있음",
    "가락시장 일별 반입 물량·정산가": "aT 전국 도매시장 정산정보(공공데이터포털 15141809, 활용신청 필요). 포털 표기는 이용허락범위 제한 없음이지만 재배포를 허락한 문구를 찾지 못해 뺌. 물량 예측은 실제값에 대한 비율로만 실음(data/arrive_ratio.csv.gz)",
    "마늘·양파 산지공판장 정산": "aT 산지공판장 정산정보(공공데이터포털 15156054, 활용신청 필요). 같은 까닭으로 뺌",
    "협회(kmta) 일별 원값": "재배포 조건 미확인. source/r5/fetch_kmta_daily.py로 다시 받는다. 그 값이 든 날(돼지 2019-07~2021-10 등)의 줄은 빼고, 그 값에서 온 기준 열(평년·지난해)은 비움",
    "부분육 도매가, 다봄 화면 자료": "가격을 싣지 않는 조건. 부위별 예측은 실제값에 대한 비율로만 실음",
    "가격 원본(aT 15156062)": "8차 묶음(FARMPRICE_R8_REPORT_BUNDLE의 data/raw_kamis_wholesale)에 그대로 있음. 크기 때문에 다시 싣지 않음",
    "실전 채점": "정답이 공개된 기록이 0건. source/r9/live9.py score",
    "가게의 실제 매입 단가·납품가": "공개 자료 없음. 경제 효과는 가상 모의",
}
RECOMPUTE = '''"""묶음의 파일만으로 주요 숫자를 다시 계산해 결과 표와 견준다.  python reproduction/recompute.py  (pandas만 필요)"""
from pathlib import Path

import pandas as pd

data = Path(__file__).parent.parent / "data"
ape = lambda p, a: (p / a - 1).abs() * 100
bad, n = {}, 0
p = pd.concat(pd.read_csv(f) for f in sorted(data.glob("pool_predictions_*.csv.gz")))
t = pd.read_csv(data / "head_pool.csv")
t = t[t["view"] == "all"].set_index(["key", "target"])
for (key, target), g in p.groupby(["key", "target"]):
    if (key, target) not in t.index or key in ("pork", "beef"):
        continue
    r = t.loc[(key, target)]
    base = [c for c in ("now", "ma7", "ma30", "normal", "last_year", "season_half", "season_full", "g8", "g8s", "lgbm", "ridge") if g[c].notna().mean() > 0.9]
    q = g.dropna(subset=[*base, "r9"])
    for name, col in (("r9_mape", "r9"), ("best_mape", r.best)):
        v = ape(q[col], q.actual).mean()
        n += 1
        if abs(v - r[name]) > 0.05:
            bad[f"{key}|{target}|{name}"] = (round(v, 3), r[name])
o = pd.read_csv(data / "old_predictions.csv.gz")
t = pd.read_csv(data / "head_old.csv")
for r in t[t["view"].isin(["all", "d23"])].itertuples():
    if r.item == "pork" or r.cand not in ("r9", "r9b"):
        continue
    q = o[(o["item"] == r.item) & (o.target == r.target)]
    q = q[q.on == 23] if r.view == "d23" else q
    v = ape(q[r.cand], q.actual).mean()
    n += 1
    if abs(v - r.r9_mape) > 0.05:
        bad[f"{r.item}|{r.target}|{r.view}|{r.cand}"] = (round(v, 3), r.r9_mape)
print(n, "개 숫자", "일치" if not bad else f"다름 {len(bad)}: {dict(list(bad.items())[:20])}")
raise SystemExit(1 if bad else 0)
'''


def kmta_days(key: pd.Series, date: pd.Series) -> np.ndarray:
    out = np.zeros(len(key), bool)
    for name, spans in KMTA.items():
        for a, b in spans:
            out |= ((key == name) & (date >= a) & (date <= b)).to_numpy()
    return out


def rows(w: Path, r8: Path) -> pd.DataFrame:
    e = pd.read_parquet(w / "pred9.parquet")
    e = e.merge(pd.read_parquet(r8 / "pred8.parquet", columns=["key", "date", "target", "g8", "g8s", "lgbm", "ridge"]), on=["key", "date", "target"], how="left")
    e = e.merge(pd.read_parquet(w / "range9.parquet", columns=["key", "date", "target", "lo80", "hi80"]), on=["key", "date", "target"], how="left")
    end = (e.date + pd.to_timedelta(e.target.map(SPAN).fillna(0), unit="D")).dt.to_period("M")
    ahead = e.target.map(MON).fillna(0).astype(int)
    e["block"] = pd.PeriodIndex.from_ordinals(end.dt.year.to_numpy() * 12 + end.dt.month.to_numpy() - 1 + ahead.to_numpy() - 1970 * 12, freq="M").astype(str)
    lo, hi = PERIOD["head"]
    e = e[(e.block >= lo) & (e.block <= hi) & e.y.notna() & e.r9.notna() & ~kmta_days(e.key, e.date)]
    old = ["ma7", "ma30", "normal", "last_year", "season_half", "season_full"]
    e.loc[e.key.isin(["pork", "beef"]) & (e.date < "2022-12-05"), old] = np.nan
    t = e[["key", "date", "target", "block", "known"]].assign(target=e.target.map(NAME), now=np.exp(e.now).round(1), actual=np.exp(e.now + e.y).round(1))
    for c in (*old, "g8", "g8s", "lgbm", "ridge", "lgbs", "lgbn", "krid", "rid", "r9", "r9w", "r9f", "lo80", "hi80"):
        t[c] = np.exp(e.now + e[c]).round(1)
    return t


def old_rows(w: Path) -> pd.DataFrame:
    t = pd.read_parquet(w / "old9_pred.parquet")
    t = t[~kmta_days(t["item"], pd.to_datetime(t.date))]
    for c in ("actual", "prior", "r9", "r9b", "g8b"):
        t[c] = np.exp(t[c].astype(float)).round(1)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--r8", type=Path, required=True)
    ap.add_argument("--to", type=Path, required=True)
    a = ap.parse_args()
    w, top = a.work, a.to / TOP
    shutil.rmtree(top, ignore_errors=True)
    for name in ("reports", "data/tables", "charts", "live", "audit", "reproduction/source", "reproduction/tests"):
        (top / name).mkdir(parents=True)
    for f in (*DOCS.glob("*.md"), *DOCS.glob("*.xlsx")):
        shutil.copy(f, top / "reports" / f.name)
    shutil.copytree(DOCS / "charts", top / "charts", dirs_exist_ok=True)
    shutil.copytree(DOCS / "charts", top / "reports/charts")
    shutil.copytree(DOCS / "live", top / "live", dirs_exist_ok=True)
    if (DOCS / "audit").exists():
        shutil.copytree(DOCS / "audit", top / "audit", dirs_exist_ok=True)
    for n in range(2, 9):  # 지난 차수의 실전 원본(바꾸지 않음)
        for f in (DOCS.parent / f"round{n}").glob("*/forecasts.jsonl"):
            shutil.copy(f, top / f"live/round{n}_forecasts.jsonl")
    keep = ["dev_*.csv", "head_*.csv", "arrive_scores.csv", "outlook_check.csv", "national_*.csv", "supply_value.csv", "econ9.csv", "fx9.csv", "asym9.csv", "lead9.csv", "drivers.csv", "item_*.csv", "definition9.csv", "fair9.csv", "trend9.csv", "auction_lag9.csv", "cuts9_pooled.csv", "city_choice9.csv", "choice9.csv", "cuts9_scores.csv", "live_latest.csv"]
    for pat in keep:
        for f in w.glob(pat):
            shutil.copy(f, top / "data" / f.name)
    for f in (w / "tables").glob("*.csv"):
        shutil.copy(f, top / "data/tables" / f.name)
    for t, g in rows(w, a.r8).groupby("target"):
        g.to_csv(top / f"data/pool_predictions_{t}.csv.gz", index=False)
    old_rows(w).to_csv(top / "data/old_predictions.csv.gz", index=False)
    v = pd.read_parquet(w / "arrive9.parquet").dropna(subset=["y"])
    v = v[["key", "date", "target"]].assign(**{c: np.exp(v[c] - v.y).round(4) for c in v if c not in ("key", "date", "target", "y") and v[c].dtype.kind == "f"})
    v[v.date >= "2020-01-01"].to_csv(top / "data/arrive_ratio.csv.gz", index=False)
    c = pd.read_csv(w / "cuts9_pred.csv")
    for m in ("flat", "sflat", "ecm8", "ecm9", "avg9", "now", "ma7", "season", "ret9"):
        c[m] = np.exp(c[m] - c.actual).round(4)
    c[["species", "origin_type", "stage", "part", "base_day", "origin", "target", "flat", "sflat", "ecm8", "ecm9", "avg9", "now", "ma7", "season", "ret9"]].to_csv(top / "data/cuts_ratio.csv.gz", index=False)
    pd.DataFrame([{"file_or_data": k, "where_or_why": v} for k, v in MISSING.items()]).to_csv(top / "data/missing_data_report.csv", index=False)
    for r in ("r7", "r8", "r9"):
        shutil.copytree(ROOT / f"scripts/research/{r}", top / f"reproduction/source/{r}", ignore=shutil.ignore_patterns("__pycache__"))
    (top / "reproduction/source/r5").mkdir()
    shutil.copy(ROOT / "scripts/research/r5/fetch_kmta_daily.py", top / "reproduction/source/r5/")
    shutil.copy(ROOT / "tests/test_research_r9.py", top / "reproduction/tests/")
    (top / "reproduction/recompute.py").write_text(RECOMPUTE, encoding="utf-8")
    need = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "statsmodels", "matplotlib", "lightgbm", "holidays", "openpyxl", "pytest"]
    (top / "reproduction/requirements.txt").write_text("".join(f"{n}=={md.version(n)}\n" for n in need))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    (top / "reproduction/environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "commit": commit}, indent=1), encoding="utf-8")
    (top / "reproduction/README.md").write_text(
        "# 다시 계산하기\n\n"
        "- 묶음만으로: `python reproduction/recompute.py`(pandas만 필요). 개별 예측 줄에서 9차와 1~8차 최고의 MAPE를 다시 계산해 결과 표와 견준다. 돼지·한우는 협회 값이 든 줄을 뺐으므로 견주지 않는다.\n"
        "- `data/pool_predictions_<대상>.csv.gz`: 63개 줄 × 기준일의 예측과 실제(원). `block`은 정답의 달, `known`은 정답이 알려지는 날. r9 = lgbs·lgbn·krid·rid의 평균(로그 변화).\n"
        "- `data/old_predictions.csv.gz`: 기존 품목을 1~8차와 같은 줄에서 견준 표. prior = 1~7차 최고, r9b = r9와 prior의 평균. `on`은 예측한 날(이번 달 며칠).\n"
        "- `data/arrive_ratio.csv.gz`, `cuts_ratio.csv.gz`: 물량과 부위별 예측을 실제값에 대한 비율로 적은 것(1 = 정확).\n"
        "- 처음부터: `reports/RESEARCH_STATE.md`의 순서대로 `source/r8` → `source/r9`. 필요한 원자료와 받는 법은 `data/missing_data_report.csv`와 보조 문서.\n", encoding="utf-8")
    done = subprocess.run([sys.executable, "reproduction/recompute.py"], cwd=top, capture_output=True, text=True, check=False)
    print(done.stdout[-1500:], done.stderr[-500:])
    files = sorted(p for p in top.rglob("*") if p.is_file())
    (top / "MANIFEST.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(top)}\n" for p in files), encoding="utf-8")
    out = a.to / f"{TOP}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(q for q in top.rglob("*") if q.is_file()):
            z.write(p, p.relative_to(a.to))
    print(len(files) + 1, "files", round(out.stat().st_size / 1e6, 2), "MB", "" if out.stat().st_size < LIMIT else "한도 초과: 나눠야 함")
    raise SystemExit(done.returncode)


if __name__ == "__main__":
    main()
