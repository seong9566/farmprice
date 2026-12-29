"""7차 결과를 외부 검토용 묶음으로 만든다.

    python scripts/research/r7/bundle7.py --out out/r7 --to <묶음을 둘 폴더>      # 약 1분

협회(kmta) 일별 원값에서 온 줄(돼지 2019-07~2021-10의 일 단위 대상)은 줄 단위로 싣지 않고 목표 달마다의 평균 오차(monthly_errors.csv)로만 싣는다.
그 구간의 월 대상 줄에서는 원값에 가까운 칸(마지막 가격, 7일·30일·당월 평균과 그 절반 보정, 계절 절반)을 비운다. 대표 기간(2022-01~)의 줄은 모두 공개 자료(aT, 축평원)다.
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

import data7 as X
import numpy as np
import pandas as pd
import score7 as S

ROOT = Path(__file__).parents[3]
DOCS, TOP = ROOT / "docs/research/round7", "FARMPRICE_R7_REPORT_BUNDLE"
KMTA = {"pork": ("2019-07-01", "2021-10-31")}  # 2017년 뒤에 협회 값이 쓰인 구간
MISSING = {
    "협회(kmta) 일별 원값": "재배포 조건 미확인. scripts/research/r5/fetch_kmta_daily.py로 다시 받아 확인. 돼지 2019-07~2021-10의 일 단위 줄은 monthly_errors.csv로만 검산",
    "시계열 기반 모델의 가중치": "공개 모델(amazon/chronos-2, google/timesfm-2.5-200m-pytorch, Datadog/Toto-2.0-313m)을 그대로 받아 씀. 묶음에는 결합에 들어간 값(fm 칸)만 있음",
    "실전 채점": "정답이 공개된 7차 실전 기록은 0건. 첫 정답은 7일 뒤 예측이 2027-01-02, 다음 달 예측이 2027-02-03",
    "가게의 실제 매입 단가, 소매가": "공개 연속 자료가 없음. 구매 결과는 경락가·도매가로 한 가상 모의",
    "당시 발표값(수정 전 통계)": "기록이 없어 최신 값을 씀",
    "다봄 부위별 가격, 농업관측 월보 원문": "이용 조건 때문에 7차에서 쓰지 않았고 싣지 않음",
}
RECOMPUTE = '''"""묶음의 csv만으로 핵심 숫자를 다시 계산해 expected.json과 견준다.  python reproduction/recompute.py"""
import json
from pathlib import Path

import pandas as pd

here = Path(__file__).parent
data = here.parent / "data"
ape = lambda p, a: (p / a - 1).abs() * 100
got = {}
d = pd.read_csv(data / "day_predictions.csv")
d = d[d.period == "head"]
for (item, target), g in d.groupby(["item", "target"]):
    got[f"{item}|{target}|현재 가격"] = round(float(ape(g.now, g.actual).mean()), 2)
    q = g.dropna(subset=["r7_stack"])
    got[f"{item}|{target}|7차"] = round(float(ape(q.r7_stack, q.actual).mean()), 2)
    c = q.dropna(subset=["lo80"])
    got[f"{item}|{target}|80% 포함률"] = round(float(((c.actual >= c.lo80) & (c.actual <= c.hi80)).mean() * 100), 1)
m = pd.read_csv(data / "month_predictions.csv")
m = m[m.period == "head"]
for (item, k), g in m.groupby(["item", "k"]):
    for view, q in (("전체", g), ("23일", g[g.on == 23])):
        if len(q):
            got[f"{item}|M+{k}|{view}|운영"] = round(float(ape(q.base, q.actual).mean()), 2)
            got[f"{item}|M+{k}|{view}|7차"] = round(float(ape(q.r7_served, q.actual).mean()), 2)
a = pd.read_csv(data / "annual_predictions.csv").dropna(subset=["actual"])
for item, g in a.groupby("item"):
    got[f"{item}|연간|운영"] = round(float(ape(g.oper, g.actual).mean()), 2)
want = json.loads((here / "expected.json").read_text(encoding="utf-8")) if (here / "expected.json").exists() else {}
bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) is None or abs(got[k] - v) > 0.011}
if not want:
    (here / "expected.json").write_text(json.dumps(got, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(got, indent=1, ensure_ascii=False))
print("일치" if not bad else f"다름: {bad}")
raise SystemExit(1 if bad else 0)
'''


def won(t: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return t.assign(**{c: np.exp(t[c].astype(float)).round(1) for c in cols if c in t})


def from_kmta(item: pd.Series, date: pd.Series) -> np.ndarray:
    out = np.zeros(len(item), bool)
    for name, (a, b) in KMTA.items():
        out |= ((item == name) & (date >= a) & (date <= b)).to_numpy()
    return out


def day_rows(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = S.load_day(out).merge(pd.read_parquet(out / "unc_day.parquet")[["item", "target", "date", "lo50", "hi50", "lo80", "hi80", "lo90", "hi90", "p_up", "p_flat", "p_down", "p_spike_up", "p_spike_down", "r7_low"]], on=["item", "target", "date"], how="left")
    d = d[d.period.isin(["head", "other"])]
    price = ["now", "actual", "ma7", "ma30", "season_half", "ridge", "lgbm", "fm", "r4_stack", "r2_ridge_heads", "r3_ridge_heads", "r7_stack_nofm", "r7_stack", "lo50", "hi50", "lo80", "hi80", "lo90", "hi90", "r7_low"]
    hide = from_kmta(d["item"], d.date) | from_kmta(d["item"], d.date + pd.to_timedelta(d.target.str.lstrip("davg").astype(int), unit="D"))
    e = pd.DataFrame({c: X.ape(d[c], d.actual) for c in ("now", "ma7", "season_half", "ridge", "lgbm", "fm", "r4_stack", "r7_stack") if c in d}).assign(item=d["item"].to_numpy(), target=d.target.to_numpy(), block=d.block.to_numpy(), period=d.period.to_numpy(), kmta=hide)
    g = e.groupby(["item", "target", "period", "block", "kmta"])
    monthly = g.mean().round(4).assign(days=g.size()).reset_index()
    keep = d[~hide]
    t = won(keep[["item", "target", "date", "known", "period", "block", "era", *[c for c in price if c in keep], "p_up", "p_flat", "p_down", "p_spike_up", "p_spike_down"]], price)
    return t.round({c: 4 for c in ("p_up", "p_flat", "p_down", "p_spike_up", "p_spike_down")}), monthly


def month_rows(out: Path, data_dir: Path | None) -> pd.DataFrame:
    m = S.load_mon(out, data_dir).merge(pd.read_parquet(out / "unc_mon.parquet")[["item", "k", "origin", "lo50", "hi50", "lo80", "hi80", "lo90", "hi90", "p_up", "p_flat", "p_down", "p_spike_up", "p_spike_down", "r7_low"]], on=["item", "k", "origin"], how="left")
    m = m[m.period.isin(["head", "other"])]
    price = ["actual", "oper", "base", "last", "ma7", "ma30", "mtd", "S_last", "mtd_05", "season_half", "ridge_e", "lgbm_e", "fm", "r4_stack", "r6_adapt_smooth", "r6_fixed_share", "r6_stacking", "r2_ridge_heads", "r7_stack_nofm", "r7_stack", "r7_served",
             "lo50", "hi50", "lo80", "hi80", "lo90", "hi90", "r7_low"]
    t = won(m[["item", "k", "month", "on", "origin", "date", "goal", "known", "period", "comparable", "has_oper", "definition", "s", *[c for c in price if c in m], "p_up", "p_flat", "p_down", "p_spike_up", "p_spike_down"]], price)
    hide = from_kmta(m["item"], pd.to_datetime(m.date))
    t.loc[hide, [c for c in ("last", "S_last", "ma7", "ma30", "mtd", "mtd_05", "season_half") if c in t]] = np.nan
    return t.round({c: 4 for c in ("s", "p_up", "p_flat", "p_down", "p_spike_up", "p_spike_down")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--to", type=Path, required=True)
    args = parser.parse_args()
    out, top = args.out, args.to / TOP
    shutil.rmtree(top, ignore_errors=True)
    for name in ("reports", "data", "charts", "reproduction/source", "reproduction/tests"):
        (top / name).mkdir(parents=True)
    save = lambda t, name: t.to_csv(top / "data" / name, index=False)
    for f in DOCS.glob("*.md"):
        shutil.copy(f, top / "reports" / f.name)
    for f in (DOCS / "charts").glob("*.png"):
        shutil.copy(f, top / "charts" / f.name)
    for f in sorted(out.glob("*.csv")):
        shutil.copy(f, top / "data" / f.name)
    for f in ("service7.json", "service7.md"):
        shutil.copy(out / f, top / "data" / f)
    day, monthly = day_rows(out)
    save(day, "day_predictions.csv")
    save(monthly, "monthly_errors.csv")
    mon = month_rows(out, args.data_dir)
    save(mon, "month_predictions.csv")
    save(mon[(mon.k == 1) & (mon.on == 23)], "next_month_day23_predictions.csv")
    a = pd.read_parquet(out / "ann7.parquet")
    save(won(a, ["oper", "last", "normal", "last_year", "actual"]), "annual_predictions.csv")
    live = DOCS / "live/forecasts.jsonl"
    if live.exists():
        save(pd.DataFrame([json.loads(x) for x in live.open(encoding="utf-8")]), "live_forecasts.csv")
        shutil.copy(live, top / "data/live_forecasts.jsonl")
    save(pd.DataFrame([{"file_or_data": a, "where_or_why": b} for a, b in MISSING.items()]), "missing_data_report.csv")
    for r in range(2, 8):
        (top / f"reproduction/source/r{r}").mkdir()
        for f in (ROOT / f"scripts/research/r{r}").glob("*.py"):
            shutil.copy(f, top / f"reproduction/source/r{r}" / f.name)
    for f in (ROOT / "tests").glob("test_research_r7*.py"):
        shutil.copy(f, top / "reproduction/tests" / f.name)
    (top / "reproduction/recompute.py").write_text(RECOMPUTE, encoding="utf-8")
    need = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "statsmodels", "matplotlib", "lightgbm", "holidays", "pytest"]
    (top / "reproduction/requirements.txt").write_text("".join(f"{n}=={md.version(n)}\n" for n in need) + "# 기반 모델(별도 환경): torch, chronos-forecasting==3.0.0, timesfm==3.0.2, toto-2==2.0.0\n")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    (top / "reproduction/environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "commit": commit, "branch": "claude/project-thread-m4umf7"}, indent=1, ensure_ascii=False), encoding="utf-8")
    schema = [{"file": f.name, "column": c, "type": str(t)} for f in sorted((top / "data").glob("*.csv")) for c, t in pd.read_csv(f, nrows=50).dtypes.items()]
    pd.DataFrame(schema).to_csv(top / "reproduction/data_schema.csv", index=False)
    (top / "reproduction/README.md").write_text(
        "# 다시 계산하기\n\n"
        "- 묶음만으로: `python reproduction/recompute.py`(pandas만 필요). 예측 줄에서 품목 × 기간의 오차와 80% 범위 포함률을 다시 계산해 `expected.json`과 견준다. 가격은 원/kg, 오차는 `|예측/실제 − 1|`의 평균(%)이다. 가격을 0.1원으로 반올림해 실어 보고서와 0.01 다를 수 있다.\n"
        "- `day_predictions.csv`: 기준일 × 대상(d7, d30, avg7, avg30) 한 줄. `period`가 head인 줄이 대표 기간(정답 날짜 2022-01~2026-11, 한우 2023-04~)이다. `month_predictions.csv`: 달력 날짜 × 목표 달(k는 기준 달에서 몇 달 뒤). `r7_served`가 목표 판정에 쓴 값이다.\n"
        "- 통계 검정과 판정은 `data/verdicts.csv`, 표는 `data/scores.csv`·`targets.csv`. 다시 만들려면 저장소에서 `scripts/research/r7/score7.py`.\n"
        "- 처음부터: 저장소(환경 정보는 `environment.json`의 커밋)에서 `docs/research/round7/RESEARCH_STATE.md`의 순서대로 돌린다. `source/r7`은 `source/r2`~`r6`과 저장소의 `src/farmprice`에 기댄다. 원자료(aT·축평원 공개 API)는 저장소의 수집 코드로 받는다.\n"
        "- 협회(kmta) 일별 원값은 재배포 조건을 확인하지 못해 뺐다. 돼지 2019-07~2021-10의 일 단위 줄은 `monthly_errors.csv`(kmta=True)로만 검산할 수 있다. 대표 기간의 숫자는 모두 묶음의 줄로 다시 계산된다.\n"
        "- 없는 것과 까닭: `data/missing_data_report.csv`.\n", encoding="utf-8")
    for _ in range(2):  # 처음에는 expected.json을 만들고, 두 번째에는 견준다
        done = subprocess.run([sys.executable, "reproduction/recompute.py"], cwd=top, capture_output=True, text=True, check=True)
    print(done.stdout[-600:])
    files = sorted(p for p in top.rglob("*") if p.is_file())
    (top / "MANIFEST.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(top)}\n" for p in files), encoding="utf-8")
    with zipfile.ZipFile(args.to / f"{TOP}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(q for q in top.rglob("*") if q.is_file()):
            z.write(p, p.relative_to(args.to))
    print(len(files) + 1, "files", round((args.to / f"{TOP}.zip").stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
