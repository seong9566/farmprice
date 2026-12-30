"""8차 결과를 외부 검토용 묶음(ZIP)으로 만든다.

    python scripts/research/r8/bundle8.py --out out/r8 --kamis <r8_raw/kamis_wholesale> --to <묶음을 둘 폴더>

- aT 지역별 도매가(공공데이터포털 15156062, 이용허락범위 제한 없음)는 받은 원본 그대로 싣는다.
- 협회(kmta) 일별 값에서 온 구간(돼지 2010-10~2015-01, 2019-07~2021-10, 한우 2010-10~2015-02)은 재배포 조건을 확인하지 못해 줄 단위 값에서 뺀다.
  대표 기간(2022-01~)의 줄은 모두 공개 자료다.
- 가락시장 경매 원본(서울시 열린데이터)은 크기 때문에 요약 표만 싣는다. 부분육 도매가는 지수로만 싣는다(cuts8.py).
- 묶음 안의 reproduction/recompute.py 가 개별 예측 줄에서 주요 숫자를 다시 계산해 expected.json 과 견준다.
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
import score8 as S

ROOT = Path(__file__).parents[3]
DOCS, TOP = ROOT / "docs/research/round8", "FARMPRICE_R8_REPORT_BUNDLE"
KMTA = {"pork": (("2010-10-01", "2015-01-31"), ("2019-07-01", "2021-10-31")), "beef": (("2010-10-01", "2015-02-28"),)}
SPAN = {"d7": 7, "d30": 30, "m1": 62, "m3": 124, "m6": 216}
MISSING = {
    "협회(kmta) 일별 원값": "재배포 조건 미확인. scripts/research/r5/fetch_kmta_daily.py로 다시 받는다. 돼지 2019-07~2021-10에 걸친 예측 줄과 그 구간의 일별 값은 묶음에서 빼고 달마다의 평균 오차(withheld_*_errors.csv)로만 실었다",
    "축평원 일별 경락가 원본": "공공데이터포털 15058822(키 필요). 묶음에는 정리한 일별 줄(series.csv.gz의 beef, pork)만 있다",
    "가락시장 경매 원본": "서울 열린데이터광장 OA-2662 등(파일 내려받기). 크기(약 60MB) 때문에 요약 표(data/garak)만 실었다. scripts/research/r8/garak8.py로 다시 만든다",
    "부분육 도매가, 다봄 화면 자료": "가격을 결과물에 싣지 않는 조건이라 2020-01=100 지수로만 실었다",
    "7차 예측 표(day7_pred, mon7_pred)": "7차 묶음(FARMPRICE_R7_REPORT_BUNDLE)에 줄 단위로 있다. 8차 묶음에는 7차 최고(prior)와 8차 값을 붙인 줄(old_day, old_mon)을 실었다",
    "실전 채점": "정답이 공개된 8차 실전 기록은 0건. 7일 뒤는 2027-01 초, 다음 달은 2027-02 초 뒤 live8.py score",
    "가게의 실제 매입 단가·납품가": "공개 자료 없음. 경제 효과는 도매가·경락가로 한 가상 모의",
    "가지, 감홍, 황금배, 화산, 레드향, 양파 조·중·만생 구분": "aT 조사에 줄이 없거나 5년 미만",
}
RECOMPUTE = '''"""묶음의 파일만으로 주요 숫자를 다시 계산해 expected.json과 견준다.  python reproduction/recompute.py  (pandas만 필요)"""
import json
from pathlib import Path

import pandas as pd

here = Path(__file__).parent
data = here.parent / "data"
ape = lambda p, a: (p / a - 1).abs() * 100
got = {}


def held(name, **where):
    """줄로 싣지 못한 구간(협회 값)의 달별 평균 오차와 줄 수"""
    t = pd.read_csv(data / f"withheld_{name}_errors.csv")
    t = t[t.period == "head"]
    for c, v in where.items():
        t = t[t[c] == v]
    return t


def total(e, h, c):
    n = len(e) + h.n.sum()
    return round(float((e.sum() + (h[c] * h.n).sum()) / n), 2)


p = pd.read_csv(data / "pool_predictions.csv.gz")
p = p[p.period == "head"]
simple = ["now", "ma7", "ma30", "normal", "last_year", "season_half", "season_full"]
for (key, target), g in p.groupby(["key", "target"]):
    use = [c for c in simple if g[c].notna().mean() > 0.5]
    q = g.dropna(subset=["g8", *use])
    if q.block.nunique() < 8 or len(q) < 30:
        continue
    h = held("pool", key=key, target=target)
    best = min(use, key=lambda c: total(ape(q[c], q.actual), h, c))
    got[f"{key}|{target}|단순({best})"] = total(ape(q[best], q.actual), h, best)
    got[f"{key}|{target}|g8"] = total(ape(q.g8, q.actual), h, "g8")
    c = g.dropna(subset=["lo80", "hi80"])
    if len(c):
        got[f"{key}|{target}|80% 포함률"] = round(float(((c.actual >= c.lo80) & (c.actual <= c.hi80)).mean() * 100), 1)
d = pd.read_csv(data / "old_day_predictions.csv.gz")
d = d[d.period == "head"]
for (item, target), g in d.groupby(["item", "target"]):
    for c in ("now", "prior", "g8", "g8b"):
        got[f"기존|{item}|{target}|{c}"] = total(ape(g[c], g.actual), held("old_day", item=item, target=target), c)
m = pd.read_csv(data / "old_month_predictions.csv.gz")
m = m[m.period == "head"]
for (item, k), g in m.groupby(["item", "k"]):
    for view, q in (("전체", g), ("23일", g[g.on == 23])):
        for c in ("base", "prior", "g8", "g8b"):
            got[f"기존|{item}|M+{k}|{view}|{c}"] = total(ape(q[c], q.actual), held("old_month", item=item, k=k, view=view), c)
a = pd.read_csv(data / "annual_predictions.csv").dropna(subset=["actual"])
a = a[a.year >= 2022]
for key, g in a.groupby("key"):
    got[f"연간|{key}|평년"] = round(float(ape(g.normal, g.actual).mean()), 2)
    got[f"연간|{key}|a8"] = round(float(ape(g.a8, g.actual).mean()), 2)
want = json.loads((here / "expected.json").read_text(encoding="utf-8")) if (here / "expected.json").exists() else {}
bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) is None or abs(got[k] - v) > 0.011}
if not want:
    (here / "expected.json").write_text(json.dumps(got, indent=1, ensure_ascii=False), encoding="utf-8")
v = pd.read_csv(data / "pool_verdicts.csv")
v = v[(v.cand == "g8") & (v["view"] == "all")]
bad |= {f"판정표 {r.key}|{r.target}": (got.get(f"{r.key}|{r.target}|g8"), r.cand_mape) for r in v.itertuples() if f"{r.key}|{r.target}|g8" in got and abs(got[f"{r.key}|{r.target}|g8"] - r.cand_mape) > 0.03}
bad |= {f"판정표 단순 {r.key}|{r.target}": (got.get(f"{r.key}|{r.target}|단순({r.best_simple})"), r.simple_mape) for r in v.itertuples()
        if f"{r.key}|{r.target}|g8" in got and abs(got.get(f"{r.key}|{r.target}|단순({r.best_simple})", 1e9) - r.simple_mape) > 0.03}
o = pd.read_csv(data / "old_table.csv")
o = o[o["view"].isin(["all", "d23"])]
name = {"D7": "d7", "D30": "d30", "A7": "avg7", "A30": "avg30", "NM": "M+1", "M3": "M+3", "M6": "M+6"}
for r in o.itertuples():
    for c in ("prior", "g8b"):
        k = f"기존|{r.item}|{name[r.target]}|" + ("" if r.target[0] in "DA" else "전체|" if r.view == "all" else "23일|") + c
        if k not in got or abs(got[k] - getattr(r, c)) > 0.03:
            bad[f"표 {k}"] = (got.get(k), getattr(r, c))
print(len(got), "개 숫자")
print("일치" if not bad else f"다름: {bad}")
raise SystemExit(1 if bad else 0)
'''


def kmta(key: pd.Series, date: pd.Series, days: pd.Series | int = 0) -> np.ndarray:
    out, end = np.zeros(len(key), bool), date + pd.to_timedelta(days, unit="D")
    for name, spans in KMTA.items():
        for a, b in spans:
            out |= ((key == name) & (end >= a) & (date - pd.Timedelta(days=400) <= b)).to_numpy()  # 특징이 한 해 전 값까지 쓰므로 넉넉히 뺀다
    return out


def withheld(q: pd.DataFrame, by: list[str], cols: list[str], base: float | pd.Series = 0.0) -> pd.DataFrame:
    """줄 단위로 싣지 못하는 줄(협회 값이 섞인 구간)의 오차를 정답의 달마다 평균한다. 값은 로그."""
    e = pd.DataFrame({c: S.ape(q[c], q["_y"]) for c in cols}, q.index)
    g = pd.concat([q[[*by, "period", "block"]], e], axis=1).groupby([*by, "period", "block"])
    return g.mean().assign(n=g.size()).round(4).reset_index()


def pool_rows(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = S.load(out)
    p = p[p.target.isin(SPAN)]
    hide = kmta(p.key, p.date, p.target.map(SPAN))
    h = p[hide].assign(_y=lambda t: t.y, target=lambda t: t.target.map(S.NAME)).dropna(subset=["g8", *S.SIMPLE])
    held = withheld(h, ["key", "target"], [*S.SIMPLE, "g8"])
    p = p[~hide]
    lv = lambda c: np.exp(p.now_level + p[c]).round(1)
    raw = pd.read_parquet(out / "pred8.parquet", columns=["key", "date", "target", "now"]).rename(columns={"now": "now_level"})
    p = p.merge(raw, on=["key", "date", "target"])
    t = p[["key", "date", "target", "period", "block", "known"]].copy()
    t["target"] = t.target.map(S.NAME)
    t["now"] = np.exp(p.now_level).round(1)
    t["actual"] = lv("y")
    for c in ("ma7", "ma30", "normal", "last_year", "season_half", "season_full", "lgbm", "ridge", "g8", "g8s"):
        t[c] = lv(c)
    t["lo80"], t["hi80"] = lv("q10"), lv("q90")
    for c in ("p_up", "p_dn", "pd_up", "pd_dn"):
        t[c] = p[c].round(4)
    return t, held


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kamis", type=Path, required=True)
    ap.add_argument("--to", type=Path, required=True)
    a = ap.parse_args()
    out, top = a.out, a.to / TOP
    shutil.rmtree(top, ignore_errors=True)
    for name in ("reports", "data/raw_kamis_wholesale", "data/tables", "data/cuts", "data/garak", "data/sources", "data/audit", "charts", "live", "reproduction/source/r8", "reproduction/source/r7", "reproduction/tests"):
        (top / name).mkdir(parents=True)
    for f in [f for f in (*DOCS.glob("*.md"), *DOCS.glob("*.xlsx")) if "template" not in f.name]:
        shutil.copy(f, top / "reports" / f.name)
    for f in (DOCS / "charts").glob("*.png"):
        shutil.copy(f, top / "charts" / f.name)
    shutil.copytree(DOCS / "charts", top / "reports/charts")
    for f in (DOCS / "live").glob("*"):
        shutil.copy(f, top / "live" / f.name)
    for f in sorted(out.glob("*.csv")):
        shutil.copy(f, top / "data" / f.name)
    shutil.copy(out / "service8.json", top / "data/service8.json")
    for sub, pats in (("tables", ("*.csv",)), ("cuts", ("*.csv", "*.md")), ("garak", ("*.csv", "*.md")), ("sources", ("*.csv", "*.md")), ("audit", ("*.md", "*.py", "*.csv"))):
        for pat in pats:
            for f in (out / sub).glob(pat):
                shutil.copy(f, top / "data" / sub / f.name)
    for f in sorted(a.kamis.glob("*.csv.gz")):
        shutil.copy(f, top / "data/raw_kamis_wholesale" / f.name)
    s = pd.read_parquet(out / "series8.parquet")
    s = s[~kmta(s.key, s.date + pd.Timedelta(days=400))]
    s.assign(price=np.exp(s.x).round(1))[["key", "date", "price", "x", "spread", "seoul", "mid", "heads"]].round(5).to_csv(top / "data/series.csv.gz", index=False)
    rows, held = pool_rows(out)
    rows.to_csv(top / "data/pool_predictions.csv.gz", index=False)
    held.to_csv(top / "data/withheld_pool_errors.csv", index=False)
    d = pd.read_parquet(out / "old_day.parquet")
    d = d[d.period.isin(["head", "other"])]
    hide = kmta(d["item"], d.date, d.target.str.lstrip("davg").astype(int))
    withheld(d[hide].assign(_y=lambda t: t.actual), ["item", "target"], ["now", "prior", "g8", "g8b"]).to_csv(top / "data/withheld_old_day_errors.csv", index=False)
    d = d[~hide]
    for c in ("now", "actual", "prior", "g8", "g8b", "g8s"):
        d[c] = np.exp(d[c]).round(1)
    d.round(4).to_csv(top / "data/old_day_predictions.csv.gz", index=False)
    m = pd.read_parquet(out / "old_mon.parquet")
    m = m[m.period.isin(["head", "other"])]
    hide = kmta(m["item"], pd.to_datetime(m.origin.astype(str)), 216)
    h = m[hide].assign(_y=lambda t: t.actual)
    held = [withheld(q, ["item", "k"], ["base", "prior", "g8", "g8b"]).assign(view=v) for v, q in (("전체", h), ("23일", h[h.on == 23])) if len(q)]
    pd.concat(held).to_csv(top / "data/withheld_old_month_errors.csv", index=False)
    m = m[~hide]
    for c in ("base", "actual", "prior", "g8", "g8b", "r7_served"):
        m[c] = np.exp(m[c].astype(float)).round(1)
    m.to_csv(top / "data/old_month_predictions.csv.gz", index=False)
    an = pd.read_parquet(out / "ann8.parquet")
    an = an[~((an.key == "pork") & (an.year <= 2022))]
    for c in ("normal", "last", "last_year", "actual", "a8", "oper", "actual7", "a8b"):
        an[c] = np.exp(an[c].astype(float)).round(1)
    an.to_csv(top / "data/annual_predictions.csv", index=False)
    t = pd.read_parquet(out / "trans8.parquet")
    for c in ("rep_now", "L", "y", "t8", "full"):
        t[c] = t[c].astype(float).round(5)
    t.to_csv(top / "data/transition_predictions.csv.gz", index=False)
    pd.DataFrame([{"file_or_data": k, "where_or_why": v} for k, v in MISSING.items()]).to_csv(top / "data/missing_data_report.csv", index=False)
    for f in Path(__file__).parent.glob("*.py"):
        shutil.copy(f, top / "reproduction/source/r8" / f.name)
    for f in ("data7.py", "score7.py"):
        shutil.copy(ROOT / "scripts/research/r7" / f, top / "reproduction/source/r7" / f)
    for f in (ROOT / "tests").glob("test_research_r8*.py"):
        shutil.copy(f, top / "reproduction/tests" / f.name)
    (top / "reproduction/recompute.py").write_text(RECOMPUTE, encoding="utf-8")
    need = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "statsmodels", "matplotlib", "lightgbm", "holidays", "openpyxl", "pytest"]
    (top / "reproduction/requirements.txt").write_text("".join(f"{n}=={md.version(n)}\n" for n in need))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    (top / "reproduction/environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "commit": commit, "branch": "claude/project-thread-9u44rp"}, indent=1), encoding="utf-8")
    schema = [{"file": str(f.relative_to(top / "data")), "column": c, "type": str(ty)} for f in sorted((top / "data").rglob("*.csv*")) if "raw_kamis" not in str(f) for c, ty in pd.read_csv(f, nrows=50).dtypes.items()]
    pd.DataFrame(schema).to_csv(top / "reproduction/data_schema.csv", index=False)
    (top / "reproduction/README.md").write_text(
        "# 다시 계산하기\n\n"
        "- 묶음만으로: `python reproduction/recompute.py`(pandas만 필요). 개별 예측 줄에서 줄 × 대상의 MAPE(가장 나은 단순 기준, 전역 모델 g8), 80% 범위 포함률, 기존 품목의 1~7차 최고(prior)·g8·g8b, 연간 값을 다시 계산해 `expected.json`과 견준다. "
        "오차는 `|예측/실제 − 1| × 100`의 평균. 가격은 원(품목의 조사 단위 기준, `data/series_meta.csv`의 unit).\n"
        "- `data/pool_predictions.csv.gz`: 기준일 × 대상(D7, D30, NM = 다음 달 평균, M3, M6) 한 줄. `period`가 head인 줄이 대표 기간(정답의 달 2022-01~2026-11), other가 2017~2021년. `block`은 정답의 달. `known`은 정답이 알려지는 날.\n"
        "- `data/old_day_predictions.csv.gz`, `old_month_predictions.csv.gz`: 기존 품목을 7차와 같은 줄에서 견준 표. prior = 1~7차 최고, g8b = prior와 g8의 평균. 월 표의 `on`은 예측한 날(이번 달 며칠), `k`는 몇 달 뒤.\n"
        "- 판정과 검정: `data/pool_verdicts.csv`, `old_verdicts.csv`(달 블록 부트스트랩 90% 구간, Newey-West p, Holm). 첫 페이지 표는 `data/tables/first_page.csv`, 품목 분류는 `data/tables/items32.csv`.\n"
        "- 처음부터: `data/raw_kamis_wholesale`(aT 원본)로 `source/r8/series8.py → frame8.py → model8.py → score8.py`. 기존 품목 비교(`old8.py`)와 한우·돼지 줄은 저장소의 7차 자료(`data/processed/research-r7`, 축평원 원본)가 있어야 한다. "
        "순서와 명령은 `reports/RESEARCH_STATE.md`.\n"
        "- 뺀 것과 까닭: `data/missing_data_report.csv`. 독립 감사의 재계산 코드는 `data/audit`.\n", encoding="utf-8")
    for _ in range(2):
        done = subprocess.run([sys.executable, "reproduction/recompute.py"], cwd=top, capture_output=True, text=True, check=False)
        print(done.stdout[-300:], done.stderr[-500:])
    files = sorted(p for p in top.rglob("*") if p.is_file())
    (top / "MANIFEST.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(top)}\n" for p in files), encoding="utf-8")
    with zipfile.ZipFile(a.to / f"{TOP}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(q for q in top.rglob("*") if q.is_file()):
            z.write(p, p.relative_to(a.to))
    print(len(files) + 1, "files", round((a.to / f"{TOP}.zip").stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
