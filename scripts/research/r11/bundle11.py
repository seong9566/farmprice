"""11차 묶음(ZIP): 보고서, 코드, 결과 표, 개별 예측, 다시 계산하는 스크립트, 뺀 자료의 까닭, 해시.

    python scripts/research/r11/bundle11.py --reports <보고서 폴더>     # 커밋한 뒤에 돌린다(코드는 HEAD에서 뽑는다)

다봄 부위 원값, 협회의 도축·재고 원값, 협회 값에서 온 돼지 가격 구간은 싣지 않고 오차만 싣는다.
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

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D

ROOT, W, NAME = Path(__file__).resolve().parents[3], D.W / "r11", "FARMPRICE_R11_REPORT_BUNDLE"
SKIP = {"scenario11_path.csv", "head_hypo_v0.csv", "head_models_v0.csv"}
MISSING = [
    ("돼지 도축·재고의 원값과 가상 시장의 돼지 물량 경로", "한국육류유통수출협회. 재배포 조건을 확인하지 못함. 오차만 실음", "협회 누리집의 통계 화면"),
    ("돼지 가격 2019-07~2021-10에 낸 예측의 가격", "같은 협회 값에서 온 구간. 오차만 실음", "위와 같음"),
    ("돼지 부위별 도매가 원값", "축산물품질평가원 다봄. 사전 승낙 없이 제3자에게 줄 수 없음. 실제값에 대한 비율만 실음", "허락을 받은 뒤 사용. 자동 수집은 사이트가 막아 하지 않음"),
    ("관측 월보·속보·농업전망 원문과 뽑은 문장", "한국농촌경제연구원 저작물. 집계 결과만 실음", "aglook.krei.re.kr"),
    ("aT 정산정보의 일별 물량", "재배포를 허락한 문구를 찾지 못함", "공공데이터포털 활용신청"),
    ("virtual_market.html", "출발 상태에 협회 재고에서 온 값이 들어 있어 묶음에서 뺌. 보고서 폴더에 따로 있음", "viz11.py가 원자료에서 다시 만듦"),
    ("도매가 원자료, 1~10차 모델", "크기 때문에 뺌. 앞 차수 묶음에 있음", "공공데이터포털"),
]
CHECK = '''"""묶음 안의 파일만으로 주요 숫자를 다시 계산해 결과 표와 견준다.  python reproduction/recompute.py  (pandas만 필요)"""
import hashlib
from pathlib import Path

import pandas as pd

T = Path(__file__).resolve().parents[1]
rows = []


def check(name, got, want, tol=0.005):
    rows.append((name, got, want, "성공" if abs(got - want) <= tol else "불일치"))


p = pd.read_csv(T / "predictions/price_h1_h2.csv.gz")
m = pd.read_csv(T / "results/head_models.csv")
m = m[m["view"] == "전체"]
g = p[(p.goal >= "2022-01") & (p.goal <= "2026-11")]
for r in m.itertuples():
    z = g[(g["item"] == r.item) & (g.k == {"NM": 1, "M3": 3, "M6": 6}[r.target])].dropna(subset=["ape_F", "ape_A"])
    for c in ("A", "B", "C", "D", "F", "sim"):
        w = getattr(r, c, float("nan"))
        if w == w and "ape_" + c in z:
            check(f"{r.item} {r.target} {c}", z["ape_" + c].mean(), w)
c = pd.read_csv(T / "predictions/cuts.csv.gz")
c = c[(c.goal >= "2024-01") & (c.goal <= "2026-11")].dropna(subset=["ape_ecm", "ape_cut11"])
h = pd.read_csv(T / "results/head_hypo.csv")
h = h[h.hypo.str.startswith("H3") & (h.against == "c10") & h.target.str.contains("2024-01~")]
five = ["삼겹살", "목심", "앞다리", "뒷다리", "등심"]
for r in h.itertuples():
    v = r.target.replace("다음 달 ", "").split(" 2024")[0]
    ps = five if r.item == "5부위" else list(c.part.unique()) if r.item == "10부위" else [r.item]
    z = c[(c["view"] == v) & c.part.isin(ps)]
    check(f"부위 {r.item} {v} 10차", z.ape_c10.mean(), r.mape_ref)
    check(f"부위 {r.item} {v} 11차 후보", z.ape_cut11.mean(), r.mape_cand)
b = pd.read_csv(T / "predictions/behaviour_errors.csv.gz")
b = b[(b.goal >= "2022-01") & (b.goal <= "2026-11")].dropna()
for r in pd.read_csv(T / "results/behav_head.csv").itertuples():
    z = b[(b.target == r.target) & (b.h == r.h)]
    check(f"행동 {r.target} {r.h}달", z.ape_mix.mean(), r.mix)
bad = 0
for l in (T / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
    s, f = l.split("  ", 1)
    q = T / f
    bad += not q.exists() or hashlib.sha256(q.read_bytes()).hexdigest() != s
t = pd.DataFrame(rows, columns=["무엇", "다시 계산", "보고값", "판정"])
print(t[t["판정"] != "성공"].to_string() if (t["판정"] != "성공").any() else "불일치 없음")
print(f"숫자 {len(t)}개 가운데 성공 {(t['판정'] == '성공').sum()}개, 해시가 다른 파일 {bad}개")
raise SystemExit(int((t["판정"] != "성공").any() or bad > 0))
'''


def predictions(out: Path) -> None:
    out.mkdir()
    ape = lambda t, c: np.abs(np.expm1(t[c] - t.actual)) * 100
    keep = []
    for f in ("head_onion", "head_pork", "head_others"):
        t = pd.read_parquet(W / f"{f}.parquet")
        cols = [c for c in ("base", "sim", "A", "B", "C", "D", "E", "S", "F", "B_shuf") if c in t]
        z = pd.DataFrame({"item": t["item"], "origin": pd.to_datetime(t.origin).dt.date, "k": t.k, "goal": t.goal.astype(str), "actual_won": np.exp(t.actual)})
        for c in cols:
            z[f"pred_{c}"], z[f"ape_{c}"] = np.exp(t[c]), ape(t, c)
        meat = z["item"].isin(["pork", "beef"])
        if "pred_base" in z:
            z.loc[meat, "pred_base"] = np.nan
        o = pd.to_datetime(z.origin)
        hide = (z["item"] == "pork") & (((o >= "2019-07-01") & (o <= "2021-10-31")) | z.goal.between("2019-07", "2021-10"))
        z.loc[hide, ["actual_won", *[c for c in z if c.startswith("pred_")]]] = np.nan
        keep.append(z)
    pd.concat(keep).round(3).to_csv(out / "price_h1_h2.csv.gz", index=False)
    t = pd.read_parquet(W / "cut_head_pred.parquet")
    t["cut11"] = (t.ecm + t.st_stock) / 2
    z = t[["date", "part", "goal", "view"]].copy()
    for c in ("ecm", "c10", "cut11"):
        z[f"ratio_{c}"], z[f"ape_{c}"] = np.exp(t[c] - t.actual), ape(t, c)
    z.round(5).to_csv(out / "cuts.csv.gz", index=False)
    t = pd.read_parquet(W / "behav_head_pred.parquet")
    z = t[["target", "origin", "h", "goal"]].copy()
    for c in ("ly", "norm", "f_yoy", "ar", "beh", "beh_only", "mix"):
        z[f"ape_{c}"] = ape(t, c)
    z.round(4).to_csv(out / "behaviour_errors.csv.gz", index=False)
    t = pd.read_parquet(W / "ann_head_pred.parquet")
    z = t[["item", "cut", "month", "h"]].copy()
    for c in ("oper", "sim", "half", "anchor", "normal", "last_year"):
        z[f"ape_{c}"] = ape(t, c)
    z.round(4).to_csv(out / "annual_errors.csv.gz", index=False)
    t = pd.read_parquet(W / "spike_head_pred.parquet")
    t[["key", "date", "target", "goal", "side", "hit", "p10", "p11", "a10", "a11"]].round(5).to_csv(out / "spikes.csv.gz", index=False)
    shutil.copy(W / "parity_pred_full.parquet", out / "parity_before_full.parquet")
    shutil.copy(W / "parity_pred_live.parquet", out / "parity_before_live.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, required=True)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        top = Path(td) / NAME
        shutil.copytree(a.reports, top / "reports", ignore=shutil.ignore_patterns("*.zip", "*.html"))
        (top / "results").mkdir()
        for f in sorted(W.glob("*.csv")):
            if f.name not in SKIP:
                shutil.copy(f, top / "results" / f.name)
        predictions(top / "predictions")
        tar = subprocess.run(["git", "archive", "HEAD", "src", "tests", "scripts", "docs/research/round11", "pyproject.toml", "README.md", "AGENTS.md"], cwd=ROOT, capture_output=True, check=True).stdout
        tarfile.open(fileobj=io.BytesIO(tar)).extractall(top / "source", filter="data")
        rep = top / "reproduction"
        rep.mkdir()
        (rep / "recompute.py").write_text(CHECK, encoding="utf8")
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        (rep / "environment.txt").write_text(f"python {sys.version.split()[0]}\ncommit {head}\n\n" + subprocess.run([sys.executable, "-m", "pip", "freeze", "--exclude-editable"], capture_output=True, text=True).stdout, encoding="utf8")
        (rep / "MISSING_DATA.md").write_text("# 싣지 않은 자료\n\n| 자료 | 까닭 | 얻는 곳 |\n|---|---|---|\n" + "".join(f"| {x} | {y} | {z} |\n" for x, y, z in MISSING), encoding="utf8")
        (top / "README.md").write_text(f"""# FARMPRICE R11 묶음

먼저 `reports/FARMPRICE_R11_COMPREHENSIVE_REPORT.md`를 읽으세요.

| 폴더 | 내용 |
|---|---|
| reports | 보고서, 엑셀, 그림 |
| results | 모든 실험의 결과 표(CSV) |
| predictions | 개별 예측과 실제값, 또는 오차 |
| source | 코드와 시험(커밋 {head[:7]}). 가상 시장은 `scripts/research/r11/onion11.py`, `pork11.py` |
| reproduction | 다시 계산, 환경, 뺀 자료 |

## 다시 확인하기

1. `python reproduction/recompute.py`: 이 묶음만으로 주요 오차와 파일 해시를 확인합니다. pandas만 있으면 됩니다.
2. `cd source && pip install -e . && python -m pytest tests/test_research_r11.py`: 가상 시장의 시험을 돌립니다. 원자료가 없으면 자료가 필요한 시험은 건너뛰거나 실패합니다.
3. 처음부터 다시 하려면 원자료가 필요합니다. 실행 순서는 `source/docs/research/round11/RESEARCH_STATE.md`에 있습니다.
""", encoding="utf8")
        files = sorted(f for f in top.rglob("*") if f.is_file())
        (top / "SHA256SUMS.txt").write_text("\n".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(top)}" for f in files) + "\n", encoding="utf8")
        z = a.reports / f"{NAME}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as q:
            for f in [*files, top / "SHA256SUMS.txt"]:
                q.write(f, f.relative_to(td))
        print(z, round(z.stat().st_size / 1e6, 1), "MB", len(files) + 1, "개")


if __name__ == "__main__":
    main()
