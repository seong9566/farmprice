"""10차 결과를 외부 검토용 묶음(ZIP)으로 만들고, 묶음만으로 다시 계산해 본다.

    python scripts/research/r10/bundle10.py --w <작업 폴더> --home <정식 실행 폴더> --to <묶음을 둘 폴더>

45MB가 넘으면 둘로 나눈다(본 묶음 + 개별 예측). 같은 폴더에 풀면 하나가 된다. 싣지 않는 것과 까닭은 data/missing_data_report.csv.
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
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
from score10 import NAME, SIMPLE

ROOT = HERE.parents[2]
DOCS, TOP, LIMIT = ROOT / "docs/research/round10", "FARMPRICE_R10_REPORT_BUNDLE", 45_000_000
KMTA = {"pork": ("2019-07-01", "2021-10-31")}
OLD_AVG = ["normal", "last_year", "season_half", "season_full"]
MISSING = {
    "부분육 도매가 원값(다봄)": "축산물품질평가원 다봄 화면. 사전 승낙 없이 제3자에게 주지 않는 조건이라 뺌. 예측은 실제값에 대한 비율로만 실음. 화면을 저장해 inbox/parts에 넣으면 sources10.parts가 읽음. 자동 수집은 사이트가 막아 하지 않음",
    "전국 여섯 도매시장 일별 정산 물량": "aT 정산정보(공공데이터포털 15141809, 활용신청 필요). 재배포를 허락한 문구를 찾지 못해 뺌. 요약 표만 실음",
    "협회(KMTA) 일별 값과 그 값에서 온 줄": "재배포 조건 미확인. 돼지 2019-07~2021-10에 낸 예측의 가격과 돼지·한우의 평년·지난해·계절 열은 비우고 오차만 withheld_errors.csv.gz에 실음",
    "농업관측 월보 원문": "한국농촌경제연구원. aglook.krei.re.kr에서 다시 받음",
    "육류 판매량·소비자 구매 화면 값": "다봄. 위와 같은 조건이라 채점 결과만 실음",
    "도매가 원자료(aT 15156062)": "크기 때문에 다시 싣지 않음. 8차 묶음의 data/raw_kamis_wholesale 또는 공공데이터포털(무료, 활용신청)",
    "모델 파일": "크기(약 17MB) 때문에 뺌. engine10.py train이 원자료에서 같은 모델을 다시 만듦",
}
UNCHECKED = [  # (표, 까닭)
    ("econ10.csv", "가상 구매 모의. 부위는 다봄 원값이 필요하고 나머지는 source/r10/econ10.py로만 다시 만듦"), ("econ10_alarm.csv", "위와 같음"), ("market_share.csv", "정산 물량 원자료가 필요"), ("market_lead.csv", "정산 물량 원자료가 필요"), ("market_fc.csv", "정산 물량 원자료가 필요"), ("market_value.csv", "정산 물량 원자료가 필요"), ("supply_price.csv", "정산 물량 원자료가 필요"),
    ("supply_steps.csv", "정산 물량 원자료가 필요"), ("demand_fc.csv", "다봄 판매 자료가 필요"), ("demand_value.csv", "다봄 판매 자료가 필요"), ("cut_pass10.csv", "부분육 원값이 필요"), ("cut_lead10.csv", "부분육 원값이 필요"), ("head10_stale.csv", "여러 기간 예측을 날마다 이어야 하고 일별 원자료가 필요"), ("head10_bigerr.csv", "큰 오차 예고 확률은 싣지 않음"),
    ("head10_direction.csv", "과거 달별 기준 비율에 개발 기간 자료가 필요"), ("head10_spike_life.csv", "일별 원자료가 필요"), ("parity10.csv", "모델 파일이 필요"), ("dev10_*.csv", "개발 기간 개별 예측은 크기 때문에 뺌")]

RECOMPUTE = r'''"""묶음의 파일만으로 주요 숫자를 다시 계산한다.  python reproduction/recompute.py   (pandas, openpyxl만 필요)

숫자 하나마다 성공 / 불일치 / 누락(계산할 줄이 없음) / 검증 불가(까닭)로 나눈다. 빈 값은 절대 '성공'으로 세지 않는다.
결과: reproduction/recompute_result.csv(전체 목록), 화면에 건수. 불일치나 누락이 있으면 끝 코드 1.
"""
import hashlib
import json
import math
import re
from pathlib import Path

import pandas as pd

TOP = Path(__file__).resolve().parent.parent
D = TOP / "data"
out = []


def add(table, item, want, got, tol, how="개별 예측에서 계산"):
    if want is None or (isinstance(want, float) and math.isnan(want)):
        out.append((table, item, want, got, "검증 불가", "보고된 값이 비어 있음"))
    elif got is None or (isinstance(got, float) and math.isnan(got)):
        out.append((table, item, want, got, "누락", "계산할 줄이 없음"))
    else:
        out.append((table, item, want, got, "성공" if abs(want - got) <= tol else "불일치", how))


ape = lambda p, a: (p / a - 1).abs() * 100
DAYS = (5, 10, 15, 20, 25)
SIMPLE = ["now", "ma7", "ma30", "normal", "last_year", "season_half", "season_full"]
PREV = [*SIMPLE, "g8", "g8s", "lgbm", "ridge", "r9"]


def near(g, d):
    c = g[(g.date.dt.day <= d) & (g.date.dt.day >= d - 4)]
    return c[c.date == c.groupby(c.date.dt.to_period("M")).date.transform("max")]


def views(g, t):
    if t not in ("NM", "M2", "M3", "M6", "M12"):
        return {"all": g}
    m = g.date.dt.to_period("M")
    r = {"all": g, "d23": near(g, 23), "eom": g[g.date == g.groupby(m).date.transform("max")]}
    if t == "NM":
        r["first"] = g[g.date == g.groupby(m).date.transform("min")]
        r |= {f"d{d}": near(g, d) for d in DAYS}
    return r


# 1. 신규·품종 표
t = pd.read_csv(D / "head10_pool.csv")
rg = pd.read_csv(D / "head10_range.csv").query("space == 'pool'").set_index(["key", "target"])
sp = pd.read_csv(D / "head10_spike.csv").set_index(["key", "target", "side"])
cut = pd.read_csv(D / "spike_cut.csv").set_index("key").cut
hid = pd.read_csv(D / "withheld_errors.csv.gz")
for f in sorted(D.glob("pool_predictions_*.csv.gz")):
    p = pd.read_csv(f, parse_dates=["date"])
    for (key, target), g in p.groupby(["key", "target"]):
        rows = t[(t.key == key) & (t.target == target)]
        if key not in ("pork", "beef"):
            for view, q in views(g.dropna(subset=["c10", "r9"]), target).items():
                r = rows[rows["view"] == view]
                if r.empty:
                    continue
                r = r.iloc[0]
                q = q.dropna(subset=[c for c in PREV if q[c].notna().mean() > 0.9])
                for col, m in (("final_mape", r["final"]), ("best9_mape", r.best9), ("now_mape", "now")):
                    add("head10_pool.csv", f"{key}|{target}|{view}|{col}", r[col], ape(q[m], q.actual).mean() if len(q) else None, 0.02)
        z = g.dropna(subset=["lo80", "hi80"])
        if key == "pork" and target in ("M6", "M12"):
            out.append(("head10_range.csv", f"{key}|{target}|cov80", rg.loc[(key, target), "cov80"], None, "검증 불가", "2021-10까지 낸 예측은 재배포할 수 없어 빠져 있음"))
        elif (key, target) in rg.index:
            add("head10_range.csv", f"{key}|{target}|cov80", rg.loc[(key, target), "cov80"], ((z.actual >= z.lo80) & (z.actual <= z.hi80)).mean() * 100 if len(z) else None, 0.6)
        for side, col in (("up", "p_up"), ("dn", "p_dn")):
            if (key, target, side) in sp.index:
                a = g.dropna(subset=[col])
                y = a.actual / a.now - 1
                hit = y > cut[key] if side == "up" else y < -min(cut[key], 0.9)
                n1, n0 = int(hit.sum()), int((~hit).sum())
                auc = (a[col].rank()[hit].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else None
                add("head10_spike.csv", f"{key}|{target}|{side}|auc", sp.loc[(key, target, side), "auc"], auc, 0.003)
got = hid.groupby(["table", "key", "target", "view", "col"]).ape.mean()
for (tab, key, target, view, col), v in got[got.index.get_level_values(0) == "pool"].items():
    r = t[(t.key == key) & (t.target == target) & (t["view"] == view)]
    if len(r):
        add("head10_pool.csv", f"{key}|{target}|{view}|{col}", r[col].iat[0], v, 0.02, "오차 열에서 평균만 확인")

# 2. 기존 품목 표
o = pd.read_csv(D / "old_predictions.csv.gz")
t = pd.read_csv(D / "head10_old.csv")
for r in t.itertuples():
    q = o[(o["item"] == r.item) & (o.target == r.target)]
    if r.view == "eom":
        q = q[q.on == q.groupby("month").on.transform("max")]
    elif r.view != "all":
        q = q[q.on == int(r.view[1:])]
    for col, m in (("final_mape", r.final), ("best9_mape", r.best9), ("oper_mape", "base")):
        key = ("old", r.item, r.target, r.view, col)
        if key in got.index:
            add("head10_old.csv", "|".join(key[1:]), getattr(r, col), got[key], 0.02, "오차 열에서 평균만 확인")
        else:
            add("head10_old.csv", "|".join(key[1:]), getattr(r, col), ape(q[m], q.actual).mean() if len(q) else None, 0.02)

v = pd.read_csv(D / "vs_ops10.csv")
for r in v.itertuples():
    q = o[(o["item"] == r.item) & (o.target == r.target)]
    q = q[q.on == 23] if r.target == "NM" else q
    m = t[(t["item"] == r.item) & (t.target == r.target) & (t["view"] == ("d23" if r.target == "NM" else "all"))]["final"].iat[0]
    if r.item != "pork":
        add("vs_ops10.csv", f"{r.item}|{r.target}|final_mape", r.final_mape, ape(q[m], q.actual).mean() if len(q) else None, 0.02)
        add("vs_ops10.csv", f"{r.item}|{r.target}|oper_mape", r.oper_mape, ape(q["base"], q.actual).mean() if len(q) else None, 0.02)

# 3. 돼지 부위(실제값에 대한 비율)
c = pd.read_csv(D / "cuts_ratio.csv.gz")
five = ["삼겹살", "목심", "앞다리", "뒷다리", "등심"]
for r in pd.read_csv(D / "cutcmp10.csv").itertuples():
    q = c[c["view"] == r.view]
    q = q[q.part.isin(five)] if r.part.startswith("5") else q if r.part.startswith("10") else q[q.part == r.part]
    for m in ("last", "avg9", "avg9_knows_month", "c10"):
        add("cutcmp10.csv", f"{r.view}|{r.part}|{m}", getattr(r, m), (q[m] - 1).abs().mean() * 100 if len(q) else None, 0.02)

# 4. 실전 기록: 앞줄 해시와 채점 계산
price = pd.read_csv(D / "scored_predictions.csv").set_index(["forecast_id", "model"]).predicted.to_dict()
prev = ""
for x in map(json.loads, (TOP / "live/scores.jsonl").open(encoding="utf8")):
    if x["prev_hash"] != prev:
        out.append(("scores.jsonl", x["score_id"], None, None, "불일치", "앞줄 해시가 이어지지 않음"))
    prev = x["row_hash"]
    for m, v in x["ape"].items():
        p = price.get((x["forecast_id"], m))
        add("scores.jsonl", f"{x['forecast_id']}|{m}", v, abs(p / x["actual"] - 1) * 100 if p else None, 0.02, "예측과 정답에서 계산")

# 5. 엑셀, 보고서, CSV가 같은 숫자인가
num = lambda v: None if pd.isna(v) else float(v)
for name, sheet in (("existing", "첫 페이지(기존)"), ("new", "첫 페이지(신규)")):
    a, b = pd.read_csv(D / f"tables/{name}.csv"), pd.read_excel(next((TOP / "reports").glob("*RESULTS.xlsx")), sheet_name=sheet)
    for col in ("기존 운영 MAPE", "R1~R9 최고 MAPE", "R10 MAPE", "목표 MAPE"):
        for i in range(len(a)):
            if num(a[col][i]) is None and num(b[col][i]) is None:
                continue  # 둘 다 빈 칸(10차 후보 없음)은 숫자가 아니므로 세지 않는다
            add(f"엑셀 {sheet}", f"{a['품목'][i]}|{a['예측 기간'][i]}|{col}", num(a[col][i]), num(b[col][i]), 0.0006, "CSV와 엑셀 비교")
text = (next((TOP / "reports").glob("*COMPREHENSIVE_REPORT.md"))).read_text(encoding="utf8")
line = {}
for x in text.splitlines():
    f = [s.strip() for s in x.split("|")]
    if len(f) >= 14 and re.match(r"^(\d|다음|연간)", f[2]):
        line.setdefault((f[1], f[2]), f)
for name in ("existing", "new"):
    for r in pd.read_csv(D / f"tables/{name}.csv").to_dict("records"):
        f = line.get((r["품목"], r["예측 기간"]))
        for k, col in ((4, "R1~R9 최고 MAPE"), (5, "R10 MAPE")):
            if pd.isna(r[col]):
                continue
            add("보고서 첫 표", f"{r['품목']}|{r['예측 기간']}|{col}", r[col], float(f[k]) if f and re.match(r"^[\d.]+$", f[k]) else None, 0.0051, "CSV와 보고서 비교")

# 6. 파일 무결성
bad = []
for x in (TOP / "MANIFEST.sha256").read_text(encoding="utf8").splitlines() if (TOP / "MANIFEST.sha256").exists() else []:
    h, n = x.split("  ", 1)
    if not (TOP / n).exists() or hashlib.sha256((TOP / n).read_bytes()).hexdigest() != h:
        bad.append(n)

for x in pd.read_csv(D / "not_recomputed.csv").itertuples():
    n = sum(pd.read_csv(f).select_dtypes("number").count().sum() for f in D.glob(x.table))
    out.append((x.table, f"표 전체(숫자 {n}개)", None, None, "검증 불가", x.why))
r = pd.DataFrame(out, columns=["table", "item", "reported", "recomputed", "result", "note"])
r.to_csv(TOP / "reproduction/recompute_result.csv", index=False)
print(r.groupby(["table", "result"]).size().unstack(fill_value=0).to_string())
n = r.result.value_counts().to_dict()
print(f"\n대상 {len(r)}개: 성공 {n.get('성공', 0)}, 불일치 {n.get('불일치', 0)}, 누락 {n.get('누락', 0)}, 검증 불가 {n.get('검증 불가', 0)} / 무결성이 깨진 파일 {len(bad)}개 {bad[:5]}")
if len(x := r[r.result.isin(["불일치", "누락"])]):
    print(x.head(30).to_string())
raise SystemExit(1 if bad or n.get("불일치") or n.get("누락") else 0)
'''


def sig(x: pd.Series) -> np.ndarray:
    """유효숫자 다섯 자리(오차율에 0.01%p 안의 영향)."""
    v = x.to_numpy(float)
    with np.errstate(all="ignore"):
        k = np.power(10.0, 5 - np.ceil(np.log10(np.abs(v))))
    return np.round(v * k) / k


def pool(w: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    e = pd.read_parquet(w / "r10/pred10.parquet")
    from score10 import pool_rows, views

    e = pool_rows(w, e)
    e = e[(e.block >= "2022-01") & (e.block <= "2026-11") & e.y.notna() & e.c10.notna()]
    b = pd.read_parquet(w / "r10/bands10.parquet", columns=["key", "date", "target", "space", "lo80", "hi80"]).query("space == 'pool'").drop(columns="space")
    e["name"] = e.target.map(NAME)
    e = e.merge(b.rename(columns={"target": "name"}), on=["key", "date", "name"], how="left")
    risk = [pd.read_parquet(f, columns=["key", "date", "p_up", "p_dn"]).assign(target=f.stem) for f in sorted((w / "r10/risk").glob("*.parquet"))]
    e = e.merge(pd.concat(risk), on=["key", "date", "target"], how="left")
    meat, hid = e[e.key.isin(["pork", "beef"])], []
    t = pd.read_csv(w / "r10/head10_pool.csv").set_index(["key", "target", "view"])
    for (key, tg), g in meat[meat.r9.notna()].groupby(["key", "target"]):
        for view, q in views(g, tg).items():
            if (key, NAME[tg], view) not in t.index:
                continue
            r = t.loc[(key, NAME[tg], view)]
            q = q.dropna(subset=[c for c in [*SIMPLE, "g8", "g8s", "lgbm", "ridge", "r9"] if q[c].notna().mean() > 0.9])
            for col, m in (("final_mape", r["final"]), ("best9_mape", r.best9), ("now_mape", "now")):
                hid.append(pd.DataFrame({"table": "pool", "key": key, "target": NAME[tg], "view": view, "col": col, "ape": (np.abs(np.expm1(q[m] - q.y)) * 100).round(4)}))
    out = e[["key", "date", "block", "known"]].assign(target=e.name, now=sig(np.exp(e.now_level)), actual=sig(np.exp(e.now_level + e.y)))
    for c in [*[c for c in SIMPLE if c != "now"], "g8", "g8s", "lgbm", "ridge", "r9", "c10", "g10", "p10", "lo80", "hi80"]:
        out[c] = sig(np.exp(e.now_level + e[c]))
    out["p_up"], out["p_dn"] = e.p_up.round(7), e.p_dn.round(7)
    out.loc[out.key.isin(["pork", "beef"]), OLD_AVG] = np.nan
    a, z = KMTA["pork"]
    return out[~((out.key == "pork") & (out.date >= a) & (out.date <= z))], pd.concat(hid)


def old(w: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d, t = pd.read_parquet(w / "r10/old10_pred.parquet").query("period == 'head'"), pd.read_csv(w / "r10/head10_old.csv")
    from score10 import old_views

    d["g8b"] = (d.g8 + d.prior) / 2  # 8차 평균. 저장본에는 빠져 있어 같은 식으로 되살린다(재계산에서 표와 맞는지 확인)
    d["month"] = pd.to_datetime(d.date).dt.strftime("%Y-%m")
    hid = []
    for (item, name), g in d[d["item"] == "pork"].groupby(["item", "name"]):
        for view, q in old_views(g, name in ("NM", "M3", "M6"), name).items():
            r = t[(t["item"] == item) & (t.target == name) & (t["view"] == view)]
            if len(r):
                r = r.iloc[0]
                hid += [pd.DataFrame({"table": "old", "key": item, "target": name, "view": view, "col": col, "ape": (np.abs(np.expm1(q[m] - q.actual)) * 100).round(4)}) for col, m in (("final_mape", r["final"]), ("best9_mape", r.best9), ("oper_mape", "base"))]
    month = pd.to_datetime(d.date).dt.strftime("%Y-%m")
    out = d[["item", "date", "block", "on"]].assign(target=d.name, month=month)
    for c in ("now", "actual", "base", "prior", "r7_served", "g8", "g8b", "r9", "r9b", "c10", "g10", "p10", "last", "o10", "b10"):
        out[c] = sig(np.exp(d[c].astype(float)))
    a, z = KMTA["pork"]
    return out[~((out["item"] == "pork") & (pd.to_datetime(out.date) >= a) & (pd.to_datetime(out.date) <= z))], pd.concat(hid)


def live(home: Path, to: Path) -> None:
    """실전 기록 공개본: 부분육 가격은 현재가=100의 지수로 바꾼다. 원본의 해시를 함께 남긴다."""
    to.mkdir(parents=True, exist_ok=True)
    src = home / "ledger/forecasts.jsonl"
    with (to / "forecasts.jsonl").open("w", encoding="utf8") as h:
        for x in map(json.loads, src.open(encoding="utf8")):
            if x["kind"] == "cut":
                k = 100 / x["prices"]["now"]
                x["prices"] = {m: round(p * k, 2) for m, p in x["prices"].items()}
                x["current_price"], x["unit"] = 100.0, "지수(예측을 낸 때 아는 마지막 값 = 100)"
            h.write(json.dumps(x, ensure_ascii=False) + "\n")
    shutil.copy(home / "ledger/scores.jsonl", to / "scores.jsonl")
    for n in ("live_summary.csv", "live_waiting.csv"):
        shutil.copy(home / "reports" / n, to / n)
    (to / "ORIGINAL.sha256.json").write_text(json.dumps({"forecasts.jsonl(원본, 비공개)": hashlib.sha256(src.read_bytes()).hexdigest(), "scores.jsonl": hashlib.sha256((home / "ledger/scores.jsonl").read_bytes()).hexdigest()}, ensure_ascii=False, indent=1), encoding="utf8")


def pack(files: list[Path], base: Path, out: Path) -> float:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            z.write(p, p.relative_to(base))
    return out.stat().st_size / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--home", type=Path, required=True)
    ap.add_argument("--to", type=Path, required=True)
    a = ap.parse_args()
    w, top = a.w, a.to / TOP
    shutil.rmtree(top, ignore_errors=True)
    for n in ("reports", "data/tables", "live/earlier_rounds", "audit", "reproduction/tests", "reproduction/source"):
        (top / n).mkdir(parents=True)
    for f in (*DOCS.glob("*.md"), *DOCS.glob("*.xlsx")):
        shutil.copy(f, top / "reports" / f.name)
    shutil.copytree(DOCS / "charts", top / "reports/charts")
    shutil.copytree(DOCS / "audit", top / "audit", dirs_exist_ok=True)
    live(a.home, top / "live")
    shutil.copy(DOCS / "live/schedule.example.yml", top / "live/")
    for n in range(2, 10):
        for f in (DOCS.parent / f"round{n}").glob("*/forecasts.jsonl"):
            shutil.copy(f, top / f"live/earlier_rounds/round{n}_forecasts.jsonl")
    latest = pd.read_csv(a.home / "service/latest.csv")
    latest[latest.kind == "price"].to_csv(top / "live/latest_service.csv", index=False)
    for f in sorted((w / "r10").glob("*.csv")):
        if f.name not in ("parts.csv", "ecos.csv", "demand10.csv"):
            shutil.copy(f, top / "data" / f.name)
    for f in (w / "r10/tables").glob("*.csv"):
        shutil.copy(f, top / "data/tables" / f.name)
    for f in (w / "r8/spike_cut.csv", w / "base/series_meta.csv", w / "r9/definition9.csv", w / "r9/arrive_scores.csv", w / "r9/national_scores.csv", HERE / "choice10.csv", HERE / "keep10.csv"):
        shutil.copy(f, top / "data" / f.name)
    import types

    import live10

    r = live10.records(types.SimpleNamespace(forecasts=types.SimpleNamespace(rows=list)), DOCS.parent)
    ids = {json.loads(x)["forecast_id"] for x in (top / "live/scores.jsonl").open(encoding="utf8")}
    r = r[r.forecast_id.isin(ids)]
    pd.DataFrame([(i, m, v) for i, q, c in zip(r.forecast_id, r.prices, r.current) for m, v in {**q, "now_kept": c}.items()], columns=["forecast_id", "model", "predicted"]).to_csv(top / "data/scored_predictions.csv", index=False)
    p, h1 = pool(w)
    o, h2 = old(w)
    for t, g in p.groupby("target"):
        g.to_csv(top / f"data/pool_predictions_{t}.csv.gz", index=False)
    o.to_csv(top / "data/old_predictions.csv.gz", index=False)
    pd.concat([h1, h2]).to_csv(top / "data/withheld_errors.csv.gz", index=False)
    c = pd.read_parquet(w / "r10/cutcmp10_pred.parquet")
    for m in (ms := ["last", "season", "mix", "ecm", "avg9", "avg9_knows_month", "c10"]):
        c[m] = np.exp(c[m] - c.actual).round(5)
    c[["view", "part", *[k for k in ("date", "goal", "target") if k in c], *ms]].to_csv(top / "data/cuts_ratio.csv.gz", index=False)
    pd.DataFrame(MISSING.items(), columns=["file_or_data", "where_or_why"]).to_csv(top / "data/missing_data_report.csv", index=False)
    known = {"head10_pool.csv", "head10_old.csv", "head10_range.csv", "head10_spike.csv", "cutcmp10.csv", "vs_ops10.csv", "missing_data_report.csv", "scored_predictions.csv", "choice10.csv", "keep10.csv", "spike_cut.csv", "series_meta.csv", "definition9.csv", *(n for n, _ in UNCHECKED)}
    for f in sorted((top / "data").glob("*.csv")):  # 재계산 프로그램이 다루지 않는 표를 빠짐없이 '검증 불가'로 적는다
        if f.name not in known and not f.name.startswith("dev10_"):
            UNCHECKED.append((f.name, "이 프로그램이 다시 계산하지 않는 표(만드는 코드는 reproduction/source)"))
    UNCHECKED.append(("tables/varieties.csv", "head10_pool.csv에서 옮긴 표라 따로 세지 않음"))
    UNCHECKED.append(("tables/best_model.csv", "head10_pool.csv에서 옮긴 표라 따로 세지 않음"))
    pd.DataFrame(UNCHECKED, columns=["table", "why"]).to_csv(top / "data/not_recomputed.csv", index=False)
    for r in ("r7", "r8", "r9", "r10"):
        shutil.copytree(ROOT / f"scripts/research/{r}", top / f"reproduction/source/scripts/research/{r}", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "src", top / "reproduction/source/src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "tests/test_research_r10.py", top / "reproduction/tests/")
    if (w / "r10/log/tests.txt").exists():
        shutil.copy(w / "r10/log/tests.txt", top / "reproduction/tests/test_result.txt")
    (top / "reproduction/recompute.py").write_text(RECOMPUTE, encoding="utf-8")
    need = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "matplotlib", "lightgbm", "holidays", "openpyxl", "joblib", "requests", "pytest"]
    (top / "reproduction/requirements.txt").write_text("".join(f"{n}=={md.version(n)}\n" for n in need))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    (top / "reproduction/environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "commit": commit}, indent=1), encoding="utf-8")
    (top / "reproduction/README.md").write_text(
        "# 다시 계산하기\n\n- 묶음만으로: `python reproduction/recompute.py`(pandas와 openpyxl). 숫자마다 성공·불일치·누락·검증 불가를 `recompute_result.csv`에 적는다. 두 ZIP으로 나뉘어 있으면 같은 폴더에 모두 푼다.\n"
        "- `data/pool_predictions_<대상>.csv.gz`: 품목·품종 줄의 개별 예측과 실제(원). `block`은 정답의 달, `known`은 정답이 알려진 날, `c10`·`g10`·`p10`이 10차, `r9`가 9차, `lo80`·`hi80`이 80% 범위, `p_up`·`p_dn`이 급등·급락 확률.\n"
        "- `data/old_predictions.csv.gz`: 기존 여섯 품목. `base`는 운영 예측, `prior`는 1~7차 최고, `on`은 예측한 날(이번 달 며칠).\n- `data/cuts_ratio.csv.gz`: 돼지 부위 예측 ÷ 실제(1 = 정확).\n"
        "- 처음부터: `reports/RESEARCH_STATE.md`의 순서. 필요한 원자료와 받는 법은 `data/missing_data_report.csv`.\n", encoding="utf-8")
    done = subprocess.run([sys.executable, "reproduction/recompute.py"], cwd=top, capture_output=True, text=True, check=False)
    print(done.stdout[-6000:], done.stderr[-1500:])
    files = sorted(p for p in top.rglob("*") if p.is_file())
    (top / "MANIFEST.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(top).as_posix()}\n" for p in files if p.name != "recompute_result.csv"), encoding="utf-8")
    files.append(top / "MANIFEST.sha256")
    part = [p for p in files if p.name.startswith("pool_predictions_")]
    size = pack(files, a.to, a.to / f"{TOP}.zip")
    if size * 1e6 > LIMIT:
        big = sorted(part, key=lambda p: -p.stat().st_size)
        first, total = [], 0
        rest = sum(p.stat().st_size for p in files if p not in part)
        for p in big[::-1]:
            if rest + total + p.stat().st_size < LIMIT * 0.95:
                first.append(p)
                total += p.stat().st_size
        size = pack([p for p in files if p not in part or p in first], a.to, a.to / f"{TOP}.zip")
        print("둘째 묶음", round(pack([p for p in part if p not in first], a.to, a.to / f"{TOP}_PART2.zip"), 1), "MB")
    print(len(files), "files", round(size, 1), "MB")
    raise SystemExit(done.returncode)


if __name__ == "__main__":
    main()
