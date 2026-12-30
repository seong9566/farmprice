"""10차 운영 시스템: 수집 → 저장 → 품질 → 예측 → 기록 → 정답 → 채점 → 감시 → 서비스 출력. 한 폴더(home) 안에서 돈다.

    python scripts/research/r10/engine10.py init  --home H --baseline B [--history R]     # 빈 폴더에 과거 자료(원자료 폴더 B)와 과거 표본 밖 예측(R)을 들인다
    python scripts/research/r10/engine10.py train --home H                                # 모델 묶음을 만들고 건전성 검사를 지나면 쓰기 시작한다
    python scripts/research/r10/engine10.py run   --home H [--today 2026-12-29] [--offline]    # 하루 한 번. 끝 코드 0 정상, 2 일부 실패(예측은 냄), 3 성능 저하·자료 중단, 1 예측 못 냄
    python scripts/research/r10/engine10.py rollback --home H | status --home H | verify --home H

H의 구조
  baseline/   과거 원자료(바꾸지 않음, SHA256으로 확인)      store.sqlite   새로 받은 값(처음 값과 고쳐진 값 모두)
  history/    과거 표본 밖 예측(범위와 결합 무게를 구하는 데 씀)      models/<버전>/  모델 묶음과 manifest.json, models/ACTIVE 가 쓰는 버전
  ledger/     forecasts.jsonl, scores.jsonl(덧붙이기만)      service/       latest.json, latest.csv, status.json(화면·API가 읽는 곳)
  inbox/parts 사람이 저장한 다봄 화면(.html)      reports/       날마다의 품질·감시 결과
인증키는 환경변수 DATA_GO_KR_SERVICE_KEY(aT 15156062, 축평원 15058822)에서만 읽고 기록하지 않는다.
주소를 바꿔 시험할 때는 FARMPRICE_KAMIS_URL, FARMPRICE_EKAPE_URL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import traceback
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8"), str(HERE.parent / "r7"), str(ROOT / "src")]
import cut10 as K
import frame10 as F
import live10 as L
import model10 as M
import risk10 as R
import score10 as C
import series8 as S
import sources10 as X
from stale10 import DAYS, path
from store10 import Ledger, Store, locked

warnings.filterwarnings("ignore")
KST = timezone(timedelta(hours=9))
CODE = ("frame10.py", "model10.py", "score10.py", "risk10.py", "cut10.py", "stale10.py", "engine10.py", "live10.py", "sources10.py", "store10.py", "parts10.py", "cutcmp10.py", "direction10.py")
OLD_OPS = {"onion": ("crops", "onion"), "clove": ("crops", "garlic"), "apple": ("fruit", "apple"), "pear": ("fruit", "pear"), "beef": ("livestock", "beef"), "pork": ("livestock", "pork")}
VARIETY_MONTHS = {"apple": (8, 9, 10), "pear": (8,)}  # 운영 값의 품종이 후지·신고가 아닌 달
RISK_T = ("d7", "d30", "m1")
KEEP = {(r.key, r.target_name): r.serve for r in pd.read_csv(HERE / "keep10.csv").itertuples()}  # 10차 최종이 운영 방식보다 나빴던 칸
FLAT = np.log(1.03)  # 이보다 적게 움직이면 보합
WHY = {"최근 움직임": ("chg", "vs_ma", "vol30", "nobs60", "gap"), "지난 해들의 같은 시기": ("U", "N_gap", "L_gap", "norm_dev", "yoy", "in_season", "sin", "cos"), "이번 달 평균과의 차이·요일": ("mtd_gap", "dom", "dow"),
       "다른 품목의 움직임": ("cat_", "all_"), "등급·지역 가격 차이": ("mid_", "spread", "seoul"), "명절까지 남은 날": ("to_fest", "from_fest"), "도축 마릿수": ("heads",)}
ALL_YEAR = ("onion", "clove", "beef", "pork")  # 한 해 내내 조사하는 주요 품목. 끊기면 언제나 '중단'
REST = {"apple": (8, 9, 10), "pear": (8, 9, 10)}  # 해마다 조사가 쉬는 달(2018~2026년). 다른 달에 끊기면 '중단'
STAPLE = {"양파", "깐마늘(국산)", "사과", "배"}  # 원천이 살아 있으면 꼭 있어야 할 품목
MAX_GAP = 15  # 45일 예측까지 있으므로 30일 뒤를 말할 수 있는 가장 묵은 자료


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_version() -> str:
    h = hashlib.sha256()
    for n in (*CODE, "choice10.csv", "keep10.csv"):
        h.update((HERE / n).read_bytes())
    for p in (HERE.parent / "r8/frame8.py", HERE.parent / "r8/series8.py", HERE.parent / "r8/model8.py", HERE.parent / "r9/frame9.py", HERE.parent / "r9/model9.py", HERE.parent / "r9/cuts9.py"):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(p)


def short(o) -> str:
    return hashlib.sha256(json.dumps(o, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()[:8]


def dump(o) -> str:
    return json.dumps(o, ensure_ascii=False, indent=1, default=lambda v: None if v is pd.NaT else str(v))


def reasons(b: M.Bundle, q: pd.DataFrame) -> list[list[str]]:
    """나무 모델이 이 예측을 평소보다 올리거나 내린 까닭 셋(SHAP). 나머지 셋 모델의 몫은 담지 않는다."""
    c = pd.DataFrame(b.m["lgb"].predict(b.x(q), pred_contrib=True)[:, : len(M.COLS)], columns=M.COLS)
    group = lambda n: next((k for k, v in WHY.items() if n in v or any(len(x) > 2 and n.startswith(x) for x in v)), "그 밖")
    g = c.T.groupby([group(n) for n in M.COLS]).sum().T
    return [[f"{k} {'↑' if r[k] > 0 else '↓'}" for k in r.abs().sort_values(ascending=False).index[:3] if abs(r[k]) > 0.02] for _, r in g.iterrows()]


class Engine:
    def __init__(self, home: Path, now: datetime | None = None, replay: bool = False):
        """replay: 지난(또는 앞선) 날짜로 돌리는 되짚기·시험. 기록에 replay 표시가 남고 실전 성적에 들어가지 않는다."""
        self.replay = replay
        self.home, self.now = home, now or datetime.now(KST)
        self.today = pd.Timestamp(self.now.date())
        self.stamp = self.now.isoformat(timespec="seconds")
        self.store = Store(home / "store.sqlite")
        self.forecasts, self.scores = Ledger(home / "ledger/forecasts.jsonl", "forecast_id"), Ledger(home / "ledger/scores.jsonl", "score_id")
        self.steps: list[dict] = []
        self.why: dict = {}
        self.tail: list[pd.DataFrame] = []

    # ------------------------------------------------------------ 처음 설치
    def init(self, base: Path, history: Path | None) -> dict:
        b = self.home / "baseline"
        if (b / "SHA256.json").exists():
            raise SystemExit("이미 설치된 폴더다")
        (b / "kamis").mkdir(parents=True, exist_ok=True)
        for f in sorted((base / "raw/kamis_wholesale_all").glob("*.csv.gz")):
            shutil.copy(f, b / "kamis" / f.name)
        s = pd.read_parquet(base / "series8.parquet")
        s[s.key.isin(["beef", "pork"])].to_parquet(b / "live.parquet")
        shutil.copy(base / "series_meta.csv", b / "meta.csv")
        shutil.copy(base / "spike_cut.csv", b / "spike_cut.csv")
        if (base / "parts.csv").exists():
            p = pd.read_csv(base / "parts.csv", dtype={"grade": str})
            d = pd.DataFrame({"series": p.species + "|" + p.grade + "|" + p.part + "|" + p.freq, "day": p.start.astype(str), "value": p.won.astype(float), "extra": np.nan})
            for seen, g in d.groupby(p.seen_at if "seen_at" in p else pd.Series(self.stamp, d.index)):
                self.store.add("parts", g, str(seen))
        write(b / "SHA256.json", dump({str(f.relative_to(b)): sha(f) for f in sorted(b.rglob("*")) if f.is_file()}))
        if history:
            h = self.home / "history"
            h.mkdir(exist_ok=True)
            for n in ("oos.parquet", "backtest_mape.csv", "stale_ratio.csv", "old_band.csv", "tracks.csv"):
                if (history / n).exists():
                    shutil.copy(history / n, h / n)
            write(h / "SHA256.json", dump({f.name: sha(f) for f in sorted(h.iterdir()) if f.name in ("oos.parquet", "backtest_mape.csv", "stale_ratio.csv", "old_band.csv")}))
        (self.home / "inbox/parts").mkdir(parents=True, exist_ok=True)
        return {"kamis_files": len(list((b / "kamis").glob("*"))), "live_days": int((s.key == "pork").sum())}

    def check_baseline(self) -> None:
        b = self.home / "baseline"
        for n, h in json.loads((b / "SHA256.json").read_text()).items():
            if sha(b / n) != h:
                raise RuntimeError(f"과거 원자료 {n}이 바뀌었다")
        h = self.home / "history"
        for n, v in (json.loads((h / "SHA256.json").read_text()) if (h / "SHA256.json").exists() else {}).items():
            if not (h / n).exists() or sha(h / n) != v:
                raise RuntimeError(f"과거 예측 파일 {n}이 바뀌었다")
        cache, mark = self.home / "baseline_rows.parquet", self.home / "baseline_rows.sha256"
        if cache.exists() and (not mark.exists() or mark.read_text() != sha(cache)):
            cache.unlink()  # 원자료에서 다시 만든다
        for led in (self.forecasts, self.scores):  # 기록 파일을 통째로 지우거나 짧게 바꿔 쓴 것
            seen = self.store.db.execute("select max(cast(detail as integer)) from runs where step=?", (f"ledger:{led.path.name}",)).fetchone()[0] or 0
            if len(led.rows()) < seen:
                raise RuntimeError(f"{led.path.name}이 {seen}줄보다 짧아졌다")

    # ------------------------------------------------------------ 수집
    def collect(self, session=None, tries: int = 4, wait: float = 1.0) -> dict:
        """원천마다 따로. 실패한 원천은 적어 두고 가진 자료로 계속한다."""
        key = os.environ.get("DATA_GO_KR_SERVICE_KEY", "")
        if session is None:
            import requests

            session = requests.Session()
        end, out = self.today.date(), {}
        first = {}
        for src, fallback in (("kamis", self.last_file_day()), ("auction", pd.read_parquet(self.home / "baseline/live.parquet", columns=["date"]).date.max().date())):
            seen = self.store.last_day(src)
            first[src] = (date.fromisoformat(seen) if seen else fallback) - timedelta(days=X.OVERLAP)
        got = self.store.read("kamis")
        if len(got):  # 원천 일부(부류 하나)만 비었던 구간을 메운다: 주요 품목 가운데 가장 뒤처진 날부터
            name = got.series.str.split("|").str[1]
            behind = got[name.isin(STAPLE)].groupby(name).day.max()
            if len(behind):
                first["kamis"] = max(min(first["kamis"], date.fromisoformat(behind.min()) - timedelta(days=3)), end - timedelta(days=90))
        jobs = {"kamis": lambda: X.kamis(session, key, first["kamis"], end, os.environ.get("FARMPRICE_KAMIS_URL", X.KAMIS_URL), tries, wait),
                "auction": lambda: X.auction(session, key, first["auction"], end, os.environ.get("FARMPRICE_EKAPE_URL", X.EKAPE), tries, wait)}
        for src, fn in jobs.items():
            try:
                if not key:
                    raise PermissionError("인증키(DATA_GO_KR_SERVICE_KEY)가 없다")
                d = fn()
                bad = self.odd(src, d)
                r = self.store.add(src, d[~bad], self.stamp)
                lack = self.behind(src, d, end) if len(pd.bdate_range(first[src], end - timedelta(days=1))) >= 7 else []
                out[src] = {"status": "ok" if not lack else "failed" if d.empty else "partial", **({"missing": lack, "error": "올 때가 된 자료가 없다"} if lack else {}), **r, "held_back": int(bad.sum()), "from": str(first[src]), "to": str(end)}
            except Exception as e:  # noqa: BLE001
                text = f"{type(e).__name__}: {str(e)[:160]}"
                out[src] = {"status": "schema_changed" if isinstance(e, X.SchemaChanged) else "failed", "error": text.replace(key, "***") if key else text}
        try:
            d, bad = X.parts(self.home / "inbox/parts", self.store.read("parts"), min(self.today, pd.Timestamp(datetime.now(KST).date())) if not self.replay else self.today)
            out["parts"] = {"status": "failed" if bad else "ok" if len(d) else "empty", **self.store.add("parts", d, self.stamp), "unread": bad}
        except Exception as e:  # noqa: BLE001
            out["parts"] = {"status": "failed", "error": f"{type(e).__name__}: {str(e)[:160]}"}
        return out

    def behind(self, src: str, d: pd.DataFrame, end: date) -> list[str]:
        """열흘 동안(연휴보다 길다) 새 값이 하나도 없는 주요 품목과 조사 도시. 응답이 왔어도 새 날이 없으면 여기에 걸린다."""
        have = pd.concat([d[["series", "day"]], self.store.read(src)[["series", "day"]]])
        new, was = have[have.day >= str(end - timedelta(days=10))], have[have.day >= str(end - timedelta(days=60))]
        if src == "auction":
            return sorted({"beef", "pork"} - set(new.series))
        part = lambda x, i: set(x.series.str.split("|").str[i])
        rest = {n for n, k in (("사과", "apple"), ("배", "pear")) if end.month in REST[k]}
        return sorted((STAPLE - rest - part(new, 1)) | {f"도시 {c}" for c in part(was, 0) - part(new, 0)})

    def last_file_day(self) -> date:
        f = sorted((self.home / "baseline/kamis").glob("*.csv.gz"))
        last = max(f, key=lambda p: p.name[:4]).name[:4]
        return max(pd.to_datetime(pd.read_csv(p, dtype=str, usecols=["exmn_ymd"]).exmn_ymd).max() for p in f if p.name.startswith(last)).date()

    def odd(self, src: str, d: pd.DataFrame) -> pd.Series:
        """단위 착오로 보이는 값(그 줄의 최근 중앙값에서 5배 넘게 벗어남)과 앞날 날짜는 넣지 않고 품질 보고에 남긴다."""
        if d.empty:
            return pd.Series(False, d.index)
        ref = d.groupby("series").value.transform("median")
        old = self.store.read(src)
        if len(old):
            m = old.groupby("series").value.apply(lambda s: s.tail(60).median())
            ref = d.series.map(m).fillna(ref)
        far = (d.value / ref).pipe(np.log)
        keeps = (far.abs() > np.log(5)).groupby([d.series, np.sign(far)]).transform("sum") >= 2  # 이틀 넘게 이어지면 착오가 아니라 새 가격이다
        bad = ((far.abs() > np.log(5)) & ~keeps) | (d.day > str(self.today.date()))
        if bad.any():
            write(self.home / f"reports/held_{src}_{self.today.date()}.csv", d[bad].to_csv(index=False))
        return bad

    # ------------------------------------------------------------ 줄과 특징
    def series(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        b = self.home / "baseline"
        cache = self.home / "baseline_rows.parquet"
        if not cache.exists():
            S.load(b / "kamis")[["sgg_cd", "item_nm", "vrty_nm", "grd_nm", "unit", "unit_sz", "date", "p"]].to_parquet(cache)
            write(self.home / "baseline_rows.sha256", sha(cache))
        raw = pd.read_parquet(cache)
        new = self.store.read("kamis")
        if len(new):
            q = X.kamis_frame(new)
            k = ["sgg_cd", "item_nm", "vrty_nm", "grd_nm", "date"]
            raw = pd.concat([raw, q[raw.columns.intersection(q.columns)]], ignore_index=True)
            raw["unit_sz"] = pd.to_numeric(raw.unit_sz)
            raw = raw.drop_duplicates([*k, "unit", "unit_sz"], keep="last").reset_index(drop=True)
        load, S.load = S.load, lambda _: raw
        try:
            s, m = S.build(None)
        finally:
            S.load = load
        live, meta = pd.read_parquet(b / "live.parquet"), pd.read_csv(b / "meta.csv")
        a = self.store.read("auction")
        parts = [s]
        for item, g in live.groupby("key"):
            q = a[a.series == item].assign(date=lambda t: pd.to_datetime(t.day))
            usual = g.sort_values("date").heads.tail(60).median()
            q = q[q.extra >= 0.2 * usual]  # 거래가 거의 없던 날의 값은 뺀다(과거 자료와 같은 규칙)
            fresh = pd.DataFrame({"key": item, "date": q.date, "x": np.log(q.value.astype(float)), "heads": q.extra.astype(float)})
            parts.append(pd.concat([g[~g.date.isin(fresh.date)], fresh]).sort_values("date") if len(fresh) else g)
        s = pd.concat(parts, ignore_index=True)
        s = s[s.date < self.today]  # 발행일 당일의 값은 아직 공개 전으로 본다
        return s, pd.concat([m, meta[meta.key.isin(["beef", "pork"])]], ignore_index=True)

    def quality(self, s: pd.DataFrame) -> pd.DataFrame:
        """줄마다 상태. 쉰 날(주말·공휴일)은 빼고 센다."""
        import holidays

        off = holidays.KR(years=range(self.today.year - 1, self.today.year + 1))
        rows = []
        for key, g in s.groupby("key"):
            x = g.set_index("date").x.sort_index()
            last = x.index[-1]
            due = [d for d in pd.bdate_range(last + pd.Timedelta(days=1), self.today - pd.Timedelta(days=1)) if d not in off]
            step = x.diff().abs()
            usual, recent = step.iloc[-250:].median() + 1e-4, step.iloc[-3:].max()
            span = [d for d in pd.bdate_range(max(x.index[0], last - pd.Timedelta(days=28)), last) if d not in off]
            age = (self.today - last).days
            odd = recent > max(12 * usual, 0.35)
            rests = key not in ALL_YEAR and self.today.month in REST.get(key, range(1, 13))
            state = "비출하기" if age > 45 and rests else "중단" if age > MAX_GAP else "급변 직후" if odd else "묵음" if len(due) > 2 else "정상"
            rows.append({"key": key, "observed_at": str(last.date()), "age_days": age, "missed_surveys": len(due), "missing_28d": len(span) - int(x.index.isin(span).sum()), "last_jump_pct": np.expm1(recent) * 100, "state": state})
        return pd.DataFrame(rows).set_index("key")

    # ------------------------------------------------------------ 모델 묶음
    def frame(self, s: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
        F.F.weather = lambda _: pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
        f = F.F.build(s, m, None).reset_index(drop=True)
        f = F.F9.year_ahead(f, s)
        own = [F.own_features(g.set_index("date").x).assign(key=k).rename_axis("date").reset_index() for k, g in s.groupby("key", sort=False)]
        f = f.merge(pd.concat(own), on=["key", "date"], how="left")
        return f

    def train(self, targets=M.TARGETS, threads: int = int(os.environ.get("FARMPRICE_THREADS", "4"))) -> str:
        """지금까지 공개된 정답으로 배운다. 검사를 지난 묶음만 ACTIVE가 된다."""
        s, m = self.series()
        f = self.frame(s, m)
        base = ver = f"{self.today:%Y%m%d}-{code_version()[:6]}"
        while (self.home / "models" / ver).exists():  # 있는 묶음은 덮어쓰지 않는다
            ver = f"{base}.{int(ver.split('.')[1]) + 1 if '.' in ver else 2}"
        d = self.home / "models" / f"new-{ver}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        info = {}
        old = self.history_oos()
        cut = pd.read_csv(self.home / "baseline/spike_cut.csv", index_col=0).cut.to_dict()
        for t in targets:
            q = M.table(f, t)
            a = q[q.y.notna() & (q.known < self.today)]
            b = M.Bundle(t, threads, experts=(*M.EXPERTS, "grp")).fit(a)
            joblib.dump(b, d / f"{t}.joblib", compress=3)
            info[t] = {"rows": b.trained_rows, "until": b.trained_until}
            if t in RISK_T and old is not None:
                o = old[old.target == t][["key", "date", *M.EXPERTS]]
                r = q.merge(f[["key", "date", *RISK_COLS]], on=["key", "date"], how="left").merge(o.assign(c10=o[list(M.EXPERTS)].mean(axis=1))[["key", "date", "c10"]], on=["key", "date"])
                r = r[r.key.isin(cut) & r.c10.notna() & r.y.notna() & (r.known < self.today)]
                joblib.dump(R.Risk([*M.COLS, *RISK_COLS], cut, threads).fit(r), d / f"risk_{t}.joblib", compress=3)
        problems = self.sane(d, f, targets)
        write(d / "manifest.json", dump({"version": ver, "made_at": self.stamp, "code": code_version(), "data_until": s.date.max().date(), "targets": info, "problems": problems, "files": {p.name: sha(p) for p in sorted(d.glob("*.joblib"))}}))
        if problems:
            d.rename(self.home / "models" / f"rejected-{ver}-{datetime.now(KST):%H%M%S%f}")
            raise RuntimeError(f"새 묶음 {ver}이 검사에 걸려 쓰지 않는다: {problems}")
        d.rename(self.home / "models" / ver)
        self.activate(ver, "train")
        return ver

    def sane(self, d: Path, f: pd.DataFrame, targets) -> list[str]:
        """값이 비지 않고, 최근 60일 예측이 지금 쓰는 묶음과 크게 다르지 않은가."""
        out, cur = [], self.active()
        recent = f[f.date >= f.date.max() - pd.Timedelta(days=60)]
        for t in targets:
            q = M.table(recent, t)
            p = joblib.load(d / f"{t}.joblib").predict(q)[list(M.EXPERTS)].mean(axis=1)
            if p.isna().mean() > 0.2 or p.abs().max() > 3:
                out.append(f"{t}: 빈 값 {p.isna().mean():.0%}, 가장 큰 변화 {p.abs().max():.2f}")
            elif cur and (self.home / f"models/{cur}/{t}.joblib").exists():
                o = joblib.load(self.home / f"models/{cur}/{t}.joblib").predict(q)[list(M.EXPERTS)].mean(axis=1)
                if (p - o).abs().median() > 0.10:
                    out.append(f"{t}: 쓰던 모델과 중앙값 {(p - o).abs().median():.1%} 차이")
        return out

    def active(self) -> str | None:
        p = self.home / "models/ACTIVE"
        return p.read_text().strip() if p.exists() else None

    def activate(self, ver: str, why: str) -> None:
        for n, h in json.loads((self.home / f"models/{ver}/manifest.json").read_text())["files"].items():
            if sha(self.home / f"models/{ver}/{n}") != h:
                raise RuntimeError(f"모델 파일 {ver}/{n}이 바뀌었다")
        with (self.home / "models/HISTORY.jsonl").open("a", encoding="utf8") as h:
            h.write(json.dumps({"at": self.stamp, "from": self.active(), "to": ver, "why": why}, ensure_ascii=False) + "\n")
        write(self.home / "models/ACTIVE", ver)

    def rollback(self) -> str:
        """지금 쓰는 묶음 바로 전에 쓰던 묶음으로 돌아간다."""
        h = [json.loads(x) for x in (self.home / "models/HISTORY.jsonl").open(encoding="utf8")]
        cur = self.active()
        prev = next((r["from"] for r in reversed(h) if r["why"] == "train" and r["to"] == cur and r["from"] and r["from"] != cur), None)  # 되돌리기 기록은 건너뛴다: 두 번 하면 더 옛 묶음으로
        if not prev:
            raise SystemExit("돌아갈 이전 묶음이 없다")
        self.activate(prev, "rollback")
        return prev

    def load_models(self) -> tuple[str, dict, dict]:
        ver = self.active()
        if not ver:
            raise RuntimeError("쓸 모델 묶음이 없다. train을 먼저 돌린다")
        d = self.home / "models" / ver
        man = json.loads((d / "manifest.json").read_text())
        for n, h in man["files"].items():
            if sha(d / n) != h:
                raise RuntimeError(f"모델 파일 {n}이 바뀌었다")
        if pd.Timestamp(man["data_until"]) >= self.today:
            raise RuntimeError(f"모델 {ver}은 발행일 뒤의 자료까지 배웠다. 이 날짜의 예측을 만들지 않는다")
        get = lambda p: joblib.load(p)
        return ver, {p.stem: get(p) for p in d.glob("[dam]*.joblib")}, {p.stem[5:]: get(p) for p in d.glob("risk_*.joblib")}

    def history_oos(self) -> pd.DataFrame | None:
        """과거 표본 밖 예측 + 실전에서 날마다 쌓은 예측(범위와 무게를 앞으로도 새 정답으로 고친다)."""
        p, q = self.home / "history/oos.parquet", self.home / "history/oos_live.csv"
        if not p.exists():
            return None
        d = pd.read_parquet(p)
        if q.exists():
            n = pd.read_csv(q, parse_dates=["date"])
            n = n[(n.date < self.today) & (n.date > d.date.max())].drop_duplicates(["key", "date", "target"], keep="first")
            d = pd.concat([d, n[d.columns]], ignore_index=True)
        return d

    def keep_oos(self) -> int:
        n = pd.concat(self.tail, ignore_index=True)
        p = self.home / "history/oos_live.csv"
        if p.exists():
            old = pd.read_csv(p, usecols=["key", "date", "target"])
            seen = set(zip(old.key, old.date, old.target))
            n = n[[(k, d, t) not in seen for k, d, t in zip(n.key, n.date, n.target)]]
        n.to_csv(p, mode="a", header=not p.exists(), index=False, float_format="%.6f")
        return len(n)

    # ------------------------------------------------------------ 예측
    def predict(self, s: pd.DataFrame, meta: pd.DataFrame, st: pd.DataFrame) -> tuple[list[dict], dict]:
        ver, models, risk = self.load_models()
        f = self.frame(s, meta)
        choice = pd.read_csv(HERE / "choice10.csv")
        pool, old = (choice[choice.space == k].set_index(["key", "target"]).final for k in ("pool", "old"))
        hist = self.history_oos()
        now, val, band, prob = {}, {}, {}, {}
        for t, b in models.items():
            q = M.table(f, t)
            tail = q[q.date == q.groupby("key").date.transform("max")].reset_index(drop=True)
            p = b.predict(tail)
            tail = tail.join(p)
            self.tail.append(tail[["key", "cat", "date", "target", *M.EXPERTS, "grp"]].assign(date=tail.date.dt.strftime("%Y-%m-%d")))
            tail["c10"] = tail[list(M.EXPERTS)].mean(axis=1)
            tail["g10"] = np.where(tail.grp.notna(), (tail.c10 + tail.grp) / 2, tail.c10)
            tail["p10"] = tail.c10
            h = None
            if hist is not None:
                h = hist[hist.target == t].drop(columns=["y", "known"], errors="ignore").merge(q[["key", "date", "y", "known", *[c for c in C.SIMPLE if c != "now"], "now"]], on=["key", "date"], how="inner", suffixes=("_h", ""))
                h = h[h.known < self.today]
                h["c10"] = h[list(M.EXPERTS)].mean(axis=1)
                if t in ("m2", "m3", "m6", "m12"):
                    x = h[[*[c for c in C.SIMPLE], *M.EXPERTS]].assign(now=0.0, c10=h.c10)
                    err = pd.DataFrame(np.abs(np.exp(x.sub(h.y, axis=0)) - 1), h.index)
                    w = C.weights(err, h, h.c10, self.today.year)
                    if w is not None:
                        z = tail[[*[c for c in C.SIMPLE], *M.EXPERTS]].assign(now=0.0, c10=tail.c10)
                        tail["p10"] = C.apply_weights(z, w, tail.key, tail.c10)
            name = tail.key.map(lambda k, t=t: pool.get((k, C.NAME.get(t, t.upper())), "g10" if k in ("beef", "pork") else "c10"))
            tail["final"] = np.select([name == c for c in ("g10", "p10", "season_half")], [tail.g10, tail.p10, tail.season_half], tail.c10)
            why = reasons(b, tail)
            for r in tail.itertuples():
                now[r.key] = (r.now, r.date)
                self.why[r.key, t] = why[r.Index]
                val.setdefault(r.key, {})[t] = {"c10": r.c10, "g10": r.g10, "p10": r.p10, "final": r.final}
            if h is not None and t in C.NAME:
                h["g10"] = np.where(h.grp.notna(), (h.c10 + h.grp) / 2, h.c10)
                h["p10"] = C.weighted(h.assign(now=0.0), h.c10.astype(float)) if t in ("m2", "m3", "m6", "m12") else h.c10
                use = {k: "now" if KEEP.get((k, t)) == "now" else n for k, n in zip(tail.key, name)}  # 이용자가 받는 값의 과거 오차로 폭을 구한다(운영 값은 old_band)
                p = h.c10.copy()
                for n in ("g10", "p10", "season_half", "now"):
                    p = p.where(h.key.map(use) != n, 0.0 if n == "now" else h[n])
                band[t] = self.bands(q, h.assign(p=p), t)
            if t in risk:
                g = tail[tail.key.isin(risk[t].cut)].merge(f[["key", "date", *RISK_COLS]], on=["key", "date"], how="left")
                prob[t] = g[["key"]].join(risk[t].predict(g)).set_index("key")
        return self.rows(val, now, band, prob, st, meta, old, ver, s)

    def bands(self, q: pd.DataFrame, h: pd.DataFrame, t: str) -> pd.DataFrame:
        """줄마다 지금의 80·50·90% 폭(로그, 가운데 값에서). 과거 시험(risk10.bands)과 같은 함수로 최근 13달을 이어 구한다."""
        q = q[["key", "date", "now"]].sort_values(["key", "date"]).reset_index(drop=True)
        q["scale"] = R.scales(q)
        d = h.merge(q[["key", "date", "scale"]], on=["key", "date"])
        d = d[d.p.notna() & (d.date >= self.today - pd.DateOffset(years=R.YEARS + 1))]
        end = d.date.max()
        live = q[q.date == q.groupby("key").date.transform("max")].assign(p=0.0, y=np.nan, known=pd.NaT)
        live["cat"] = live.key.map(d.drop_duplicates("key").set_index("key")["cat"])
        d = pd.concat([d[["key", "cat", "date", "known", "y", "p", "scale", "now"]], live[live["cat"].notna() & (live.date > end - pd.Timedelta(days=400))].assign(date=self.today)])
        b = R.bands(d, first=str((self.today - pd.DateOffset(months=13)).to_period("M")))
        b = b[b.date == self.today].set_index("key")
        return b[[f"{a}{lv}" for lv in R.LEVELS for a in ("lo", "hi")]]

    def tracks(self) -> dict:
        """그날 하루만 쓰는 바깥 모델의 값(tracks10.py). 발행일이 다르면 쓰지 않는다."""
        p = self.home / "history/tracks.csv"
        if not p.exists():
            return {}
        d, out = pd.read_csv(p), {}
        for r in d[d.issued == str(self.today.date())].itertuples():
            out.setdefault((r.series, r.target_name), {})[r.model] = (float(r.price), r.observed_at)
        return out

    def past(self) -> dict:
        p = self.home / "history/backtest_mape.csv"
        return pd.read_csv(p).set_index(["series", "target_name"]).mape.to_dict() if p.exists() else {}

    def stale(self):
        """자료가 묵은 날수만큼 과거 오차가 커진 배율(setup10이 2022~2026년 과거 시험에서 구한 가운데 값)."""
        p = self.home / "history/stale_ratio.csv"
        d = pd.read_csv(p).set_index(["target_name", "gap_days"]).ratio.to_dict() if p.exists() else {}
        return lambda t, gap: float(d.get((t, min(gap, 15)), 1.0))

    def old_band(self) -> dict:
        p = self.home / "history/old_band.csv"
        if not p.exists():
            return {}
        return {(r.key, r.target): {lv: (getattr(r, f"lo{lv}"), getattr(r, f"hi{lv}")) for lv in R.LEVELS} for r in pd.read_csv(p).itertuples()}

    def ops(self) -> dict:
        """운영 화면의 월 예측(원). (줄, 달) → 가격."""
        o = X.ops(ROOT / "web/data")
        out = {}
        for key, (folder, item) in OLD_OPS.items():
            q = o[(o.folder == folder) & (o["item"] == item)] if len(o) else o
            if "market" in q and len(q) and q.market.notna().any():
                q = q[q.market.fillna("wholesale") == "wholesale"]
            out |= {(key, m): float(v) for m, v in zip(q.month, q.mid)} if len(q) else {}
        return out

    def rows(self, val, now, band, prob, st, meta, old, ver, s) -> tuple[list[dict], dict]:
        ko, unit = meta.set_index("key").ko, meta.set_index("key").unit
        try:
            ops = self.ops()
        except Exception as e:  # noqa: BLE001
            ops = {}
            self.steps.append({"step": "운영 예측 읽기", "status": "failed", "error": f"{type(e).__name__}: {str(e)[:120]}"})
        out, skip = [], {}
        data = hashlib.sha256(pd.util.hash_pandas_object(s[["key", "date", "x"]].sort_values(["key", "date"]), index=False).to_numpy().tobytes()).hexdigest()[:12]
        code = code_version()
        try:
            side = self.tracks()
        except Exception as e:  # 견줄 값이 상해도 예측은 낸다  # noqa: BLE001
            side = {}
            self.steps.append({"step": "바깥 모델 값", "status": "failed", "error": f"{type(e).__name__}: {str(e)[:120]}"})
        oldband, past, ratio = self.old_band(), self.past(), self.stale()
        web = short({f: sha(p) for f in ("crops", "fruit", "livestock") if (p := ROOT / f"web/data/{f}/forecast.csv").exists()})
        month = self.today.to_period("M")
        for key, v in val.items():
            q = st.loc[key]
            if q.state in ("중단", "비출하기"):
                skip[key] = q.state
                continue
            x0, obs = now[key]
            gap = (self.today - obs).days
            goal, real = {}, {}  # real: 월 예측이 실제로 몇 달 앞을 보는 모델인가(새 달 첫 조사 전에는 한 달 더 멀다)
            tracks = ("c10", "g10", "final") if key in ("beef", "pork") else ("c10", "final")
            arr = {m: np.array([[v[t][m] for t in DAYS]], float) for m in tracks}
            for t in ("d1", "d3", "d7", "d14", "d30"):
                h = DAYS[t]
                goal[t] = ({m: float(path(a, h + gap)[0]) for m, a in arr.items()}, self.today + pd.Timedelta(days=h), self.today + pd.Timedelta(days=h))
            for t, n in (("a7", 7), ("a30", 30)):
                got = {}
                for m, a in arr.items():
                    lv = lambda g0, a=a, n=n: float(np.log(np.mean([np.exp(path(a, j + g0)[0]) for j in range(1, n + 1)])))
                    got[m] = v[t][m] + lv(gap) - lv(0)  # 직접 배운 평균 예측을 자료가 묵은 만큼만 옮긴다
                goal[t] = (got, self.today + pd.Timedelta(days=1), self.today + pd.Timedelta(days=n))
            shift = (month - obs.to_period("M")).n
            ks = {0: "m0", 1: "m1", 2: "m2", 3: "m3", 6: "m6", 12: "m12"}
            for k, t in ks.items():
                j = k + shift
                near = [(a, b) for a, b in zip(list(ks)[:-1], list(ks)[1:]) if a <= j <= b]
                if j in ks:
                    got = {m: v[ks[j]][m] for m in tracks}
                elif near:
                    a, b = near[0]
                    got = {m: v[ks[a]][m] + (v[ks[b]][m] - v[ks[a]][m]) * (j - a) / (b - a) for m in tracks}
                else:
                    continue
                real[t] = (ks[j], True) if j in ks else (near[0][1] and ks[near[0][1]], False)
                g = month + k
                goal[t] = (got, g.start_time, g.end_time.normalize())
            for t, (got, a, b) in goal.items():
                if not np.isfinite(got["final"]):
                    continue
                price = {m: float(np.exp(x0 + y)) for m, y in got.items()}
                price["now"] = float(np.exp(x0))
                eff, checked = real.get(t, (t, True))
                name, final, used = C.NAME[t], price["final"], pool_name(key, t)
                if key in OLD_OPS and t in ("m1", "m3", "m6"):
                    g = b.to_period("M")
                    base, base0 = ops.get((key, str(g))), ops.get((key, str(obs.to_period("M"))))
                    if base:
                        price["ops"] = base
                        same = g.month not in VARIETY_MONTHS.get(key, ())
                        if base0:
                            price["last"] = float(base * np.exp(0.5 * (x0 - np.log(base0)))) if obs.month not in VARIETY_MONTHS.get(key, ()) else base
                            mine = price.get("g10", price["c10"])
                            price["o10"] = float(np.sqrt(mine * price["last"])) if same else price["last"]
                        used = old.get((key, name), "o10")
                        pick = {"base": "ops", "p10": None}.get(used, used)
                        if used == "p10":
                            price["p10"] = float(np.exp(x0 + v[t]["p10"])) if shift == 0 else price["c10"]
                            pick = "p10"
                        final = price.get(pick if same else "last", price.get("ops", final))
                        used = pick if same else "last"
                elif key in OLD_OPS or key == "bulb_daeseo":
                    used = "g10" if key in ("beef", "pork") and used == "c10" else used
                price["final10"] = final
                price.pop("final", None)
                price.setdefault(used, final)  # p10·season_half처럼 이름이 따로 없는 값
                kept = KEEP.get((key, t))
                if kept in price:
                    used = kept
                price["serve"] = served = price.get(kept, final)  # 이용자가 받는 값
                extra = side.get((key, t), {})
                price |= {m: p for m, (p, _) in extra.items()}
                r = {"kind": "price", "research_round": "R10", "series": key, "name": ko[key], "unit": f"원/{unit[key]}", "price_stage": "경락가" if key in ("beef", "pork") else "도매가(중도매인 판매가격)", "target_name": t, "target_label": L.LABEL[t], "target_start": str(a.date()), "target_end": str(b.date()),
                     "issued_at": self.stamp, "observed_at": str(obs.date()), "data_age_days": gap, "data_state": q.state, "future_status": "순수 미래" if a > self.today else "일부 경과", "scoreable_from": L.scoreable("price", b), "current_price": round(price["now"], 1),
                     "prices": {m: round(p, 1) for m, p in price.items()}, "final_model": used, "model_version": ver, "algorithm_version": code, "data_version": data}
                if extra:
                    r["observed_by_model"] = {m: o for m, (_, o) in extra.items()}
                if (key, name) in oldband and eff == t and used not in ("g10", "c10", "now") and t in ("m1", "m3", "m6"):  # 운영 값이 섞인 월 예측은 그 예측의 과거 오차로 만든 폭
                    r["interval"] = {lv: [round(served * float(np.exp(v)), 1) for v in oldband[key, name][lv]] for lv in R.LEVELS}
                elif eff in band and key in band[eff].index:
                    w = band[eff].loc[key]
                    mult = float(np.sqrt(max(1.0, (DAYS[t] + gap) / DAYS[t]))) if t in DAYS else ratio(t, gap) if t in ("a7", "a30") else 1.0  # 묵은 만큼 넓힌다
                    if np.isfinite(w.lo80):
                        r["interval"] = {lv: [round(served * float(np.exp(w[f"lo{lv}"] * mult)), 1), round(served * float(np.exp(w[f"hi{lv}"] * mult)), 1)] for lv in R.LEVELS}
                if "interval" in r:  # 넓은 범위가 좁은 범위를 품고, 예측이 범위 안에 있게 한다
                    lo = hi = r["prices"].get(used, round(served, 1))
                    for lv in sorted(R.LEVELS):
                        lo, hi = min(lo, r["interval"][lv][0]), max(hi, r["interval"][lv][1])
                        r["interval"][lv] = [lo, hi]
                if "interval" in r and used != "now":  # 현재 가격을 유지하는 칸은 방향을 말하지 않는다
                    r |= direction(r["interval"]["80"], price["now"])
                p0 = past.get((key, eff))
                r["past_mape"] = round(p0 * ratio(t, gap), 2) if p0 is not None and checked and gap <= 10 else None  # 그 거리를 시험한 적이 없으면 비운다
                r["accuracy_note"] = "과거 시험(2022-01~2026-11)" + ("" if eff == t else f", 새 달 자료가 아직 없어 '{L.LABEL[eff]}'의 오차") + (f", 자료가 {gap}일 묵은 만큼 늘려 잡음" if t in ("d1", "d3", "d7", "d14", "d30", "a7", "a30") and gap else "") + (", 이 칸의 방식은 같은 기간의 성적을 보고 골라 실제보다 좋아 보일 수 있음" if kept in price else "") if r["past_mape"] is not None else f"자료가 {gap}일 묵어 정확도를 말하지 않음" if checked and p0 is not None else "이 거리는 시험하지 않음"
                if eff in prob and key in prob[eff].index:
                    pr = prob[eff].loc[key]
                    r["p_spike_up"], r["p_spike_down"], r["error_size"] = (round(float(pr[c]), 3) for c in ("p_up", "p_dn", "size"))
                r["main_reasons"] = self.why.get((key, t), [])
                r["ops_version"], r["recorded_at"], r["replay"] = web, datetime.now(KST).isoformat(timespec="seconds"), self.replay
                r["forecast_id"] = f"r10:{self.today.date()}:{obs.date()}:{key}:{t}:{ver}:{short([r['prices'], r.get('interval')])}"  # 값이 그대로면 같은 id, 바뀌었으면 새 줄
                out.append(r)
        return out, skip

    # ------------------------------------------------------------ 돼지 부분육
    def cuts(self, s: pd.DataFrame, asof: pd.Timestamp | None = None) -> list[dict]:
        """23일 기준, 말일 기준, 발행일 기준. 어느 쪽이든 그 기준일까지 공개된 값만 쓴다."""
        d = self.store.read("parts")
        if d.empty:
            raise RuntimeError("부분육 자료가 없다(inbox/parts에 다봄 화면을 넣는다)")
        d = d[d.series.str.startswith("pork|")]
        week, month = X.parts_frame(d)
        month = month[month.index < self.today.to_period("M")]
        car = s[s.key == "pork"].set_index("date").x.sort_index()
        f = self.frame(s[s.key.isin(["pork", "beef"])], pd.read_csv(self.home / "baseline/meta.csv").query("key in ('pork','beef')"))
        _, models, _ = self.load_models()
        fc = {}
        hist = self.history_oos()
        for t in ("d7", "d14", "d30", "m0", "m1", "m3", "m6"):
            q = M.table(f[f.key == "pork"], t).set_index("date")
            new = q[q.index >= self.today - pd.Timedelta(days=40)].reset_index()
            p = models[t].predict(new)
            v = pd.Series((new.now + (p[list(M.EXPERTS)].mean(axis=1) + p.grp) / 2).to_numpy(), new.date)
            if hist is not None:
                h = hist[(hist.target == t) & (hist.key == "pork") & (hist.date < new.date.min())].set_index("date")
                past = q.now.reindex(h.index) + (h[list(M.EXPERTS)].mean(axis=1) + h.grp) / 2
                v = pd.concat([past, v])
            fc[t] = v
        fc = pd.DataFrame(fc).sort_index()
        m = self.today.to_period("M")
        days = car.index[(car.index < self.today)]
        views = {"발행일 기준": self.today}  # 목표 기간은 발행일에서 센다(자료는 전날까지)
        d23 = days[(days.to_period("M") == m) & (days.day <= 23)]
        full = len(d23) and (d23[-1] >= pd.bdate_range(end=pd.Timestamp(m.year, m.month, 23), periods=1)[0] or self.today.day >= 28)
        if self.today.day > 23 and full:  # 23일까지의 자료가 갖춰진 뒤에 한 번. 늦어도 28일에는 있는 자료로
            views["23일 기준"] = d23[-1]
        last = m if self.today == m.end_time.normalize() else m - 1 if self.today.day <= 5 else None
        if last is not None:  # 말일에 못 돌렸으면 다음 달 5일까지. 발행일은 실제 날짜 그대로 남는다
            own = days[days.to_period("M") == last]
            if len(own):
                views["말일 기준"] = own[-1]
        seen_ids = {r["forecast_id"] for r in self.forecasts.rows()}
        out = []
        marks = K.marks(car)
        g = K.frame(week, month, car, fc, marks.union(pd.DatetimeIndex(sorted(set(views.values())))))
        r = K.ecm(K.walk(g, first=str(min(views.values()).to_period("M"))), month, car)
        import cutcmp10 as Q

        a9 = {n: Q.avg9(month, car[: min(v, days[-1])], fc.loc[: min(v, days[-1]), ["m0", "m1"]], 23 if n == "23일 기준" else 30, extra=1) for n, v in views.items()}
        past, data = self.past(), short([sorted(zip(d.series, d.day, d.value)), str(car.index[-1]), float(car.iloc[-1])])
        ver = self.active()
        for name, day in views.items():
            q, seen = r[r.date == day], min(day, days[-1])
            fixed = name != "발행일 기준"  # 23일·말일 기준은 달마다 한 번만 남긴다
            for w in q.itertuples():
                if w.target in K.SPAN:
                    a = pd.Timestamp(w.goal)
                    b = a + pd.Timedelta(days=6)
                else:
                    a, b = pd.Period(w.goal, "M").start_time, pd.Period(w.goal, "M").end_time.normalize()
                price = {"now": w.last, "season": w.season, "mix": w.mix, "ecm": w.ecm, "final10": w.c10}
                if w.target == "m1":
                    z = a9[name]
                    z = z[(z.part == w.part) & (z.target == w.goal)]
                    price["avg9"] = z.avg9.iat[0] if len(z) else np.nan
                price = {k: round(float(np.exp(v)), 1) for k, v in price.items() if v is not None and np.isfinite(v)}
                if "final10" not in price:
                    continue
                out.append({"kind": "cut", "research_round": "R10", "series": f"pork_cut:{w.part}", "name": f"돼지 {w.part}", "unit": "원/kg", "price_stage": "부분육 도매가(다봄)", "basis": name, "target_name": w.target, "target_label": L.CUT_LABEL[w.target], "target_start": str(a.date()), "target_end": str(b.date()),
                            "issued_at": self.stamp, "observed_at": str(seen.date()), "data_age_days": (self.today - seen).days, "future_status": "순수 미래" if a > self.today else "일부 경과" if b >= self.today else "발행 전에 지난 기간", "scoreable_from": L.scoreable("cut_week" if w.target in K.SPAN else "cut_month", b), "current_price": price["now"], "prices": price, "final_model": "c10",
                            "model_version": ver, "algorithm_version": code_version(), "data_version": data, "recorded_at": datetime.now(KST).isoformat(timespec="seconds"), "replay": self.replay, "past_mape": past.get((f"pork_cut:{w.part}|{name}", w.target)), "parts_known_until": str((K.day_series(week.dropna(how="all").iloc[:, 0]).index[-1]).date()), "forecast_id": f"r10cut:{day.to_period('M')}:{name[:2]}:{w.part}:{w.target}" if fixed else f"r10cut:{self.today.date()}:발행:{w.part}:{w.target}:{w.goal}:{ver}:{short(price)}"})
        return [r for r in out if r["basis"] == "발행일 기준" or r["forecast_id"] not in seen_ids]

    # ------------------------------------------------------------ 하루 실행
    def step(self, name: str, fn):
        try:
            v = fn()
            self.steps.append({"step": name, "status": "ok"})
            self.store.log(self.stamp, name, "ok", None, self.stamp)
            return v
        except Exception as e:  # noqa: BLE001
            self.steps.append({"step": name, "status": "failed", "error": f"{type(e).__name__}: {str(e)[:200]}", "at": traceback.format_exc().strip().splitlines()[-3:]})
            self.store.log(self.stamp, name, "failed", str(e)[:200], self.stamp)
            return None

    def run(self, session=None, offline: bool = False, docs: Path | None = None, tries: int = 4, wait: float = 1.0) -> int:
        if not self.replay and self.today.date() != datetime.now(KST).date():
            raise SystemExit("오늘이 아닌 날짜는 되짚기(--replay)로만 돌린다. 실전 기록에 섞이지 않게 따로 만든 폴더를 쓴다")
        with locked(self.home / "run.lock", wait=False):
            return self._run(session, offline, docs, tries, wait)

    def _run(self, session, offline, docs, tries, wait) -> int:
        self.step("과거 원자료 확인", self.check_baseline)
        got = {"network": "사용 안 함"} if offline else self.step("수집", lambda: self.collect(session, tries, wait)) or {}
        built = self.step("줄 만들기", self.series)
        if built is None:
            self.finish(got, None, None, None, [], {}, 1)
            return 1
        s, meta = built
        st = self.quality(s)
        led = self.step("기록 확인", self.forecasts.rows)
        if self.replay and any(not r.get("replay") for r in led or []):
            raise SystemExit("실전 기록이 있는 폴더에서는 되짚기를 돌리지 않는다. 폴더를 따로 만든다")
        if led and led[-1]["issued_at"][:10] > str(self.today.date()):
            self.steps.append({"step": "기록 순서", "status": "failed", "error": f"마지막 기록 {led[-1]['issued_at'][:10]}보다 이르다"})
            self.finish(got, st, None, None, [], {}, 1)
            raise SystemExit(f"마지막 기록({led[-1]['issued_at'][:10]})보다 이른 날짜로는 기록하지 않는다(시계 확인)")
        if not self.trained_this_year():  # 해마다 한 번 다시 배운다(과거 시험과 같은 주기). 실패하면 쓰던 묶음으로 계속한다
            self.step("모델 갱신", self.train)
        res = self.step("예측", lambda: self.predict(s, meta, st))
        rows, skip = res if res else ([], {})
        cut = self.step("부분육 예측", lambda: self.cuts(s)) or []
        added = self.step("기록", lambda: self.forecasts.append([*rows, *cut]))
        if added is not None:  # 전에 낸 것과 똑같아 새로 적지 않은 예측도 '이번에 다시 냈다'고 남긴다(마지막에 낸 것을 세기 위해)
            old = {r["forecast_id"] for r in led or []}
            again = [r["forecast_id"] for r in [*rows, *cut] if r["forecast_id"] in old]
            with (self.home / "ledger/reissued.jsonl").open("a", encoding="utf8") as h:
                h.write(json.dumps({"at": datetime.now(KST).isoformat(timespec="seconds"), "ids": again}) + "\n")
        if rows:
            self.step("예측 쌓기", self.keep_oos)
        scored = self.step("채점", lambda: L.score_all(self, s, docs))
        watch = self.step("감시", lambda: L.watch(self.home, self.scores, self.today)) or {}
        failed = [x for x in self.steps if x["status"] != "ok"]
        src_bad = [k for k, v in got.items() if isinstance(v, dict) and v.get("status") in ("failed", "schema_changed", "partial")]
        main = [k for k in OLD_OPS if k in st.index and st.state[k] == "중단"]
        code = 1 if not rows else 3 if (watch.get("worse") or main) else 2 if (failed or src_bad) else 0
        for led in (self.forecasts, self.scores):
            self.step("줄 수 남기기", lambda led=led: self.store.log(self.stamp, f"ledger:{led.path.name}", "ok", len(led.rows()), self.stamp))
        self.finish(got, st, skip, {"recorded": added, "scored": scored}, [*rows, *cut] if added is not None else [], watch, code)  # 기록하지 못한 예측은 내보내지 않는다
        return code

    def trained_this_year(self) -> bool:
        p = self.home / "models/HISTORY.jsonl"
        return self.active() is not None and any(json.loads(x)["why"] == "train" and json.loads(x)["at"][:4] == str(self.today.year) for x in p.open(encoding="utf8"))

    def finish(self, got, st, skip, counts, rows, watch, code) -> None:
        day = str(self.today.date())
        status = {"run_at": self.stamp, "exit_code": code, "meaning": {0: "정상", 1: "예측을 내지 못함(이전 출력 유지)", 2: "일부 원천·단계 실패, 가진 자료로 예측함", 3: "주요 품목 자료 중단 또는 성능 저하"}[code], "model_version": self.active(), "sources": got, "steps": self.steps, "counts": counts, "skipped": skip, "watch": watch}
        write(self.home / f"reports/run_{day}.json", dump(status))
        if st is not None:
            write(self.home / f"reports/quality_{day}.csv", st.reset_index().to_csv(index=False))
        write(self.home / "service/status.json", dump(status))
        if rows:  # 만들지 못한 종류(도매가 또는 부분육)는 이전 출력을 그대로 둔다
            keep = ("kind", "series", "name", "unit", "price_stage", "basis", "target_name", "target_label", "target_start", "target_end", "issued_at", "observed_at", "data_age_days", "data_state", "current_price", "interval", "p_up", "p_flat", "p_down", "p_spike_up", "p_spike_down", "error_size", "main_reasons", "past_mape", "accuracy_note", "final_model", "model_version", "forecast_id")
            out = [{**{k: r[k] for k in keep if k in r}, "predicted_price": r["prices"].get("serve", r["prices"]["final10"])} for r in rows]
            p, made = self.home / "service/latest.json", {(r["kind"], r.get("basis")) for r in out}
            if p.exists():
                out += [r for r in json.loads(p.read_text())["forecasts"] if (r["kind"], r.get("basis")) not in made and r["target_end"] >= day]
            write(p, dump({"issued_at": self.stamp, "live_scored": watch.get("scored", 0), "forecasts": out}))
            t = pd.DataFrame(out)
            if "interval" in t:
                t["low80"], t["high80"] = t.interval.map(lambda v: v["80"][0] if isinstance(v, dict) else None), t.interval.map(lambda v: v["80"][1] if isinstance(v, dict) else None)
                t = t.drop(columns="interval")
            if "main_reasons" in t:
                t["main_reasons"] = [" / ".join(v) if isinstance(v, list) else "" for v in t.main_reasons]
            write(self.home / "service/latest.csv", t.to_csv(index=False))


def direction(band: list[float], now: float) -> dict:
    """80% 범위를 정규분포 폭으로 바꾼 상승(+3% 넘게)·보합·하락 확률. 과거 시험은 direction10.py와 같은 식."""
    from scipy.stats import norm

    lo, hi = np.log(band[0] / now), np.log(band[1] / now)
    sd, mid = max((hi - lo) / (2 * 1.2816), 1e-6), (hi + lo) / 2
    up, dn = float(1 - norm.cdf((FLAT - mid) / sd)), float(norm.cdf((-FLAT - mid) / sd))
    return {"p_up": round(up, 3), "p_flat": round(1 - up - dn, 3), "p_down": round(dn, 3)}


RISK_COLS = ["still", "range90", "volr"]


def pool_name(key: str, t: str) -> str:
    c = pd.read_csv(HERE / "choice10.csv") if not hasattr(pool_name, "c") else pool_name.c
    pool_name.c = c
    q = c[(c.space == "pool") & (c.key == key) & (c.target == C.NAME[t])]
    return q.final.iat[0] if len(q) else "g10" if key in ("beef", "pork") else "c10"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("init", "train", "run", "rollback", "status", "verify"))
    ap.add_argument("--home", type=Path, required=True)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--history", type=Path)
    ap.add_argument("--today", help="이 날짜로 돌린다(되짚기·시험용). 기록에는 이 날짜가 발행일로 남는다")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--replay", action="store_true", help="오늘이 아닌 날짜로 돌린다. 기록에 되짚기 표시가 남고 실전 성적에서 빠진다")
    ap.add_argument("--docs", type=Path, default=ROOT / "docs/research")
    a = ap.parse_args()
    now = datetime.fromisoformat(a.today).replace(hour=9, tzinfo=KST) if a.today else None
    e = Engine(a.home, now, a.replay)
    if a.cmd in ("init", "train", "rollback"):
        guard = locked(a.home / "run.lock", wait=False)
        guard.__enter__()
    if a.cmd == "init":
        print(dump(e.init(a.baseline, a.history)))
    elif a.cmd == "train":
        print("쓰는 모델:", e.train())
    elif a.cmd == "run":
        code = e.run(offline=a.offline, docs=a.docs)
        s = json.loads((a.home / "service/status.json").read_text())
        print(dump({k: s[k] for k in ("exit_code", "meaning", "sources", "steps", "counts", "skipped", "model_version")}))
        sys.exit(code)
    elif a.cmd == "rollback":
        print("되돌린 모델:", e.rollback())
    elif a.cmd == "status":
        print((a.home / "service/status.json").read_text())
    else:
        e.check_baseline()
        e.load_models()
        print(f"원자료·모델 이상 없음, 예측 기록 {len(e.forecasts.rows())}줄, 채점 기록 {len(e.scores.rows())}줄")
