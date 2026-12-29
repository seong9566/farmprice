"""10차 운영 시스템 통합 시험: 꾸며 낸 가격을 주는 로컬 서버에 붙여, 빈 폴더에서 수집부터 서비스 출력까지 실제 코드로 돌린다.

서버를 끊거나, 형식을 바꾸거나, 값을 고쳐 가며 하루하루 이어서 실행한다. 외부 접속은 없다.
"""

import json
import os
import shutil
import sys
import threading
import zlib
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
os.environ.setdefault("FARMPRICE_THREADS", "1")  # 여러 시험을 나란히 돌려도 서로 느려지지 않게
sys.path[:0] = [str(ROOT / "scripts/research" / r) for r in ("r10", "r9", "r8", "r7")]
pytest.importorskip("lightgbm")
pytest.importorskip("holidays")
pytest.importorskip("scipy")
import cut10
import engine10 as E
import live10
import model10
import series8
import sources10 as X
import store10

FULL = ("양파", "깐마늘(국산)", "사과", "배", "토마토")
PARTS = ("삼겹살", "목심", "안심", "항정살")
HOLIDAYS = {"20260505", "20260525"}


def noise(name: str, day: pd.DatetimeIndex) -> np.ndarray:
    """이름마다 정해진, 날짜만으로 정해지는 로그 가격."""
    s = zlib.crc32(name.encode())
    t = (day - pd.Timestamp("2010-01-01")).days.to_numpy()
    step = np.random.default_rng(s).normal(0, 0.012, 8000)
    return np.log(1500 + s % 4000) + 0.2 * np.sin(2 * np.pi * (t / 365.25 + (s % 7) / 7)) + 0.7 * np.cumsum(step)[t] - 0.7 * np.linspace(0, 1, 8000)[t] * step.sum()


def kamis_day(a, b) -> pd.DataFrame:
    """그 기간의 aT 응답(모든 도시, 200줄짜리 부류 하나)."""
    day, out = pd.bdate_range(a, b), []
    for key, (item, _, names, _, _) in series8.S.items():
        own = day if item in FULL else day[(day >= "2026-01-01") & (day < "2026-02-01")]
        for city in series8.CITIES:
            for grade in ("상품", "중품") if key == "citrus_old" else (series8.TOP.get(item, "상품"), series8.LOW.get(item, "중품")):
                if len(own):
                    p = np.exp(noise(item + names[0], own)) * (0.85 if grade in ("중품", "M과", "S과") else 1)
                    out.append(pd.DataFrame({"exmn_ymd": own.strftime("%Y%m%d"), "sgg_cd": city, "item_nm": item, "vrty_nm": names[0], "grd_nm": grade, "unit": "kg", "unit_sz": "10", "exmn_dd_avg_prc": (p * 10).round(0)}))
    return pd.concat(out).drop_duplicates(["exmn_ymd", "sgg_cd", "item_nm", "vrty_nm", "grd_nm"]) if out else pd.DataFrame()


def live_rows(day: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({"key": k, "date": day, "x": noise(k, day), "heads": 1000.0}) for k in ("beef", "pork")])


class Fake:
    """상태(mode)에 따라 다르게 답하는 aT·축평원 흉내."""

    def __init__(self):
        self.mode, self.factor, self.calls, self.lost = "ok", {}, 0, 0
        me = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                u = urlparse(self.path)
                code, text = me.answer(u.path, {k: v[0] for k, v in parse_qs(u.query).items()})
                self.send_response(code)
                self.end_headers()
                self.wfile.write(text.encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, path, q):
        self.calls += 1
        if self.mode == "down":
            return 503, "Service Unavailable"
        if self.mode == "badkey":
            return 401, "Unauthorized"
        if self.mode == "garbage":
            return 200, "<html>점검 중입니다"
        if self.mode == "portal_error":
            return 200, "<OpenAPI_ServiceResponse><cmmMsgHeader><errMsg>SERVICE ERROR</errMsg><returnAuthMsg>SERVICE_KEY_IS_NOT_REGISTERED_ERROR</returnAuthMsg><returnReasonCode>30</returnReasonCode></cmmMsgHeader></OpenAPI_ServiceResponse>"
        if self.mode == "empty":
            return 200, json.dumps({"response": {"header": {"resultCode": "0"}, "body": {"totalCount": 0, "items": ""}}}) if path.startswith("/kamis") else "<response><header><resultCode>00</resultCode></header><body><items/><totalCount>0</totalCount></body></response>"
        if self.mode == "flaky" and self.calls % 3:
            return 500, "error"
        if path.startswith("/kamis"):
            if self.mode == "kamis_down":
                return 503, ""
            d = kamis_day(q["cond[exmn_ymd::GTE]"], q["cond[exmn_ymd::LTE]"]) if q["cond[ctgry_cd::EQ]"] == "200" else pd.DataFrame()
            if len(d):
                d = d[(d.sgg_cd == q["cond[sgg_cd::EQ]"]) & ~d.exmn_ymd.isin(HOLIDAYS)].copy()
                for (item, ymd), f in self.factor.items():
                    d.loc[(d.item_nm == item) & (d.exmn_ymd == ymd), "exmn_dd_avg_prc"] *= f
            total, n = len(d), int(q["numOfRows"])
            d = d.iloc[(int(q["pageNo"]) - 1) * n:int(q["pageNo"]) * n]
            if self.mode == "partial" and len(d):
                d = d.iloc[: len(d) // 2] if q["pageNo"] == "1" else d.iloc[:0]
            if self.mode == "duplicate" and len(d):
                d, total = pd.concat([d, d]), total * 2
            if self.mode == "schema":
                d = d.rename(columns={"exmn_dd_avg_prc": "avgPrice"})
            return 200, json.dumps({"response": {"header": {"resultCode": "0"}, "body": {"totalCount": total, "items": {"item": d.to_dict("records")}}}}, ensure_ascii=False)
        day = pd.Timestamp(q["startYmd"])
        if day.weekday() > 4 or q["startYmd"] in HOLIDAYS:
            return 200, "<response><header><resultCode>00</resultCode></header><body><items/><totalCount>0</totalCount></body></response>"
        key, amt, cnt = ("beef", "CTotAmt", "CTotCnt") if "cattle" in path else ("pork", "c_1101eTotAmt", "c_1101eTotCnt")
        v = float(np.exp(noise(key, pd.DatetimeIndex([day])))[0])
        return 200, f"<response><header><resultCode>00</resultCode></header><body><items><item><gradeNm>등외제외</gradeNm><{amt}>{v:.4f}</{amt}><{cnt}>1000</{cnt}></item></items></body></response>"


def parts_csv() -> pd.DataFrame:
    rows = []
    for freq, a in (("M", pd.period_range("2018-10", "2026-03", freq="M").start_time), ("W", pd.date_range("2020-11-02", "2026-04-13", freq="W-MON"))):
        b = a + (pd.offsets.MonthEnd(0) if freq == "M" else pd.Timedelta(days=6))
        for i, p in enumerate(PARTS):
            car = [np.exp(noise("pork", pd.bdate_range(x, y))).mean() for x, y in zip(a, b)]
            rows.append(pd.DataFrame({"species": "pork", "grade": "all", "part": p, "freq": freq, "start": a.strftime("%Y-%m-%d"), "end": b.strftime("%Y-%m-%d"), "won": np.array(car) * (1 + 0.2 * i)}))
    return pd.concat(rows).assign(seen_at="2026-04-28T00:00:00+09:00")


def at(day: str) -> datetime:
    return datetime.fromisoformat(day).replace(hour=9, tzinfo=E.KST)


@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    """설치·학습이 끝난 폴더(2026-04-30 기준). 시험마다 베껴 쓴다."""
    old = dict(model10.PAR)
    model10.PAR["n_estimators"] = 40
    root = tmp_path_factory.mktemp("r10")
    base, hist = root / "base", root / "history"
    (base / "raw/kamis_wholesale_all").mkdir(parents=True)
    hist.mkdir()
    for y in range(2019, 2027):
        kamis_day(f"{y}-01-01", min(f"{y}-12-31", "2026-04-24")).to_csv(base / f"raw/kamis_wholesale_all/{y}_200.csv.gz", index=False)
    live_rows(pd.bdate_range("2019-01-01", "2026-04-24")).to_parquet(base / "series8.parquet")
    pd.DataFrame([{"key": k, "item": k, "ko": k, "cat": "live", "kind": "old", "unit": "kg"} for k in ("beef", "pork")]).to_csv(base / "series_meta.csv", index=False)
    pd.DataFrame({"key": ["onion", "tomato", "pork", "beef"], "cut": 0.05}).to_csv(base / "spike_cut.csv", index=False)
    parts_csv().to_csv(base / "parts.csv", index=False)
    home = root / "home"
    e = E.Engine(home, at("2026-04-30"))
    e.init(base, None)
    s, m = e.series()
    f = e.frame(s, m)
    rng, got = np.random.default_rng(0), []
    for t in model10.TARGETS:  # 과거 표본 밖 예측: 정답에 잡음을 얹은 값
        q = model10.table(f, t)
        q = q[(q.date >= "2021-06-01") & q.y.notna()]
        got.append(q[["key", "cat", "date", "target"]].assign(**{x: q.y + rng.normal(0, 0.05, len(q)) for x in model10.EXPERTS}, grp=np.where(q["cat"] == "live", q.y + rng.normal(0, 0.05, len(q)), np.nan)))
    pd.concat(got).to_parquet(home / "oos.tmp")
    (home / "history").mkdir()
    (home / "oos.tmp").replace(home / "history/oos.parquet")
    e.train()
    yield home
    model10.PAR.clear()
    model10.PAR.update(old)


@pytest.fixture
def home(ready, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_GO_KR_SERVICE_KEY", "secret-key-for-test")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    shutil.copytree(ready, tmp_path / "home")
    return tmp_path / "home"


@pytest.fixture
def api(monkeypatch):
    f = Fake()
    monkeypatch.setenv("FARMPRICE_KAMIS_URL", f"{f.url}/kamis")
    monkeypatch.setenv("FARMPRICE_EKAPE_URL", f"{f.url}/ekape")
    yield f
    f.server.shutdown()


def go(home, day, **k):
    e = E.Engine(home, at(day), replay=True)
    code = e.run(tries=3, wait=0.0, **k)
    return code, json.loads((home / "service/status.json").read_text()), e


def test_full_day_from_collection_to_service(home, api):
    code, st, e = go(home, "2026-04-30")
    assert code == 0, st
    assert st["sources"]["kamis"]["new"] > 0 and st["sources"]["auction"]["new"] > 0
    out = json.loads((home / "service/latest.json").read_text())["forecasts"]
    assert {"onion", "tomato", "beef", "pork"} <= {r["series"] for r in out}
    r = e.forecasts.rows()
    assert len(r) == len(out) == st["counts"]["recorded"]
    # 수집한 마지막 날(전날)을 기준으로, 목표일은 발행일에서 센다
    d30 = next(x for x in r if x["series"] == "onion" and x["target_name"] == "d30")
    assert d30["observed_at"] == "2026-04-29" and d30["target_end"] == "2026-05-30" and d30["scoreable_from"] == "2026-06-03"
    assert d30["interval"]["90"][0] < d30["interval"]["80"][0] < d30["interval"]["50"][0] < d30["interval"]["50"][1] < d30["interval"]["80"][1] < d30["interval"]["90"][1]
    assert all(k in d30 for k in ("model_version", "algorithm_version", "data_version"))
    assert {"c10", "now", "final10"} <= set(d30["prices"])
    # 4월 30일은 말일이므로 부분육은 세 가지 기준으로 모두 남고, avg9도 함께 적힌다
    cut = [x for x in r if x["kind"] == "cut"]
    assert {x["basis"] for x in cut} == {"발행일 기준", "23일 기준", "말일 기준"}
    assert all("avg9" in x["prices"] for x in cut if x["target_name"] == "m1")
    today = next(x for x in cut if x["basis"] == "발행일 기준" and x["target_name"] == "w7")
    assert today["target_start"] == "2026-05-04" and today["observed_at"] == "2026-04-29"  # 4월 30일에서 이레 뒤(5월 7일)가 든 주
    assert "secret-key-for-test" not in "".join(p.read_text(errors="ignore") for p in home.rglob("*.json*"))
    # 같은 날 다시 돌려도 새 줄이 생기지 않는다
    code, st, e = go(home, "2026-04-30")
    assert code == 0 and st["counts"]["recorded"] == 0 and len(e.forecasts.rows()) == len(r)


def test_scores_only_after_release_and_keeps_history_when_source_is_revised(home, api):
    go(home, "2026-04-30")
    _, st, e = go(home, "2026-05-12")
    assert st["counts"]["scored"]["new_scores"] > 0
    s = e.scores.rows()
    assert all(x["scoreable_from"] <= "2026-05-12" for x in s) and {x["target_name"] for x in s if x["target_name"][0] == "m"} <= {"m0"}
    first = next(x for x in s if x["series"] == "onion" and x["target_name"] == "d7")
    want = np.exp(noise("양파양파", pd.DatetimeIndex(["2026-05-07"])))[0]
    assert first["actual"] == pytest.approx(want, rel=1e-4)
    api.factor[("양파", "20260507")] = 1.10  # 원천이 값을 고침
    _, st, e = go(home, "2026-05-13")
    assert st["counts"]["scored"]["revised"] >= 1
    both = [x for x in e.scores.rows() if x["forecast_id"] == first["forecast_id"]]
    assert [x["revision"] for x in both] == [0, 1] and both[0] == first
    assert both[1]["actual"] == pytest.approx(first["actual"] * 1.1, rel=1e-3) and both[1]["supersedes"] == first["score_id"]
    assert len(live10.latest(e.scores)) == len({x["forecast_id"] for x in e.scores.rows()})
    seen = e.store.db.execute("select count(*) from obs where source='kamis' and series like '1101|양파|양파|상품%' and day='2026-05-07'").fetchone()[0]
    assert seen == 2


@pytest.mark.parametrize("mode,state", [("down", "failed"), ("badkey", "failed"), ("garbage", "failed"), ("schema", "schema_changed"), ("partial", "failed")])
def test_broken_source_is_reported_and_forecast_still_goes_out(home, api, mode, state):
    api.mode = mode
    code, st, e = go(home, "2026-04-30")
    assert code == 2 and st["sources"]["kamis"]["status"] == state
    onion = next(x for x in e.forecasts.rows() if x["series"] == "onion" and x["target_name"] == "d30")
    assert onion["observed_at"] == "2026-04-24" and onion["data_age_days"] == 6 and onion["target_end"] == "2026-05-30"
    assert "secret-key-for-test" not in json.dumps(st)
    if mode == "badkey":
        assert api.calls <= 2  # 키 오류는 되풀이해 두드리지 않는다
    api.mode = "ok"  # 다음 날 살아나면 빠진 날을 스스로 메운다
    code, st, e = go(home, "2026-05-01")
    assert code == 0 and e.store.last_day("kamis") >= "2026-04-30"


def test_retry_duplicates_holiday_and_wrong_unit(home, api):
    api.mode = "flaky"
    assert go(home, "2026-04-30")[0] == 0
    api.mode = "duplicate"
    _, st, _ = go(home, "2026-05-04")
    assert st["sources"]["kamis"]["duplicates"] > 0 and st["exit_code"] == 0
    api.mode = "ok"
    api.factor[("토마토", "20260506")] = 10  # 단위 착오
    code, st, _e = go(home, "2026-05-07")
    assert code == 0 and st["sources"]["kamis"]["held_back"] == 10  # 5개 도시 × 두 등급
    code, st, _e = go(home, "2026-05-08")
    assert st["sources"]["kamis"]["held_back"] == 10  # 하루짜리 착오는 계속 막힌다
    q = pd.read_csv(home / "reports/quality_2026-05-07.csv").set_index("key")
    assert q.missed_surveys["onion"] == 0 and q.state["onion"] == "정상"  # 5월 5일 공휴일은 누락이 아니다
    assert q.observed_at["tomato"] == "2026-05-04"


def test_first_day_of_month_and_basis_recorded_once(home, api):
    """날마다 돌려도 23일 기준과 말일 기준은 달마다 한 번만, 새 달 첫날에는 목표가 그 달에서 센 다음 달."""
    go(home, "2026-04-28")
    go(home, "2026-04-30")
    code, st, e = go(home, "2026-05-01")
    assert code == 0, st["steps"]
    r = [x for x in e.forecasts.rows() if x["kind"] == "cut" and x["target_name"] == "m1" and x["series"].endswith("삼겹살")]
    assert [(x["basis"], x["target_start"]) for x in r] == [("발행일 기준", "2026-05-01"), ("23일 기준", "2026-05-01"), ("발행일 기준", "2026-05-01"), ("말일 기준", "2026-05-01"), ("발행일 기준", "2026-06-01")]


def test_one_source_down_keeps_the_other(home, api):
    api.mode = "kamis_down"
    code, st, _ = go(home, "2026-04-30")
    assert code == 2 and st["sources"]["auction"]["status"] == "ok" and st["sources"]["kamis"]["status"] == "failed"


def test_no_key_and_stopped_series(home, api, monkeypatch):
    monkeypatch.delenv("DATA_GO_KR_SERVICE_KEY")
    code, st, e = go(home, "2026-05-20")  # 26일 묵음 → 말하지 않는다
    assert code == 1 and "onion" in st["skipped"] or not [x for x in e.forecasts.rows() if x["kind"] == "price"]
    assert api.calls == 0


def test_empty_or_http_200_error_is_not_normal(home, api):
    """원천이 빈 목록이나 HTTP 200 오류 글을 주면 '정상'이 아니다."""
    api.mode = "empty"
    code, st, _ = go(home, "2026-04-30")
    assert code == 2 and st["sources"]["kamis"]["status"] == st["sources"]["auction"]["status"] == "failed"
    api.mode = "portal_error"
    code, st, _ = go(home, "2026-05-01")
    assert code == 2 and "SERVICE_KEY" in st["sources"]["auction"]["error"] and "secret-key-for-test" not in json.dumps(st)


def test_answering_but_frozen_source_is_partial(home):
    """응답은 오는데 새 날이 없으면 정상이 아니다."""
    e = E.Engine(home, at("2026-05-25"), replay=True)
    old = pd.DataFrame({"series": ["1101|양파|a", "2100|사과|a"], "day": ["2026-05-01", "2026-04-20"], "value": [1.0, 1.0]})
    got = e.behind("kamis", old, e.today.date())
    assert {"양파", "깐마늘(국산)", "도시 1101", "도시 2100"} <= set(got)
    assert e.behind("auction", old, e.today.date()) == ["beef", "pork"]


def test_ranges_nest_and_match_price_and_replay_is_separate(home, api):
    _, _, e = go(home, "2026-04-30")
    for x in e.forecasts.rows():
        if "interval" in x:
            a, b, c = (x["interval"][k] for k in ("50", "80", "90"))
            assert c[0] <= b[0] <= a[0] <= x["prices"]["serve"] <= a[1] <= b[1] <= c[1]
        assert x["final_model"] != "now" or "p_up" not in x
    p = home / "ledger/forecasts.jsonl"
    p.unlink()
    (home / "ledger/forecasts.head.json").unlink(missing_ok=True)
    e.store.db.execute("delete from runs where step like 'ledger:%'")
    e.store.db.commit()
    e.forecasts.append([{"forecast_id": "real", "issued_at": "2026-04-30T09:00:00+09:00", "kind": "price"}])
    with pytest.raises(SystemExit, match="폴더를 따로"):
        go(home, "2026-05-01")


def test_last_issued_forecast_is_counted(tmp_path):
    """값이 갔다가 되돌아온 날에는 마지막에 낸 예측을 센다."""
    z = pd.DataFrame({"round": "R10", "issued_at": "2026-05-01T09", "series": "x", "basis": None, "target_name": "d1", "forecast_id": ["a", "b"], "recorded_at": ["2026-05-01T09:00", "2026-05-01T10:00"]})
    assert live10.served(z, tmp_path).forecast_id.tolist() == ["b"]
    (tmp_path / "ledger").mkdir()
    (tmp_path / "ledger/reissued.jsonl").write_text(json.dumps({"at": "2026-05-01T11:00", "ids": ["a"]}))
    assert live10.served(z, tmp_path).forecast_id.tolist() == ["a"]


def test_comma_and_renamed_fields():
    row = {"exmn_ymd": "20260504", "sgg_cd": "1101", "item_nm": "양파", "vrty_nm": "양파", "grd_nm": "상품", "unit": "kg", "unit_sz": "15", "exmn_dd_avg_prc": "22,300"}
    assert X.kamis_rows(pd.DataFrame([row])).value.tolist() == [22300]
    with pytest.raises(X.SchemaChanged):
        X.kamis_rows(pd.DataFrame([{**row, "exmn_dd_avg_prc": "조사 없음"}]))
    for bad in ({"gradeNm": "등외 제외", "CTotAmt": "1", "CTotCnt": "1"}, {"gradeNm": "등외제외", "avg": "1"}):
        with pytest.raises(X.SchemaChanged):
            X.auction_rows([{**bad, "auctYmd": "20260504", "_item": "beef"}])


def test_two_runs_cannot_overlap(home):
    with store10.locked(home / "run.lock", wait=False), pytest.raises(SystemExit, match="다른 실행"):
        E.Engine(home, at("2026-04-30"), replay=True).run()
    with pytest.raises(SystemExit, match="되짚기"):  # 지난 날짜의 예측이 실전 기록에 섞이지 않는다
        E.Engine(home, at("2026-04-30")).run()


def test_month_start_uses_the_range_of_the_real_distance(home, api):
    """새 달 첫 조사값이 오기 전의 '이번 달 평균'은 한 달 앞 예측이다. 범위와 과거 오차도 그 거리의 것을 쓴다."""
    _, _, e = go(home, "2026-04-30")
    apr = {(x["series"], x["target_name"]): x for x in e.forecasts.rows()}
    _, _, e = go(home, "2026-05-01")
    may = {(x["series"], x["target_name"]): x for x in e.forecasts.rows() if x["issued_at"].startswith("2026-05-01")}
    width = lambda r: np.log(r["interval"]["80"][1] / r["interval"]["80"][0])
    a, b = apr["tomato", "m1"], may["tomato", "m0"]
    assert a["target_start"] == b["target_start"] == "2026-05-01" and width(b) == pytest.approx(width(a), rel=0.15)
    assert "다음 달" in b["accuracy_note"] or b["past_mape"] is None


def test_changed_item_does_not_duplicate_others_and_service_matches_ledger(home, api):
    _, _, e = go(home, "2026-04-30")
    n = len(e.forecasts.rows())
    api.factor[("토마토", "20260429")] = 1.02
    _, _st, e = go(home, "2026-04-30")
    again = [x for x in e.forecasts.rows() if x["round"] == "R10"][n:] if "round" in e.forecasts.rows()[0] else e.forecasts.rows()[n:]
    first = {(x["kind"], x["series"], x["target_name"], x.get("basis")): (x["prices"], x.get("interval")) for x in e.forecasts.rows()[:n]}
    assert 0 < len(again) < n  # 값이 바뀐 줄만 새로 남는다(부류 평균을 쓰는 이웃 품목 포함)
    assert all((x["prices"], x.get("interval")) != first[x["kind"], x["series"], x["target_name"], x.get("basis")] for x in again)
    led = {x["forecast_id"]: x["prices"]["serve"] if "serve" in x["prices"] else x["prices"]["final10"] for x in e.forecasts.rows()}
    out = json.loads((home / "service/latest.json").read_text())["forecasts"]
    assert out and all(led[x["forecast_id"]] == x["predicted_price"] for x in out)


def test_saved_screen_rejects_unfinished_month_and_wrong_values(tmp_path):
    page = "<table><tr><th>구분</th><th>안심</th><th>삼겹살</th></tr><tr><td>{}</td><td>{}</td><td>20,000</td></tr></table>"
    known = pd.DataFrame({"series": ["pork|all|안심|M"] * 3, "value": [10000.0] * 3})
    (tmp_path / "a.html").write_text(page.format("26년 04월", "10,100"), encoding="utf8")
    os.utime(tmp_path / "a.html", (datetime(2026, 5, 3).timestamp(),) * 2)
    d, bad = X.parts(tmp_path, known, pd.Timestamp("2026-05-20"))
    assert d.empty and not bad  # 5월 3일에 저장한 4월 값은 중간 평균이다
    (tmp_path / "b.HTM").write_text(page.format("26년 04월", "101,000"), encoding="utf8")
    os.utime(tmp_path / "b.HTM", (datetime(2026, 5, 15).timestamp(),) * 2)
    (tmp_path / "c.html").write_text(page.format("26년 13월", "1"), encoding="utf8")
    d, bad = X.parts(tmp_path, known, pd.Timestamp("2026-05-20"))
    assert d.series.tolist() == ["pork|all|삼겹살|M"] and len(bad) == 2


def test_failed_prediction_keeps_previous_service_output(home, api, monkeypatch):
    go(home, "2026-04-30")
    before = (home / "service/latest.json").read_text()
    f = next((home / "models").glob("*/d7.joblib"))
    f.write_bytes(f.read_bytes() + b"x")  # 모델 파일이 상함
    code, st, _ = go(home, "2026-05-01")
    assert code == 1 and (home / "service/latest.json").read_text() == before
    assert any("바뀌었다" in x.get("error", "") for x in st["steps"])


def test_ledger_detects_edit_cut_and_removal(home, api):
    _, _, e = go(home, "2026-04-30")
    p = home / "ledger/forecasts.jsonl"
    good = p.read_text(encoding="utf8")
    line = good.splitlines()
    p.write_text(good.replace('"onion"', '"onionx"', 1), encoding="utf8")
    with pytest.raises(RuntimeError, match="바뀌었다"):
        e.forecasts.rows()
    p.write_text("\n".join(line[:-3]) + "\n", encoding="utf8")
    with pytest.raises(RuntimeError, match="잘렸거나"):
        e.forecasts.rows()
    _code, st, _ = go(home, "2026-05-01")  # 상한 기록에 덧붙이지 않는다
    assert any(x["step"] == "기록" and x["status"] == "failed" for x in st["steps"]) and len(p.read_text().splitlines()) == len(line) - 3
    p.unlink()
    with pytest.raises(RuntimeError, match="없어졌다"):
        e.forecasts.rows()


def test_interrupted_append_and_stale_lock_recover(home, api):
    go(home, "2026-04-30")
    p = home / "ledger/forecasts.jsonl"
    n = len(p.read_text(encoding="utf8").splitlines())
    with p.open("a", encoding="utf8") as h:
        h.write('{"kind": "price", "seri')  # 쓰다가 전원이 꺼짐
    (home / "run.lock").write_text(json.dumps({"pid": 999999999, "at": "?"}))
    code, _, e = go(home, "2026-05-01")
    assert (home / "ledger/forecasts.partial").exists()
    assert code == 0 and len(e.forecasts.rows()) > n  # 죽은 실행이 남긴 잠금 파일은 막지 않는다


def test_observations_cannot_be_changed(home):
    e = E.Engine(home, at("2026-04-30"))
    for q in ("update obs set value=1", "delete from obs"):
        with pytest.raises(Exception, match="관측값"):
            e.store.db.execute(q)


def test_store_restores_what_was_known_then(tmp_path):
    s = store10.Store(tmp_path / "s.sqlite")
    d = pd.DataFrame({"series": ["a"], "day": ["2026-01-01"], "value": [10.0], "extra": [np.nan]})
    s.add("k", d, "2026-01-02")
    assert s.add("k", d, "2026-01-03") == {"received": 1, "duplicates": 0, "new": 0, "revised": 0}
    s.add("k", d.assign(value=12.0), "2026-01-04")
    assert s.read("k", "2026-01-03").value.tolist() == [10.0] and s.read("k").value.tolist() == [12.0]


def test_retrain_rollback_and_bad_bundle(home, api, monkeypatch):
    e = E.Engine(home, at("2026-05-10"))
    old = e.active()
    new = e.train()
    assert e.active() == new != old
    assert e.rollback() == old == E.Engine(home).active()
    assert E.Engine(home, at("2026-05-11")).trained_this_year()  # 되돌린 뒤 다음 실행이 다시 배워 버리지 않는다
    late = E.Engine(home, at("2026-05-12"))
    monkeypatch.setattr(E.Engine, "sane", lambda *a: ["d7: 빈 값 50%"])
    with pytest.raises(RuntimeError, match="검사에 걸려"):
        late.train()
    assert late.active() == old


def test_no_future_value_enters_a_forecast(home, api):
    """발행일 뒤의 값을 아무리 바꿔도 그날 만든 예측은 같다."""
    e = E.Engine(home, at("2026-03-10"))
    man = home / "models" / e.active() / "manifest.json"
    with pytest.raises(RuntimeError, match="뒤의 자료까지"):  # 그날 뒤까지 배운 모델은 거절한다
        e.predict(*(z := e.series()), e.quality(z[0]))
    man.write_text(json.dumps({**json.loads(man.read_text()), "data_until": "2026-03-09"}))  # 여기서는 입력 자료만 본다
    s, m = e.series()
    a = {(r["series"], r["target_name"]): r["prices"] for r in e.predict(s, m, e.quality(s))[0]}
    f = home / "baseline/live.parquet"
    d = pd.read_parquet(f)
    d.loc[d.date >= "2026-03-10", "x"] += 1.0
    d.to_parquet(f)
    c = pd.read_parquet(home / "baseline_rows.parquet")
    c.loc[c.date >= "2026-03-10", "p"] *= 3
    c.to_parquet(home / "baseline_rows.parquet")
    s, m = e.series()
    b = {(r["series"], r["target_name"]): r["prices"] for r in e.predict(s, m, e.quality(s))[0]}
    drop = lambda z: {k: {n: p for n, p in v.items()} for k, v in z.items()}
    assert a and drop(a) == drop(b)


def test_actual_waits_until_period_ends():
    x = pd.Series(np.log(100.0), pd.bdate_range("2026-01-01", "2026-01-30"))
    assert live10.actual(x, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-31"))[1] == "자료 대기"
    assert live10.actual(x, pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-11"))[0] == pytest.approx(100)
    assert live10.scoreable("cut_month", pd.Timestamp("2026-01-31")) == "2026-02-11"


def test_cut_frame_does_not_use_unreleased_parts():
    p = parts_csv()
    q = pd.DataFrame({"series": "pork|all|" + p.part + "|" + p.freq, "day": p.start, "value": p.won})
    week, month = X.parts_frame(q)
    day = pd.bdate_range("2019-01-01", "2026-04-24")
    car = pd.Series(noise("pork", day), day)
    fc = pd.DataFrame({t: car for t in ("d7", "d14", "d30", "m0", "m1", "m3", "m6")})
    asof = pd.Timestamp("2026-03-23")
    a = cut10.frame(week, month, car, fc, pd.DatetimeIndex([asof]))
    w2, m2 = week.copy(), month.copy()
    w2[w2.index + pd.Timedelta(days=6 + 9) > asof] += 1
    m2[m2.index >= pd.Period("2026-03", "M")] += 1
    b = cut10.frame(w2, m2, car, fc, pd.DatetimeIndex([asof]))
    cols = [c for c in a.columns if c not in ("y",) and not c.startswith("y_")]
    pd.testing.assert_frame_equal(a[cols], b[cols])
