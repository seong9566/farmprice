"""6차 축평원 이어받기의 시험. 실제 서버 대신 가짜 응답을 쓴다."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/research/r6"))
import fetch_ekape6 as F  # noqa: E402

KEY = "secret-key"
SPAN = ("2024-01-02", "2024-01-05")


class Server:
    """실제 응답 모양의 XML. codes에 적은 날은 그 오류를 차례로 낸다."""

    def __init__(self, codes=None, skin="탕박", closed=()):
        self.codes, self.skin, self.closed, self.asked = codes or {}, skin, closed, []

    def get(self, url, params, timeout):
        day = params["startYmd"]
        self.asked.append((url.rsplit("/", 1)[1], day, params))
        code = self.codes.get(day, [])
        code = code.pop(0) if code else "00"
        if code == "drop":
            raise requests.ConnectionError(f"{url}?serviceKey={KEY}")
        r = requests.Response()
        r.status_code = 503 if code == "503" else 200
        kind = f"<skinNm>{self.skin}</skinNm>" if "pigGrade" in url else "<judgeBreedNm>한우</judgeBreedNm><judgeSexNm>거세</judgeSexNm>"
        item = "" if day in self.closed or code != "00" else f"<item><gradeNm>등외제외</gradeNm>{kind}<c_1101eTotAmt>5000</c_1101eTotAmt></item>"
        r._content = f"<response><header><resultCode>{code}</resultCode><resultMsg>m</resultMsg></header><body><items>{item}</items></body></response>".encode()
        r.encoding = "utf-8"
        return r


def go(out, server, limit=100, items=("pork",), have=(), span=SPAN):
    return F.run(out, list(have), list(items), KEY, limit, span, server, pause=0, wait=0)


def test_fetch_ekape6_newest_first_and_resumes_without_asking_twice(tmp_path):
    server = Server(closed=("20240103",))
    first = go(tmp_path, server, limit=2)
    assert [d for _, d, _ in server.asked] == ["20240105", "20240104"] and "한도" in first["stopped"] and first["left"] == {"pork": 2}
    assert go(tmp_path, server, limit=2)["saved"] == 0  # 같은 날 다시 돌려도 한도를 넘지 않는다
    rest = go(tmp_path, server, limit=10)
    assert [d for _, d, _ in server.asked] == ["20240105", "20240104", "20240103", "20240102"] and rest["left"] == {"pork": 0}
    assert (tmp_path / "pork/20240103.jsonl").read_text() == ""  # 휴장일도 받은 날이다
    assert json.loads((tmp_path / "pork/20240102.jsonl").read_text())["auctYmd"] == "20240102"


def test_fetch_ekape6_fixes_definitions(tmp_path):
    server = Server()
    go(tmp_path, server, items=("pork", "beef"), span=("2024-01-02", "2024-01-02"))
    asked = {path: params for path, _, params in server.asked}
    assert asked["pigGrade"]["skinYn"] == "Y"
    assert (asked["cattle"]["breedCd"], asked["cattle"]["sexCd"]) == ("024001", "025003")
    wrong = go(tmp_path / "b", Server(skin="전체"))
    assert "정의" in wrong["stopped"] and wrong["saved"] == 0


def test_fetch_ekape6_skips_only_days_of_the_same_definition(tmp_path):
    old = tmp_path / "have/pork"
    old.mkdir(parents=True)
    (old / "a.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in (
        {"auctYmd": "20240105", "skinNm": "탕박"}, {"auctYmd": "20240104", "skinNm": "전체"})))
    assert F.missing(tmp_path / "out", [tmp_path / "have"], "pork", *SPAN) == ["20240104", "20240103", "20240102"]


@pytest.mark.parametrize("code", ["99", "22"])
def test_fetch_ekape6_stops_at_once_on_refusal(tmp_path, code):
    server = Server({"20240104": [code]})
    result = go(tmp_path, server)
    assert code in result["stopped"] and len(server.asked) == 2 and not (tmp_path / "pork/20240104.jsonl").exists()


def test_fetch_ekape6_retries_and_never_shows_the_key(tmp_path, capsys):
    server = Server({"20240105": ["503", "drop"], "20240104": ["drop"] * 3})
    result = go(tmp_path, server)
    assert result["failed"] == 1 and result["left"] == {"pork": 1} and result["saved"] == 3
    assert json.loads((tmp_path / "usage.json").read_text()) == {str(F.today().date()): 8}  # 다시 부른 것도 센다
    shown = capsys.readouterr()
    assert KEY not in shown.out + shown.err + json.dumps(result)
    assert go(tmp_path, server)["left"] == {"pork": 0}


def test_fetch_ekape6_does_not_call_a_recent_blank_a_holiday(tmp_path):
    recent = str((F.today() - pd.offsets.BDay(1)).date())
    day = recent.replace("-", "")
    go(tmp_path, Server(closed=(day,)), span=(recent, recent))
    if pd.Timestamp(recent) > F.today() - pd.Timedelta(days=F.SETTLE):
        assert not (tmp_path / f"pork/{day}.jsonl").exists()
