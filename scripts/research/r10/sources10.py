"""10차 운영 시스템의 수집: 가격 원천마다 증분으로 받아 저장소에 넣을 모양으로 바꾼다. 한 원천이 실패해도 나머지는 계속한다.

  kamis    aT 5개 도시 중도매 가격(공공데이터포털 15156062). 부류 100·200·400, 하루치 약 350줄
  auction  축평원 한우 거세·돼지 탕박 경락가(15058822)
  parts    다봄 부분육 도매가: 자동으로 받지 않는다. inbox/parts 폴더에 사람이 저장한 화면이 있으면 읽는다
  ops      지금 운영 중인 화면의 월 예측(web/data). 비교 기준으로 기록하려고 읽는다
"""

from __future__ import annotations

import re
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import parts10

KAMIS_URL = "https://apis.data.go.kr/B552845/perRegion/price"
EKAPE = "http://data.ekape.or.kr/openapi-data/service/user/grade"
CITIES, CATEGORIES = ("1101", "2100", "2200", "2401", "2501"), ("100", "200", "400")
OVERLAP = 14  # 이미 받은 날도 두 주는 다시 받아 고쳐진 값을 찾는다
FIELDS = ["sgg_cd", "item_nm", "vrty_nm", "grd_nm", "unit", "unit_sz"]


class SchemaChanged(RuntimeError):
    """응답에 있어야 할 칸이 없다. 조용히 넘기지 않는다."""


def call(session, url: str, params: dict, xml: bool, tries: int, wait: float) -> dict:
    """연결 실패·5xx·깨진 응답은 다시 시도한다. 4xx(키 오류)는 바로 멈춘다. 오류 글에 키를 남기지 않는다."""
    from farmprice.httpclient import xml_to_dict

    err = ""
    for i in range(tries):
        try:
            r = session.get(url, params=params, timeout=30)
            if 400 <= r.status_code < 500 and r.status_code != 429:
                raise PermissionError(f"HTTP {r.status_code}")
            if r.status_code >= 429:
                raise ConnectionError(f"HTTP {r.status_code}")
            return xml_to_dict(r.text) if xml else r.json()
        except PermissionError:
            raise
        except Exception as e:  # noqa: BLE001
            err = type(e).__name__ if "serviceKey" in str(e) else f"{type(e).__name__}: {str(e)[:120]}"
            if i < tries - 1:
                time.sleep(wait * 2**i)
    raise ConnectionError(f"{url.split('?')[0]} {tries}회 실패({err})")


def number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def items(payload: dict) -> tuple[list[dict], int | None]:
    if isinstance(payload, dict) and "OpenAPI_ServiceResponse" in payload:  # 키 오류·한도 초과를 HTTP 200으로 알리는 공공데이터포털 형식
        h = payload["OpenAPI_ServiceResponse"].get("cmmMsgHeader") or {}
        raise PermissionError(f"포털 오류 {h.get('returnReasonCode')}: {h.get('returnAuthMsg') or h.get('errMsg')}")
    from farmprice.collectors.base import data_go_kr_items

    got, total = data_go_kr_items(payload)
    return got, total


def kamis(session, key: str, first: date, last: date, base: str = KAMIS_URL, tries: int = 5, wait: float = 1.0) -> pd.DataFrame:
    rows = []
    for cat in CATEGORIES:
        for city in CITIES:
            page, seen = 1, 0
            while True:
                p = {"serviceKey": key, "returnType": "json", "cond[exmn_ymd::GTE]": first.strftime("%Y%m%d"), "cond[exmn_ymd::LTE]": last.strftime("%Y%m%d"), "cond[sgg_cd::EQ]": city,
                     "cond[ctgry_cd::EQ]": cat, "cond[se_cd::EQ]": "02", "pageNo": page, "numOfRows": 1000}
                got, total = items(call(session, base, p, False, tries, wait))
                rows += got
                seen += len(got)
                if not got or (seen >= total if total is not None else len(got) < 1000):
                    break
                page += 1
            if total is not None and seen < total:
                raise ConnectionError(f"kamis {cat}/{city}: {total}건 가운데 {seen}건만 받음")
    return kamis_rows(pd.DataFrame(rows))


def kamis_rows(d: pd.DataFrame) -> pd.DataFrame:
    if d.empty:
        return pd.DataFrame(columns=["series", "day", "value", "extra"])
    miss = [c for c in ["exmn_ymd", "exmn_dd_avg_prc", *FIELDS] if c not in d]
    if miss:
        raise SchemaChanged(f"kamis 응답에 {miss} 칸이 없다")
    v = number(d.exmn_dd_avg_prc)
    if v.notna().sum() < 0.5 * d.exmn_dd_avg_prc.notna().sum():
        raise SchemaChanged("kamis 가격 칸을 숫자로 읽을 수 없다")
    size = pd.to_numeric(d.unit_sz, errors="coerce").map(lambda x: f"{x:g}")
    out = pd.DataFrame({"series": d.sgg_cd.astype(str) + "|" + d.item_nm + "|" + d.vrty_nm + "|" + d.grd_nm + "|" + d.unit.fillna("") + "|" + size, "day": pd.to_datetime(d.exmn_ymd.astype(str)).dt.strftime("%Y-%m-%d"), "value": v, "extra": np.nan})
    return out[out.value > 0].reset_index(drop=True)


def kamis_frame(d: pd.DataFrame) -> pd.DataFrame:
    """저장소 줄 → 8차 series8.load가 돌려주는 모양."""
    s = d.series.drop_duplicates()
    k = pd.DataFrame(s.str.split("|").tolist(), columns=FIELDS, index=s.to_numpy())
    out = k.reindex(d.series.to_numpy()).reset_index(drop=True)
    out["p"] = d.value.to_numpy() / pd.to_numeric(out.unit_sz).to_numpy()
    out["date"] = pd.to_datetime(d.day).to_numpy()
    return out[out.sgg_cd.isin(CITIES)]


def auction(session, key: str, first: date, last: date, base: str = EKAPE, tries: int = 5, wait: float = 1.0) -> pd.DataFrame:
    rows, day = [], first
    while day <= last:
        for item, path, extra in (("beef", "auct/cattle", {"breedCd": "024001", "sexCd": "025003"}), ("pork", "auct/pigGrade", {"skinYn": "Y"})):
            ymd = day.strftime("%Y%m%d")
            got, _ = items(call(session, f"{base}/{path}", {"serviceKey": key, "startYmd": ymd, "endYmd": ymd, **extra}, True, tries, wait))
            rows += [{**r, "auctYmd": ymd, "_item": item} for r in got]
        day += timedelta(days=1)
    return auction_rows(rows)


def auction_rows(rows: list[dict]) -> pd.DataFrame:
    """등외를 뺀 전체 평균과 마릿수. 돼지는 제주를 뺀 칸."""
    out, used = [], 0
    for r in rows:
        if "gradeNm" not in r:
            raise SchemaChanged("경락가 응답에 gradeNm 칸이 없다")
        if r["gradeNm"] != "등외제외":
            continue
        amt, cnt = ("c_1101eTotAmt", "c_1101eTotCnt") if r["_item"] == "pork" else ("CTotAmt", "CTotCnt")
        if amt not in r or cnt not in r:
            raise SchemaChanged(f"경락가 응답에 {amt}/{cnt} 칸이 없다")
        used += 1
        v, n = number(pd.Series([r[amt], r[cnt]]))
        if v > 0 and n > 0:
            out.append({"series": r["_item"], "day": str(pd.Timestamp(r["auctYmd"]).date()), "value": float(v), "extra": float(n)})
    if rows and not used:
        raise SchemaChanged("경락가 응답에 '등외제외' 줄이 없다")
    return pd.DataFrame(out, columns=["series", "day", "value", "extra"])


def parts(inbox: Path, known: pd.DataFrame | None = None, now: pd.Timestamp | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """사람이 저장한 화면들. 저장한 때(파일 시각)까지 공표된 값만 받는다: 주는 끝나고 9일, 월은 10일 뒤. 그 전의 값은 중간 평균이다.

    같은 기간이 여러 화면에 있으면 나중에 저장한 화면의 값. 아는 값에서 2배 넘게 벗어난 값은 받지 않고 알린다."""
    now = now or pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None).normalize()
    got, bad = [], []
    files = sorted((p for p in inbox.iterdir() if re.search(r"\.html?$", p.name, re.IGNORECASE)) if inbox.exists() else [], key=lambda p: (p.stat().st_mtime, p.name))
    for p in files:
        try:
            d, b = parts10.read([p])
        except Exception as e:  # 파일 하나가 이상해도 나머지는 읽는다  # noqa: BLE001
            d, b = pd.DataFrame(), [{"file": p.name, "why": f"{type(e).__name__}: {str(e)[:100]}"}]
        bad += b
        if d.empty:
            bad += [] if b else [{"file": p.name, "why": "읽은 값이 없다(이름표나 숫자 모양 변경)"}]
            continue
        saved = min(now, pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC").tz_convert("Asia/Seoul").tz_localize(None).normalize())
        lag = pd.to_timedelta(d.freq.map({"W": 9, "M": 10}), unit="D")
        got.append(d[pd.to_datetime(d.end) + lag <= saved])
    d = pd.concat(got, ignore_index=True) if got else pd.DataFrame()
    if d.empty:
        return pd.DataFrame(columns=["series", "day", "value", "extra"]), bad
    out = pd.DataFrame({"series": d.species + "|" + d.grade + "|" + d.part + "|" + d.freq, "day": d.start.astype(str), "value": d.won.astype(float), "extra": np.nan}).drop_duplicates(["series", "day"], keep="last")
    if known is not None and len(known):
        ref = out.series.map(known.groupby("series").value.apply(lambda s: s.tail(26).median()))
        odd = (np.log(out.value / ref).abs() > np.log(2)).to_numpy()
        bad += [{"file": "", "why": f"아는 값에서 2배 넘게 벗어남: {r.series} {r.day} {r.value:g}"} for r in out[odd].itertuples()]
        out = out[~odd]
    return out.reset_index(drop=True), bad


def parts_frame(d: pd.DataFrame, species: str = "pork", grade: str = "all") -> tuple[pd.DataFrame, pd.DataFrame]:
    k = d.series.str.split("|", expand=True)
    q = d.assign(sp=k[0], gr=k[1], part=k[2], freq=k[3])
    q = q[(q.sp == species) & (q.gr == grade)]
    w = q[q.freq == "W"].assign(k=lambda x: pd.to_datetime(x.day)).pivot(index="k", columns="part", values="value")
    m = q[q.freq == "M"].assign(k=lambda x: pd.PeriodIndex(x.day.str[:7], freq="M")).pivot(index="k", columns="part", values="value")
    return np.log(w), np.log(m)


def ops(web: Path) -> pd.DataFrame:
    """운영 화면이 지금 보여 주는 월 도매가·경락가 예측(원). key, month, price."""
    out = []
    for folder in ("crops", "fruit", "livestock"):
        p = web / folder / "forecast.csv"
        if p.exists():
            out.append(pd.read_csv(p).assign(folder=folder))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
