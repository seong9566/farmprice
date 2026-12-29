"""10차 운영 시스템의 수집: 가격 원천마다 증분으로 받아 저장소에 넣을 모양으로 바꾼다. 한 원천이 실패해도 나머지는 계속한다.

  kamis    aT 5개 도시 중도매 가격(공공데이터포털 15156062). 부류 100·200·400, 하루치 약 350줄
  auction  축평원 한우 거세·돼지 탕박 경락가(15058822)
  parts    다봄 부분육 도매가: 자동으로 받지 않는다. inbox/parts 폴더에 사람이 저장한 화면이 있으면 읽는다
  ops      지금 운영 중인 화면의 월 예측(web/data). 비교 기준으로 기록하려고 읽는다
"""

from __future__ import annotations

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
        except Exception as e:
            err = type(e).__name__ if "serviceKey" in str(e) else f"{type(e).__name__}: {str(e)[:120]}"
            if i < tries - 1:
                time.sleep(wait * 2**i)
    raise ConnectionError(f"{url.split('?')[0]} {tries}회 실패({err})")


def items(payload: dict) -> tuple[list[dict], int]:
    from farmprice.collectors.base import data_go_kr_items

    got, total = data_go_kr_items(payload)
    return got, total or 0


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
                if seen >= total or not got:
                    break
                page += 1
            if seen < total:
                raise ConnectionError(f"kamis {cat}/{city}: {total}건 가운데 {seen}건만 받음")
    return kamis_rows(pd.DataFrame(rows))


def kamis_rows(d: pd.DataFrame) -> pd.DataFrame:
    if d.empty:
        return pd.DataFrame(columns=["series", "day", "value", "extra"])
    miss = [c for c in ["exmn_ymd", "exmn_dd_avg_prc", *FIELDS] if c not in d]
    if miss:
        raise SchemaChanged(f"kamis 응답에 {miss} 칸이 없다")
    v = pd.to_numeric(d.exmn_dd_avg_prc, errors="coerce")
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
    out = []
    for r in rows:
        if "gradeNm" not in r:
            raise SchemaChanged("경락가 응답에 gradeNm 칸이 없다")
        if r["gradeNm"] != "등외제외":
            continue
        amt, cnt = ("c_1101eTotAmt", "c_1101eTotCnt") if r["_item"] == "pork" else ("CTotAmt", "CTotCnt")
        v, n = pd.to_numeric(r.get(amt), errors="coerce"), pd.to_numeric(r.get(cnt), errors="coerce")
        if v > 0 and n > 0:
            out.append({"series": r["_item"], "day": str(pd.Timestamp(r["auctYmd"]).date()), "value": float(v), "extra": float(n)})
    return pd.DataFrame(out, columns=["series", "day", "value", "extra"])


def parts(inbox: Path) -> tuple[pd.DataFrame, list[dict]]:
    files = sorted(inbox.glob("*.html"))
    d, bad = parts10.read(files)
    if d.empty:
        return pd.DataFrame(columns=["series", "day", "value", "extra"]), bad
    now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None).normalize()
    end = pd.to_datetime(d.end)
    d = d[end < now]  # 끝나지 않은 달·주의 중간 평균은 넣지 않는다
    return pd.DataFrame({"series": d.species + "|" + d.grade + "|" + d.part + "|" + d.freq, "day": d.start.astype(str), "value": d.won.astype(float), "extra": np.nan}), bad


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
