"""8차 공통 자료: aT 일별 도매가(중도매인 판매가격)에서 품목 × 품종(작형)마다 일별 줄을 만든다.

    python scripts/research/r8/series8.py --kamis <kamis_wholesale 폴더> --out out/r8     # series8.parquet, series_meta.csv

- 한 줄 = 한 품종 × 한 등급(상품, 포도는 L과, 감귤은 M과) × 한 단위. 단위나 품종 이름이 다른 조사는 잇지 않는다.
- 날마다 도시별 가격을 5개 도시로 평균한다. 빠진 도시는 앞 조사 값을 다섯 번까지 잇고, 그날 3개 도시 이상 조사되고
  다섯 도시가 모두 채워진 날만 쓴다(4차 official.index_of 와 같은 규칙).
- 대표 줄(rep): 작형이 번갈아 나오는 품목(배추, 무, 감귤, 방울토마토)은 그날 조사된 작형의 평균, 사과·배는 aT 월 조사 품종 규칙.
값 x 는 원/kg(또는 원/개)의 로그, mid 는 아래 등급, spread 는 도시 간 로그 가격 표준편차다.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = ("1101", "2100", "2200", "2401", "2501")
# key: (품목 이름, 한글 표시, 품종 이름들(앞의 것 우선), 부류, 종류)
#   종류 old=기존 품목의 공식 주 품종 줄, new=신규 품목의 주 줄, var=세부 품종·작형 줄
S = {
    "onion": ("양파", "양파", ("양파", "햇양파"), "spice", "old"),
    "clove": ("깐마늘(국산)", "깐마늘", ("깐마늘(국산)", "깐마늘(대서)", "햇깐마늘(대서)"), "spice", "old"),
    "apple": ("사과", "사과(후지)", ("후지",), "fruit", "old"),
    "pear": ("배", "배(신고)", ("신고",), "fruit", "old"),
    "bulb_daeseo": ("피마늘", "통마늘(난지 대서)", ("난지(대서)",), "spice", "old"),
    "bulb_nanji": ("피마늘", "통마늘(난지, ~2020-06)", ("난지",), "spice", "var"),
    "bulb_hanji": ("피마늘", "통마늘(한지)", ("한지",), "spice", "var"),
    "onion_new": ("양파", "햇양파", ("햇양파",), "spice", "var"),
    "apple_hongro": ("사과", "사과(홍로)", ("홍로",), "fruit", "var"),
    "apple_tsugaru": ("사과", "사과(쓰가루)", ("쓰가루(아오리)",), "fruit", "var"),
    "pear_wonhwang": ("배", "배(원황)", ("원황",), "fruit", "var"),
    "baechu_spring": ("배추", "배추(봄)", ("봄",), "leaf", "var"),
    "baechu_highland": ("배추", "배추(고랭지)", ("여름(고랭지)",), "leaf", "var"),
    "baechu_fall": ("배추", "배추(가을)", ("가을",), "leaf", "var"),
    "baechu_winter": ("배추", "배추(월동)", ("월동",), "leaf", "var"),
    "radish_spring": ("무", "무(봄)", ("봄",), "leaf", "var"),
    "radish_highland": ("무", "무(고랭지)", ("고랭지",), "leaf", "var"),
    "radish_fall": ("무", "무(가을)", ("가을",), "leaf", "var"),
    "radish_winter": ("무", "무(월동)", ("월동",), "leaf", "var"),
    "yangbaechu": ("양배추", "양배추", ("양배추",), "leaf", "new"),
    "carrot": ("당근", "당근(무세척 국산)", ("무세척(국산)",), "leaf", "new"),
    "lettuce_red": ("상추", "상추(적)", ("적",), "leaf", "new"),
    "lettuce_green": ("상추", "상추(청)", ("청",), "leaf", "var"),
    "spinach": ("시금치", "시금치", ("시금치",), "leaf", "new"),
    "daepa": ("파", "대파", ("대파",), "leaf", "new"),
    "jjokpa": ("파", "쪽파", ("쪽파",), "leaf", "new"),
    "cucumber_dadagi": ("오이", "오이(다다기)", ("다다기계통",), "fruitveg", "new"),
    "cucumber_chwi": ("오이", "오이(취청)", ("취청",), "fruitveg", "var"),
    "cucumber_gasi": ("오이", "오이(가시)", ("가시계통",), "fruitveg", "var"),
    "aehobak": ("호박", "애호박", ("애호박",), "fruitveg", "new"),
    "tomato": ("토마토", "토마토", ("토마토",), "fruitveg", "new"),
    "cherry_old": ("방울토마토", "방울토마토(~2022-04)", ("방울토마토",), "fruitveg", "var"),
    "cherry_daechu": ("방울토마토", "대추방울토마토", ("대추방울토마토",), "fruitveg", "var"),
    "pepper_green": ("풋고추", "풋고추(녹광 등)", ("풋고추(녹광 등)",), "fruitveg", "new"),
    "pepper_cheongyang": ("풋고추", "청양고추", ("청양고추",), "fruitveg", "var"),
    "pepper_kkwari": ("풋고추", "꽈리고추", ("꽈리고추",), "fruitveg", "var"),
    "pepper_oimat": ("풋고추", "오이맛고추", ("오이맛고추",), "fruitveg", "var"),
    "paprika": ("파프리카", "파프리카", ("파프리카",), "fruitveg", "new"),
    "eggplant": ("가지", "가지", ("가지",), "fruitveg", "new"),
    "strawberry": ("딸기", "딸기(설향)", ("설향",), "fruitveg", "new"),
    "watermelon": ("수박", "수박", ("수박",), "fruitveg", "new"),
    "chamoe": ("참외", "참외", ("참외",), "fruitveg", "new"),
    "citrus_old": ("감귤", "감귤(~2018-01)", ("감귤",), "fruit", "var"),
    "citrus_noji": ("감귤", "감귤(노지)", ("노지",), "fruit", "var"),
    "citrus_siseol": ("감귤", "감귤(시설)", ("시설",), "fruit", "var"),
    "grape_campbell": ("포도", "포도(캠벨얼리)", ("캠벨얼리",), "fruit", "var"),
    "grape_geobong": ("포도", "포도(거봉)", ("거봉",), "fruit", "var"),
    "grape_shine": ("포도", "포도(샤인머스캣)", ("샤인머스켓",), "fruit", "var"),
    "grape_mba": ("포도", "포도(MBA)", ("MBA",), "fruit", "var"),
    "peach": ("복숭아", "복숭아(백도)", ("백도",), "fruit", "new"),
    "persimmon": ("단감", "단감(부유)", ("부유",), "fruit", "new"),
    "potato": ("감자", "감자(수미 노지)", ("수미(노지)",), "grain", "new"),
    "sweetpotato": ("고구마", "고구마(밤)", ("밤",), "grain", "new"),
    "rice": ("쌀", "쌀(20kg)", ("20kg",), "grain", "new"),
}
TOP = {"포도": "L과", "감귤": "M과"}
LOW = {"포도": "M과", "감귤": "S과"}
# 대표 줄: 그날 조사된 작형의 평균. 서로 단위가 같은 작형만 묶는다
REP = {
    "baechu": ("배추", ("baechu_spring", "baechu_highland", "baechu_fall", "baechu_winter"), "leaf"),
    "radish": ("무", ("radish_spring", "radish_highland", "radish_fall", "radish_winter"), "leaf"),
    "citrus": ("감귤", ("citrus_old", "citrus_noji", "citrus_siseol"), "fruit"),
    "cherry": ("방울토마토", ("cherry_old", "cherry_daechu"), "fruitveg"),
    "grape": ("포도", ("grape_campbell", "grape_geobong", "grape_shine", "grape_mba"), "fruit"),
}
MONTH_RULE = {"apple_rep": ("사과", {8: "apple_tsugaru", 9: "apple_hongro", 10: "apple_hongro"}, "apple"),
              "pear_rep": ("배", {8: "pear_wonhwang"}, "pear")}
# 32개 품목 → 주 줄
ITEM32 = {"양파": "onion", "통마늘": "bulb_daeseo", "깐마늘": "clove", "사과": "apple", "배": "pear", "한우": "beef", "돼지": "pork",
          "배추": "baechu", "무": "radish", "양배추": "yangbaechu", "당근": "carrot", "상추": "lettuce_red", "시금치": "spinach", "대파": "daepa", "쪽파": "jjokpa",
          "오이": "cucumber_dadagi", "애호박": "aehobak", "토마토": "tomato", "방울토마토": "cherry", "풋고추": "pepper_green", "파프리카": "paprika", "가지": "eggplant",
          "딸기": "strawberry", "수박": "watermelon", "참외": "chamoe", "감귤": "citrus", "포도": "grape", "복숭아": "peach", "단감": "persimmon",
          "감자": "potato", "고구마": "sweetpotato", "쌀": "rice"}


def load(kamis: Path) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(str(kamis / "*.csv.gz")))], ignore_index=True)
    d = d[d.sgg_cd.isin(CITIES)]
    p = pd.to_numeric(d.exmn_dd_avg_prc, errors="coerce") / pd.to_numeric(d.unit_sz, errors="coerce")
    return d.assign(p=p, date=pd.to_datetime(d.exmn_ymd))[lambda t: t.p > 0]


def city_table(d: pd.DataFrame, item: str, names: tuple[str, ...], grade: str) -> pd.DataFrame:
    t = d[(d.item_nm == item) & d.vrty_nm.isin(names) & (d.grd_nm == grade)]
    if item == "깐마늘(국산)":  # 운영 코드처럼 옛 품종이 있는 달은 옛 품종만 쓴다
        t = d[d.item_nm.str.startswith("깐마늘") & d.vrty_nm.isin(names) & (d.grd_nm == grade)]
    t = t.assign(rank=t.vrty_nm.map({v: i for i, v in enumerate(names)})).sort_values("rank").drop_duplicates(["date", "sgg_cd"])
    return t.pivot(index="date", columns="sgg_cd", values="p").reindex(columns=list(CITIES)).sort_index()


def index_of(city: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """strict: 4차 규칙(다섯 도시 모두). 아니면 이 품종을 꾸준히 조사하는 도시(조사일의 80% 이상)만 쓰고 한 도시가 빠져도 받는다.

    오이처럼 품종마다 조사 도시가 다르거나 도중에 한 도시의 조사가 끊긴 줄을 살리기 위한 규칙이다."""
    if not strict:
        city = city.dropna(how="all")
        core = city.columns[city.notna().mean() >= 0.8]
        if len(core) < 2:
            return pd.DataFrame({"x": [], "spread": [], "seoul": []}, index=pd.DatetimeIndex([], name="date"))
        city = city[core]
    filled = city.ffill(limit=5)
    need = city.shape[1] if strict else max(2, city.shape[1] - 1)
    ok = (city.notna().sum(axis=1) >= min(3, need)) & (filled.notna().sum(axis=1) >= need)
    f = filled[ok]
    if "1101" not in f:
        f = f.assign(**{"1101": np.nan})
    body = f.drop(columns="1101") if f["1101"].isna().all() else f
    return pd.DataFrame({"x": np.log(body.mean(axis=1)), "spread": np.log(body).std(axis=1), "seoul": np.log(f["1101"])})


def build(kamis: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d, parts, meta = load(kamis), [], []
    for key, (item, ko, names, cat, kind) in S.items():
        old = key == "citrus_old"  # 2018-01 이전 감귤은 상품·중품으로 조사했다
        strict = kind == "old" and not key.startswith("bulb")
        top = index_of(city_table(d, item, names, "상품" if old else TOP.get(item, "상품")), strict)
        low = index_of(city_table(d, item, names, "중품" if old else LOW.get(item, "중품")), strict).x.rename("mid")
        t = top.join(low).assign(key=key).reset_index()
        parts.append(t)
        meta.append({"key": key, "item": item.replace("(국산)", "").replace("피마늘", "통마늘").replace("호박", "애호박") if key != "jjokpa" and key != "daepa" else ko,
                     "ko": ko, "cat": cat, "kind": kind, "unit": d[(d.item_nm == item) & d.vrty_nm.isin(names)].unit.mode().iat[0] if len(t) else ""})
    s = pd.concat(parts, ignore_index=True)
    wide = s.pivot(index="date", columns="key", values="x")
    for key, (item, members, cat) in REP.items():
        w = np.exp(wide[list(members)])
        x = np.log(w.mean(axis=1)).dropna()
        parts.append(pd.DataFrame({"date": x.index, "x": x.to_numpy(), "spread": np.nan, "seoul": np.nan, "mid": np.nan, "key": key}))
        meta.append({"key": key, "item": item, "ko": f"{item}(대표: 그날 조사된 작형·품종 평균)", "cat": cat, "kind": "rep", "unit": "kg"})
    for key, (item, rule, main) in MONTH_RULE.items():
        col = pd.Series(wide.index.month, index=wide.index).map(lambda m: rule.get(m, main))
        x = pd.Series([wide.at[day, c] for day, c in col.items()], index=wide.index).dropna()
        parts.append(pd.DataFrame({"date": x.index, "x": x.to_numpy(), "spread": np.nan, "seoul": np.nan, "mid": np.nan, "key": key}))
        meta.append({"key": key, "item": item, "ko": f"{item}(대표: aT 월 조사 품종)", "cat": "fruit", "kind": "rep", "unit": "kg"})
    s = pd.concat(parts, ignore_index=True).sort_values(["key", "date"]).reset_index(drop=True)
    m = pd.DataFrame(meta)
    g = s.groupby("key").date
    m = m.merge(pd.DataFrame({"first": g.min(), "last": g.max(), "days": g.size(), "years": s.groupby("key").date.apply(lambda q: q.dt.year.nunique())}), on="key", how="left")
    return s, m


def livestock(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """7차의 한우·돼지 일별 경락가 줄(구간 수준을 맞춘 x)과 도축 마릿수."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent / "r7"))
    import data7 as X

    parts, meta = [], []
    for item, ko in (("beef", "한우(경락가)"), ("pork", "돼지(경락가)")):
        d = X.live_days(data_dir, item)
        parts.append(pd.DataFrame({"date": d.index, "x": d.x.to_numpy(), "heads": d.heads.to_numpy(), "key": item}))
        meta.append({"key": item, "item": ko[:2], "ko": ko, "cat": "live", "kind": "old", "unit": "kg", "first": d.index.min(), "last": d.index.max(), "days": len(d), "years": d.index.year.nunique()})
    return pd.concat(parts, ignore_index=True), pd.DataFrame(meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamis", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    s, m = build(a.kamis)
    ls, lm = livestock(a.data_dir)
    s, m = pd.concat([s, ls], ignore_index=True), pd.concat([m, lm], ignore_index=True)
    s.to_parquet(a.out / "series8.parquet")
    m.to_csv(a.out / "series_meta.csv", index=False)
    print(m.to_string())
