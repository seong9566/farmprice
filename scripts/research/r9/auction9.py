"""서울시 도매시장 경매(OA-2662)의 품목별 하루 지수와, 조사 도매가보다 앞서 움직인 만큼을 잰 특징.

    python scripts/research/r9/auction9.py --garak out/garak_daily.parquet --series out/series8.parquet --out out/auction9.parquet

경매가 수준은 조사 가격과 정의가 달라 쓰지 않는다. 특 등급 값의 로그 평균으로 하루 지수를 만들고, 그 지수의 최근 움직임에서 조사 가격의
같은 기간 움직임을 뺀 값만 쓴다. 시기 A·B·C(품종 칸의 유무)는 이어 붙이지 않는다. 날짜 d의 값은 d일 새벽까지 끝난 경매다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# 줄 → (A·B 시기의 품목 이름들, C 시기의 품목 이름)
ITEMS = {
    "onion": (["양파"], "양파"), "clove": (["마늘"], "마늘"), "apple": (["사과"], "사과"), "apple_rep": (["사과"], "사과"), "apple_hongro": (["사과"], "사과"),
    "apple_tsugaru": (["사과"], "사과"), "pear": (["배"], "배"), "pear_rep": (["배"], "배"), "pear_wonhwang": (["배"], "배"),
    **{k: (["배추"], "배추") for k in ("baechu", "baechu_spring", "baechu_highland", "baechu_fall", "baechu_winter")},
    **{k: (["무"], "무") for k in ("radish", "radish_spring", "radish_highland", "radish_fall", "radish_winter")},
    "yangbaechu": (["양배추"], "양배추"), "carrot": (["당근"], "당근"), "lettuce_red": (["상추"], "상추"), "lettuce_green": (["상추"], "상추"), "spinach": (["시금치"], "시금치"),
    "daepa": (["대파"], "파(미구분)"), "jjokpa": (["쪽파"], "파(미구분)"),
    **{k: (["오이"], "오이") for k in ("cucumber_dadagi", "cucumber_chwi", "cucumber_gasi")}, "aehobak": (["애호박"], "호박(미구분)"),
    "tomato": (["토마토"], "토마토(미구분)"), "cherry": (["방울토마토"], "토마토(미구분)"), "cherry_daechu": (["방울토마토"], "토마토(미구분)"),
    **{k: (["풋고추"], "고추(미구분)") for k in ("pepper_green", "pepper_cheongyang", "pepper_kkwari", "pepper_oimat")},
    "paprika": (["파프리카"], "피망·파프리카(미구분)"), "eggplant": (["가지"], "가지"), "strawberry": (["딸기"], "딸기"), "watermelon": (["수박"], "수박"), "chamoe": (["참외"], "참외"),
    "citrus": (["감귤"], "감귤"), "citrus_noji": (["감귤"], "감귤"), "citrus_siseol": (["감귤"], "감귤"),
    **{k: (["포도"], "포도") for k in ("grape", "grape_campbell", "grape_geobong", "grape_shine")}, "peach": (["복숭아"], "복숭아"),
    "persimmon": (["단감"], "감(미구분)"), "potato": (["감자"], "감자"), "sweetpotato": (["고구마"], "고구마"),
}
COLS = ["au_gap3", "au_gap7", "au_chg3", "au_chg7", "au_cnt7"]


def index_of(d: pd.DataFrame, names: list[str], era: str) -> pd.DataFrame:
    """하루 지수(로그)와 건수. 특 등급, 값이 정상인 줄만. 단위가 섞이지 않게 (단위, 품종 묶음) 칸의 평소 수준을 뺀 뒤 건수로 평균한다."""
    q = d[(d.era == era) & d["item"].isin(names) & (d.grade == "특(1등)") & ~d.imported & (d.price_kg_median > 0)]
    if q.empty:
        return pd.DataFrame(columns=["x", "cnt"])
    q = q.assign(cell=q.unit + "|" + q.variety_group.fillna(""), lx=np.log(q.price_kg_median), w=q.n_distinct.clip(upper=200).astype(float)).sort_values("date")
    # 칸의 평소 수준: 그 칸이 앞서 거래된 날들의 값(지난 60번)에서 그날 전체 수준을 뺀 것. 앞선 값만 쓴다
    day = q.groupby("date").apply(lambda g: np.average(g.lx, weights=g.w), include_groups=False)
    q["rel"] = q.lx - q.date.map(day)
    q["base"] = q.groupby("cell").rel.transform(lambda s: s.shift(1).rolling(60, min_periods=5).mean())
    q = q[q.base.notna()]
    out = pd.DataFrame({"x": q.groupby("date").apply(lambda g: np.average(g.lx - g.base, weights=g.w), include_groups=False), "cnt": q.groupby("date").n.sum()})
    return out[out.cnt >= 3]


def features(ix: pd.DataFrame, s: pd.Series) -> pd.DataFrame:
    """조사일 d마다: 경매 지수의 최근 3일(7일) 평균과 그 앞 14일 평균의 차, 그것에서 조사 가격의 같은 차를 뺀 값."""
    days = pd.date_range(min(ix.index.min(), s.index.min()), s.index.max())
    a, k = ix.x.reindex(days), s.reindex(days)
    out = pd.DataFrame(index=days)
    for n in (3, 7):
        am = a.rolling(n, min_periods=2).mean()
        out[f"au_chg{n}"] = am - a.shift(n).rolling(14, min_periods=6).mean()
        # 수준 차(경매 − 조사)가 지난 60일의 평소 차보다 얼마나 벌어졌나. 조사 쪽은 오늘 값
        diff = (a.rolling(3, min_periods=1).mean() - k.ffill(limit=4))
        out[f"au_gap{n}"] = (am - k.ffill(limit=4)) - diff.shift(5).rolling(60, min_periods=20).median()
    out["au_cnt7"] = np.log(ix.cnt.reindex(days).rolling(7).sum() / ix.cnt.reindex(days).rolling(56, min_periods=25).sum() * 8)
    return out.reindex(s.index)


def build(garak: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    parts, cache = [], {}
    for key, (names, late) in ITEMS.items():
        s = series[series.key == key].set_index("date").x
        if s.empty:
            continue
        f = None
        for era in "ABC":
            who = (tuple(names) if era != "C" else (late,), era)
            if who not in cache:
                cache[who] = index_of(garak, list(who[0]), era)
            ix = cache[who]
            if len(ix) < 60:
                continue
            for _, part in ix.groupby((ix.index.to_series().diff().dt.days > 20).cumsum()):  # 긴 공백은 따로
                if len(part) < 40:
                    continue
                g = features(part, s[(s.index >= part.index[0]) & (s.index <= part.index[-1])]) if ((s.index >= part.index[0]) & (s.index <= part.index[-1])).sum() > 40 else None
                if g is not None:
                    f = g if f is None else pd.concat([f, g])
        if f is not None:
            parts.append(f.assign(key=key).rename_axis("date").reset_index())
    return pd.concat(parts, ignore_index=True)[["key", "date", *COLS]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--garak", type=Path, required=True)
    ap.add_argument("--series", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = build(pd.read_parquet(a.garak), pd.read_parquet(a.series))
    out.to_parquet(a.out)
    print(out.shape, out.date.min(), out.date.max())
    print(out.groupby("key").au_gap3.agg(["count", "std"]).round(3).to_string())
