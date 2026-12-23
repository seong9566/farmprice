"""흩어진 원본을 품목·월별 표 하나로 합친다.

가격은 모두 원/kg이다. 도매가는 aT 조사의 **중도매인 판매가격**(5대 도시)이라 농가가 받는
경락가와 다르고, 마늘은 도·소매 모두 **깐마늘** 가격이다. 통마늘(난지형 피마늘) 도매가는 마늘 행의
bulb 칸에 따로 넣는다.

연 단위 통계(면적·생산량)는 그해 모든 달에 같은 값을 넣는다. 면적은 그해 봄, 생산량은 여름에
발표되므로 예측 입력으로 쓸 때는 발표 시점을 따로 따져야 한다.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import pandas as pd

ITEMS = ("onion", "garlic")
GRADES = {"상품": "", "중품": "_mid"}
# 2018년부터 깐마늘(국산)이 대서·남도로 나뉜다. 남도는 서울에서만 꾸준히 조사돼 대서로 잇는다.
WHOLESALE_VARIETIES = {
    "onion": ("양파", "햇양파"),
    "garlic": ("깐마늘(국산)", "깐마늘(대서)", "햇깐마늘(대서)"),
}
BULB_VARIETIES = ("난지", "난지(대서)", "햇난지(대서)")
MAX_CARRY = 6  # 2024-12~2025-04처럼 다섯 달 비기도 한다. 이보다 길면 빈칸으로 둬 사람이 확인한다
# 조사 도시가 13곳에서 24곳으로 늘어서, 거의 모든 달에 있는 도시만 써야 평균이 흔들리지 않는다.
MIN_CITY_COVERAGE = 0.95
HS_FORMS = {
    "070310": "fresh", "070320": "fresh", "071080": "frozen", "071190": "brined",
    "071220": "dried", "071290": "dried", "200190": "pickled",
}
KOSIS_COLUMNS = {"면적": "area_ha", "10a당 생산량": "yield_kg_10a", "생산량": "production_t"}


def load_raw(data_dir: Path, source: str, item: str) -> pd.DataFrame:
    files = sorted((data_dir / "raw" / source / item).glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"원본이 없습니다: {data_dir / 'raw' / source / item}")
    frames = [pd.read_json(f, lines=True, dtype=False) for f in files]
    # 기간이 겹치게 다시 받은 파일이 있어도 두 번 세지 않는다.
    return pd.concat(frames, ignore_index=True).drop_duplicates(ignore_index=True)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _city_mean(df: pd.DataFrame) -> pd.Series:
    """도시 안에서 품종을 평균한 뒤 도시를 똑같은 비중으로 평균한다."""
    by_city = df.groupby(["month", "sgg_cd"]).kg.mean().unstack()
    steady = by_city.columns[by_city.notna().mean() >= MIN_CITY_COVERAGE]
    return by_city[steady].mean(axis=1)


def monthly_prices(raw: pd.DataFrame, item: str) -> pd.DataFrame:
    df = raw.assign(
        month=pd.PeriodIndex(raw.exmn_ym, freq="M"),
        kg=_num(raw.pmm_avgprc) / _num(raw.unit_sz),
    )
    df = df[(df.unit == "kg") & (df.kg > 0)]
    wholesale = df[(df.se_nm == "중도매") & df.vrty_nm.isin(WHOLESALE_VARIETIES[item])]
    # 2018-01에는 옛 품종과 새 품종이 겹친다. 옛 품종이 있는 달은 옛 품종만 쓴다.
    if item == "garlic":
        old = wholesale[wholesale.vrty_nm == "깐마늘(국산)"]
        wholesale = pd.concat([old, wholesale[~wholesale.month.isin(old.month)]])
    retail = df[df.se_nm == "소매"]
    out = {}
    for grade, suffix in GRADES.items():
        out[f"wholesale{suffix}"] = _city_mean(wholesale[wholesale.grd_nm == grade])
        out[f"retail{suffix}"] = _city_mean(retail[retail.grd_nm == grade])
    return pd.DataFrame(out).round(0)


def bulb_prices(raw: pd.DataFrame) -> pd.Series:
    """난지형 피마늘(통마늘) 중도매가(상품), 원/kg. 5대 도시 가운데 조사된 곳의 평균이다.

    한 도시가 몇 달씩 빠지는 일이 잦아 도시를 고정하지 않는다. 농업관측센터도 이렇게 평균한다.
    남도는 2020-06~2023-05에만 따로 조사돼 빼고, 난지에서 나뉜 대서로 잇는다(깐마늘과 같다).
    """
    df = raw.assign(month=pd.PeriodIndex(raw.exmn_ym, freq="M"),
                    kg=_num(raw.pmm_avgprc) / _num(raw.unit_sz))
    keep = ((df.se_nm == "중도매") & (df.grd_nm == "상품") & (df.unit == "kg") & (df.kg > 0)
            & df.vrty_nm.isin(BULB_VARIETIES))
    if not keep.any():
        raise ValueError(f"난지형 피마늘 중도매가가 없습니다: {sorted(df.vrty_nm.unique())}")
    return df[keep].groupby(["month", "sgg_cd"]).kg.mean().groupby("month").mean().round(0)


def add_bulb(prices: pd.DataFrame, bulb: pd.Series) -> pd.DataFrame:
    """통마늘 가격을 붙인다. 조사가 없던 달은 앞달 값을 잇고 bulb_carried로 표시한다.

    같은 달의 깐마늘과 통마늘은 한꺼번에 등록되므로, 깐마늘만 있는 달은 늦은 것이 아니라 조사가 없던 달이다.
    """
    surveyed = bulb.reindex(prices.index)
    filled = surveyed.ffill(limit=MAX_CARRY)
    return prices.assign(bulb=filled, bulb_carried=surveyed.isna() & filled.notna())


def yearly_supply(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[raw.C1 == "00"].assign(
        year=raw.PRD_DE.astype(int), value=_num(raw.DT),
        column=raw.ITM_NM.str.split(":").str[1].map(KOSIS_COLUMNS),
    )
    return df.pivot(index="year", columns="column", values="value").dropna(how="all").round(1)


def monthly_imports(raw: pd.DataFrame) -> pd.DataFrame:
    """형태별 수입량(톤)과 신선 수입단가(달러/kg). 수입이 없는 달은 0톤이고 단가는 빈칸이다."""
    df = raw.assign(
        month=pd.PeriodIndex(raw.year.str.replace(".", "-"), freq="M"),
        form=raw.hsCd.str[:6].map(HS_FORMS), kg=_num(raw.impWgt), usd=_num(raw.impDlr),
    )
    out = (df.groupby(["month", "form"]).kg.sum().unstack(fill_value=0) / 1000).round(1)
    out.columns = [f"import_{c}_t" for c in out.columns]
    fresh = df[df.form == "fresh"].groupby("month")[["usd", "kg"]].sum()
    out["import_fresh_usd_kg"] = (fresh.usd / fresh.kg.where(fresh.kg > 0)).round(3)
    return out


def monthly_weather(raw: pd.DataFrame, last_full_month: pd.Period) -> pd.DataFrame:
    """주산지 4개 지점 평균. 강수·일조는 지점별 월 합계의 평균이다."""
    df = raw.assign(month=pd.PeriodIndex(raw.tm.str[:7], freq="M"))
    df = df[df.month <= last_full_month]
    for c in ("avgTa", "minTa", "sumRn", "sumSsHr"):
        df[c] = _num(df[c])
    by_station = df.groupby(["month", "stnId"]).agg(
        temp_avg_c=("avgTa", "mean"), temp_min_c=("minTa", "min"),
        rain_mm=("sumRn", "sum"), sunshine_h=("sumSsHr", "sum"),
    )
    return by_station.groupby("month").mean().round(1)


def krei_december() -> pd.DataFrame:
    """농업관측센터 12월호가 밝힌 다음 해 재배면적과 11월 말 재고의 전년 대비 증감률(%)."""
    path = resources.files("farmprice.model") / "krei_december.csv"
    with path.open(encoding="utf-8") as f:
        return pd.read_csv(f)


def build_panel(data_dir: Path, weather: bool = True) -> pd.DataFrame:
    """weather=False면 예측 계산에 쓰지 않는 기상 원본 없이 만든다."""
    frames = []
    outlook = krei_december().set_index(["item", "target_year"])[["area_yoy_pct", "stock_yoy_pct"]]
    for item in ITEMS:
        prices = monthly_prices(load_raw(data_dir, "monthly_price", item), item)
        if item == "garlic" and (data_dir / "raw" / "monthly_price" / "garlic_bulb").exists():
            prices = add_bulb(prices, bulb_prices(load_raw(data_dir, "monthly_price", "garlic_bulb")))
        panel = prices.join(monthly_imports(load_raw(data_dir, "customs_trade", item)))
        if weather:
            panel = panel.join(
                monthly_weather(load_raw(data_dir, "asos", item), prices.index.max())
            )
        panel.insert(0, "item", item)
        panel.insert(1, "year", panel.index.year)
        panel.insert(2, "mon", panel.index.month)
        panel = panel.join(yearly_supply(load_raw(data_dir, "kosis_area", item)), on="year")
        # 전년 12월에 이미 나온 숫자라 그해 1월부터 예측에 써도 된다.
        panel = panel.join(outlook.add_prefix("prev_dec_krei_"), on=["item", "year"])
        frames.append(panel)
    return pd.concat(frames).rename_axis("month").reset_index()
