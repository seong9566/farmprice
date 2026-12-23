"""한우·돼지의 월별 도매가(경락가)·소매가 예측.

현재 가격에 계절 변화를 더한다. 계절 변화는 최근 5년 동안 달마다 앞뒤 12개월 평균보다 얼마나 높거나
낮았는지다. 한우는 해마다 계절 모양이 달라 절반만 반영한다. 돼지 도매가만 이 값과 공개 시계열 AI 모델
(Chronos-2)의 예측을 반씩 섞는다. 근거는 docs/method-comparison.md에 있다.

- 도매가: 축산물품질평가원 월평균 경락가(등외 제외), 원/kg. 한우는 거세우, 돼지는 제주를 뺀 탕박
- 소매가: 한우 등심 1등급, 돼지 삼겹살, 원/100g
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model.panel import load_raw

ITEMS = ("beef", "pork")
MARKETS = ("wholesale", "retail")
RETAIL_CUT = {"beef": ("등심", "1등급"), "pork": ("삼겹살", "00")}
AI_BLEND = (("pork", "wholesale"),)  # 시험을 통과한 가격만 AI 모델과 섞는다
AI_MODEL = "amazon/chronos-2"
HORIZON = 13
SEASON_WEIGHT = {"beef": 0.5, "pork": 1.0}
MIN_MONTHS = 36  # 계절 변화를 구하는 데 필요한 최소 달 수
MIN_ERRORS = 24  # 범위를 구하는 데 필요한 최소 시험 수
INTERVAL = 0.8
FIRST_YEAR = 2017  # 예측할 달이 이 해부터인 시험만 정확도와 범위에 쓴다
# 이 가격은 더 앞선 해의 예측 오차까지 넣어 범위를 정한다. 2017년부터의 오차만 쓰면 실제로는 65%만 들어왔다.
RANGE_FROM = {("beef", "wholesale"): 2010}
LEADS = ((3, "1-3"), (6, "4-6"), (99, "7+"))


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def lead(h: int) -> str:
    return next(name for last, name in LEADS if h <= last)


def wholesale_prices(raw: pd.DataFrame, item: str) -> pd.Series:
    """월별 경락가 원본에서 농업관측센터와 같은 기준의 도매가(원/kg)를 고른다."""
    a = raw[raw.gradeNm == "등외제외"]
    if item == "beef":
        a = a[(a.judgeBreedNm == "한우") & (a.judgeSexNm == "거세")]
        price = a.CTotAmt
    else:
        a = a[a.skinNm == "탕박"]
        price = a.c_1101eTotAmt  # 제주를 뺀 전국. 제주는 값이 따로 움직인다
    s = pd.Series(_num(price).to_numpy(), index=pd.PeriodIndex(a.reqStartYmd.str[:6], freq="M"), name="wholesale")
    s = s[s > 0]
    return s[~s.index.duplicated(keep="last")].sort_index()  # 다시 받은 달은 나중 값


def retail_prices(raw: pd.DataFrame, item: str) -> pd.Series:
    cut, grade = RETAIL_CUT[item]
    c = raw[(raw.itemNm == cut) & (raw.grdNm == grade)]
    prices = pd.Series(_num(c.ntslPrc).to_numpy(), index=pd.PeriodIndex(c.standYm, freq="M"), name="retail")
    return prices[prices > 0].sort_index()


def build_panel(data_dir: Path) -> pd.DataFrame:
    frames = []
    for item in ITEMS:
        both = pd.concat([wholesale_prices(load_raw(data_dir, "ekape_auction_month", item), item),
                          retail_prices(load_raw(data_dir, "ekape_consumer", item), item)], axis=1)
        frames.append(both.sort_index().rename_axis("month").reset_index().assign(item=item))
    return pd.concat(frames, ignore_index=True)[["month", "item", *MARKETS]]


def log_prices(panel: pd.DataFrame, item: str, market: str) -> pd.Series:
    """빈 달이 있으면 그 뒤만 쓴다. 끊긴 기간을 이어서 계절을 구하면 틀린다."""
    s = panel[panel["item"] == item].dropna(subset=[market]).set_index("month")[market]
    if s.empty:
        return s
    full = np.log(s).reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))
    gaps = full.index[full.isna()]
    return full[full.index > gaps.max()] if len(gaps) else full


def seasonal(known: pd.Series) -> pd.Series:
    """최근 약 5년 동안 달마다 12개월 평균보다 얼마나 높거나 낮았는지(로그)."""
    level = known.rolling(12).mean().shift(-6)
    d = (known - level).dropna().iloc[-60:]
    s = d.groupby(d.index.month).mean()
    return s - s.mean()


def predict(prices: pd.Series, item: str, cut: pd.Period, last: pd.Period) -> pd.DataFrame:
    """cut 달까지의 로그 가격만 보고 다음 달부터 last까지 예측한다."""
    known = prices[prices.index <= cut]
    if cut not in prices.index or len(known) < MIN_MONTHS:
        raise ValueError(f"{item}: {cut}까지 이어진 가격이 {MIN_MONTHS}개월 이상 필요합니다")
    s = seasonal(known)
    months = pd.period_range(cut + 1, last, freq="M")
    move = np.array([s[m.month] - s[cut.month] for m in months])
    return pd.DataFrame({"month": months, "h": [(m - cut).n for m in months],
                         "log_price": known.iloc[-1] + SEASON_WEIGHT[item] * move,
                         "log_current": known.iloc[-1],
                         "log_last_year": [known.get(m - 12, known.iloc[-1]) for m in months]})


# 과거 가격 여러 묶음과 달 수를 받아 달마다의 예측 가격을 돌려준다.
PriceModel = Callable[[list[np.ndarray], int], np.ndarray]


def load_ai(model: str = AI_MODEL) -> PriceModel:
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained(model, device_map="cpu")

    def run(histories: list[np.ndarray], steps: int) -> np.ndarray:
        out = []
        for i in range(0, len(histories), 100):
            batch = [{"target": h.astype(np.float32)} for h in histories[i:i + 100]]
            # cross_learning을 켜면 한 묶음의 다른 시점(미래 가격)을 서로 본다.
            q, _ = pipe.predict_quantiles(batch, prediction_length=steps, cross_learning=False, quantile_levels=[0.5])
            out += [np.asarray(x)[0, :, 0] for x in q]
        return np.stack(out)

    return run


def blend_ai(df: pd.DataFrame, prices: pd.Series, ai: PriceModel) -> pd.DataFrame:
    """cut마다 그달까지의 가격만 AI 모델에 주고, 받은 예측과 log_price를 반씩 섞는다."""
    cuts = list(df.cut.unique())
    predicted = np.log(ai([np.exp(prices[prices.index <= c]).to_numpy() for c in cuts], int(df.h.max())))
    row = df.cut.map({c: i for i, c in enumerate(cuts)}).to_numpy(int)
    return df.assign(log_price=(df.log_price + predicted[row, df.h.to_numpy() - 1]) / 2)


METHODS = {"model": "log_price", "current_price": "log_current", "same_month_last_year": "log_last_year"}


def replay(prices: pd.Series, item: str, first_year: int, horizon: int = HORIZON) -> pd.DataFrame:
    """과거의 매달에 그달까지의 가격만 보고 예측했다고 친 값. 예측한 달이 first_year부터인 것이 든 시점만 만든다."""
    first = pd.Period(f"{first_year - 1}-12", freq="M")
    mine = []
    for cut in prices.index[MIN_MONTHS - 1:-1]:
        if cut + horizon <= first:
            continue
        df = predict(prices, item, cut, min(cut + horizon, prices.index[-1]))
        mine.append(df.assign(cut=cut, actual=df.month.map(prices)))
    return pd.concat(mine, ignore_index=True) if mine else pd.DataFrame()


def backtest(panel: pd.DataFrame, ai: PriceModel, horizon: int = HORIZON) -> pd.DataFrame:
    """과거의 매달에 예측했다고 치고 실제 가격과 비교한다."""
    frames = []
    for item in ITEMS:
        for market in MARKETS:
            prices = log_prices(panel, item, market)
            df = replay(prices, item, FIRST_YEAR, horizon)
            if len(df):
                df = df.assign(item=item, market=market)
                frames.append(blend_ai(df, prices, ai) if (item, market) in AI_BLEND else df)
    out = pd.concat(frames, ignore_index=True)
    out = out[out.month.dt.year >= FIRST_YEAR].reset_index(drop=True)
    out["lead"] = out.h.map(lead)
    return out


def accuracy(tested: pd.DataFrame) -> pd.DataFrame:
    """예측 거리별 평균 오차율(%)과 시험한 수."""
    errors = pd.DataFrame({name: (np.exp(tested[c] - tested.actual) - 1).abs() * 100
                           for name, c in METHODS.items()})
    keyed = pd.concat([tested[["item", "market", "lead"]], errors], axis=1)
    keyed = pd.concat([keyed.assign(lead="all"), keyed])
    g = keyed.groupby(["item", "market", "lead"])
    return g[list(METHODS)].mean().round(1).assign(n=g.size()).reset_index()


def range_errors(prices: pd.Series, item: str, market: str, tested: pd.DataFrame) -> pd.DataFrame:
    """범위를 정할 때 쓰는 과거 예측. RANGE_FROM에 있으면 tested보다 앞선 해까지 다시 만든다."""
    if (item, market) not in RANGE_FROM:
        return tested[(tested["item"] == item) & (tested.market == market)]
    year = RANGE_FROM[item, market]
    past = replay(prices, item, year)
    return past[past.month.dt.year >= year].assign(lead=lambda d: d.h.map(lead))


def forecast(panel: pd.DataFrame, last: pd.Period, tested: pd.DataFrame, cut: pd.Period,
             ai: PriceModel) -> pd.DataFrame:
    """last까지 달마다의 중간값과 낮은값·높은값. 도매가는 원/kg(10원 단위), 소매가는 원/100g."""
    frames = []
    for item in ITEMS:
        for market in MARKETS:
            prices = log_prices(panel, item, market)
            df = predict(prices, item, cut, last).assign(cut=cut)
            if (item, market) in AI_BLEND:
                df = blend_ai(df, prices, ai)
            past = range_errors(prices, item, market, tested)
            error = (past.actual - past.log_price).abs().groupby(past.lead)
            enough = error.size()[lambda n: n >= MIN_ERRORS].index
            width = df.h.map(lead).map(error.quantile(INTERVAL)[lambda q: q.index.isin(enough)])
            if width.isna().any():
                raise ValueError(f"{item} {market}: 예측 범위를 구할 과거 시험이 {MIN_ERRORS}개가 안 됩니다")
            unit = 10 if market == "wholesale" else 1
            for name, shift in (("mid", 0), ("low", -width), ("high", width)):
                df[name] = (np.exp(df.log_price + shift) / unit).round().astype(int) * unit
            frames.append(df.assign(item=item, market=market))
    return pd.concat(frames, ignore_index=True)[["item", "market", "month", "mid", "low", "high"]]
