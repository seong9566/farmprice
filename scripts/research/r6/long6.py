"""R6-LONG: 12월 초 연간 예측의 구조 비교, 유사 연도, 오차 원인 분해, 품목 공통 원리.

    python scripts/research/r6/long6.py --data-dir data --r4 <4차 결과> --out out/r6   # 약 1분

주 후보는 level_shape 하나이고 식과 사전값은 노트에 점수를 보기 전에 적었다. 나머지는 보조다.
모든 값은 로그이고 Y = 가격 − 5년 평균이다. 해마다 정답이 전년 11월까지 나온 달로만 배운다.
실제 생산량, 실제 수준 같은 뒤늦은 값은 oracle()에서 원인을 나눌 때만 쓴다(ORACLE_DIAGNOSTIC).
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "src"), *(str(HERE.parent / n) for n in ("r5", "r4", "r3", "r2"))]
import judge6 as J  # noqa: E402

from farmprice.model import forecast as fc  # noqa: E402
from farmprice.model import fruit as fr  # noqa: E402
from farmprice.model.forecast import ym  # noqa: E402
from farmprice.model.panel import build_panel, load_raw  # noqa: E402

CROPS, STOCK = ("onion", "bulb", "clove", "apple", "pear"), ("beef", "pork")
OLD_LAST = {"onion": 3, "bulb": 5, "clove": 5, "apple": 7, "pear": 7}
WEIGHT = {"bulb": 0.5, "clove": 0.5}  # 같은 원료라 둘을 합쳐 한 품목으로 센다
PRIOR = {"old": (0.8, 0.2), "new": (0.3, 0.7), "live": (0.5, 0.5)}
SHAPE, K, NEIGHBORS = 0.7, 10, 5
SIMPLE = ("last", "normal", "last_year")
M = np.arange(1, 13)


# 자료 -------------------------------------------------------------------------------------------------------

def load(r4: Path) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    d = pd.read_parquet(r4 / "base_monthly.parquet")
    d = d.assign(cut=pd.PeriodIndex(d.cut, freq="M"), month=pd.PeriodIndex(d.month, freq="M"))
    s = pd.read_parquet(r4 / "monthly_series.parquet")
    return d, {n: pd.Series(g.log_price.to_numpy(), pd.PeriodIndex(g.month, freq="M")).sort_index() for n, g in s.groupby("series")}


def deviations(p: pd.Series) -> pd.Series:
    """달마다 그때 알던 5년 평균과의 차이."""
    return pd.Series({m: p[m] - fc._normal_price(p[p.index < m], m) for m in p.index})


def import_change(data_dir: Path) -> dict[str, pd.Series]:
    """원화 수입 단가의 1년 변화(최근 석 달 평균끼리). 통계가 다음 달 중순에 나와 한 달 민다. 사과·배는 수입이 없어 0."""
    t = pd.read_csv(data_dir / "factors/import.csv")
    get = lambda i, f: (lambda g: pd.Series(g.value.to_numpy(float), pd.PeriodIndex(g.month, freq="M")))(t[(t["item"] == i) & (t.factor == f)])  # noqa: E731
    fx, out = get("all", "원/달러 환율(월평균)"), {}
    for s, i in (("onion", "onion"), ("bulb", "garlic"), ("clove", "garlic"), ("beef", "beef"), ("pork", "pork")):
        c = np.log(get(i, "수입단가(전체)") * fx).rolling(3, min_periods=1).mean()
        out[s] = (c - c.shift(12)).shift(1)
    return out


def rows(d: pd.DataFrame, series: dict, imports: dict) -> list[dict]:
    """(품목, 해)마다 한 줄. path는 11월까지 여섯 달의 편차, s는 12월과 다음 해 열두 달의 공급 계산값 − 평년."""
    out = []
    for item, g in d[d.december].groupby("series", sort=False):
        dev = deviations(series[item])
        for cut, q in g.groupby("cut"):
            q = q.set_index(q.h).reindex(range(1, 14))
            path = dev.reindex(pd.period_range(cut - 5, cut, freq="M")).to_numpy()
            if q.normal[2:].isna().any() or not np.isfinite(path).all():
                continue
            box = {c: q[c].to_numpy(float) for c in ("oper", "last", "normal", "last_year", "supply_only", "actual")}
            sup = np.nan_to_num(box["supply_only"] - box["normal"])
            old = M <= OLD_LAST[item] if item in CROPS else np.ones(12, bool)
            out.append({"item": item, "year": cut.year + 1, "cut": cut, "path": path, "dev": path[-1], "s": sup, "old": old, "sd": dev[dev.index <= cut].std(),
                        "Y": box["actual"] - box["normal"], **{k: v[1:] for k, v in box.items()},
                        "x": np.array([path[-1], path[-1] - path[-4], path[-1] - path[0], sup[1:][old].mean(), sup[1:][~old].mean() if (~old).any() else 0.0,
                                       np.nan_to_num(imports[item].get(cut, np.nan)) if item in imports else 0.0])})
    return out


def known(r: dict, year: int) -> np.ndarray:
    """year 예측 때 이미 정답이 나온 달만 남긴 Y(12월, 1~12월). 전년 12월 값은 아직 모른다."""
    y = r["Y"].copy()
    if r["year"] == year - 1:
        y[12] = np.nan
    return y


# 주 후보 ----------------------------------------------------------------------------------------------------

def pull(x: np.ndarray, y: np.ndarray, prior, w: np.ndarray, k: float = K) -> np.ndarray:
    """사전값 쪽으로 표본 k개 무게만큼 당긴 가중 최소제곱. 배울 것이 없으면 사전값."""
    prior = np.atleast_1d(np.asarray(prior, float))
    if not len(y):
        return prior
    ridge = np.diag(k * np.maximum((x**2).mean(axis=0), 1e-6))
    return np.linalg.solve((x.T * w) @ x + ridge, (x.T * w) @ y + ridge @ prior)


def segments(r: dict) -> list[tuple[str, np.ndarray]]:
    return [("old", r["old"]), ("new", ~r["old"])] if r["item"] in CROPS else [("live", r["old"])]


def level_shape(r: dict, past: list[dict], k: float = K, damp: float | None = None) -> tuple[np.ndarray, dict]:
    out, used = np.empty(12), {}
    for name, on in segments(r):
        x, y, w, sx, sy, sw = [], [], [], [], [], []
        for p in past:
            for n, seg in segments(p):
                target = known(p, r["year"])[1:]
                use = seg & np.isfinite(target)
                if n != name or not use.any():
                    continue
                g = WEIGHT.get(p["item"], 1.0)
                x.append([p["dev"], p["s"][1:][use].mean()])
                y.append(target[use].mean())
                w.append(g)
                normal, actual = p["normal"][use], (target + p["normal"])[use]
                sx += list(normal - normal.mean())
                sy += list(actual - actual.mean())
                sw += [g / use.sum()] * int(use.sum())  # 달들이 함께 움직여 한 구간을 표본 하나로 센다
        a, b = pull(np.array(x), np.array(y), PRIOR[name], np.array(w), k)
        lam = float(pull(np.array(sx)[:, None], np.array(sy), SHAPE, np.array(sw), k)[0]) if damp is None else damp
        normal = r["normal"][on]
        out[on] = normal.mean() + a * r["dev"] + b * r["s"][1:][on].mean() + lam * (normal - normal.mean())
        used |= {f"{name}_a": a, f"{name}_b": b, f"{name}_lambda": lam}
    return out, used


# 구조 비교(보조). 모두 같은 특징 여섯 개를 쓰고 품목마다 편차의 표준편차로 나눠 함께 배운다 -------------------------

def ridge(x, y, k: float = K):
    """y의 열마다 정답이 있는 줄로 배운 계수(절편 없음, 0 쪽으로 당김)."""
    y = y.reshape(len(x), -1)
    return np.column_stack([pull(x[(i := np.isfinite(y[:, j]))], y[i, j], np.zeros(x.shape[1]), np.ones(i.sum()), k) for j in range(y.shape[1])])


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    cost = np.full((len(a) + 1, len(b) + 1), np.inf)
    cost[0, 0] = 0
    for i in range(len(a)):
        for j in range(len(b)):
            cost[i + 1, j + 1] = abs(a[i] - b[j]) + min(cost[i, j], cost[i, j + 1], cost[i + 1, j])
    return cost[-1, -1]


def structures(r: dict, past: list[dict]) -> dict[str, np.ndarray]:
    """past는 같은 묶음(농산물 또는 축산)의 앞선 해. 돌려주는 값은 Y(1~12월)의 예측."""
    sd = {p["item"]: p["sd"] for p in sorted(past, key=lambda p: p["year"])} | {r["item"]: r["sd"]}
    X = np.array([p["x"] / sd[p["item"]] for p in past])
    Y0 = np.array([known(p, r["year"]) / sd[p["item"]] for p in past])
    S = np.array([p["s"] / sd[p["item"]] for p in past])
    Y, x, s = Y0[:, 1:], r["x"] / r["sd"], r["s"] / r["sd"]
    filled = pd.DataFrame(Y).ffill(axis=1).bfill(axis=1).fillna(0).to_numpy()  # 경로 전체가 있어야 하는 방법만 앞 달로 채워 쓴다
    out = {}
    out["direct"] = np.array([(np.r_[x, s[m]] @ ridge(np.c_[X, S[:, m]], Y[:, m - 1]))[0] for m in M])
    # 한 달 앞 식 하나를 되풀이한다. 상태는 편차, 직전 변화, 다음 달의 공급 편차
    now = np.array([p["dev"] / sd[p["item"]] for p in past])
    before = np.array([p["path"][-2] / sd[p["item"]] for p in past])
    seq = np.c_[before, now, Y0]
    pairs = [(np.c_[seq[:, t], seq[:, t] - seq[:, t - 1], S[:, t - 1]], seq[:, t + 1]) for t in range(1, 14)]
    px, py = np.vstack([a for a, _ in pairs]), np.concatenate([b for _, b in pairs])
    ok = np.isfinite(px).all(axis=1) & np.isfinite(py)
    step, state, path = ridge(px[ok], py[ok])[:, 0], [r["path"][-2] / r["sd"], r["dev"] / r["sd"]], []
    for t in range(13):
        state = [state[1], float(np.array([state[1], state[1] - state[0], s[t]]) @ step)]
        path.append(state[1])
    out["recursive"] = np.array(path[1:])
    got: list[float] = []
    for m in M:  # 달마다 식이 있고 앞 달의 예측을 특징으로 준다
        a = np.c_[X, S[:, m]] if m == 1 else np.c_[X, S[:, m], filled[:, m - 2]]
        b = np.r_[x, s[m]] if m == 1 else np.r_[x, s[m], got[-1]]
        got.append(float((b @ ridge(a, Y[:, m - 1]))[0]))
    out["direct_recursive"] = np.array(got)
    coef = ridge(X, filled)
    _, _, vt = np.linalg.svd(X @ coef, full_matrices=False)
    out["multi_output"] = x @ coef @ vt[:2].T @ vt[:2]  # 계수 행렬의 계급을 2로 줄인 다중 출력 회귀
    joint = []
    for q in (M[:3], M[3:6], M[6:9], M[9:]):  # 석 달을 식 하나로 함께 배운다
        b = ridge(np.vstack([np.c_[X, S[:, m]] for m in q]), np.concatenate([Y[:, m - 1] for m in q]))[:, 0]
        joint += [float(np.r_[x, s[m]] @ b) for m in q]
    out["season_joint"] = np.array(joint)
    mean = float((x @ ridge(X, np.nanmean(Y, axis=1)))[0])
    out["annual_ratio"] = np.full(12, mean)
    change = [0.0] + [float((np.array([r["dev"] / r["sd"], s[m] - s[m - 1]]) @ ridge(np.c_[now, S[:, m] - S[:, m - 1]], Y[:, m - 1] - Y[:, m - 2]))[0]) for m in M[1:]]
    walk = np.cumsum(change)
    out["level_change"] = mean + walk - walk.mean()
    parts = np.empty(12)
    for _, on in segments(r):
        name = "old" if on is r["old"] else "new"
        mask = np.array([p["old"] if name == "old" else ~p["old"] for p in past])
        y = np.nanmean(np.where(mask, Y, np.nan), axis=1)
        parts[on] = float((x @ ridge(X, y))[0])
    out["harvest_split"] = parts
    center = filled.mean(axis=0)
    _, _, comp = np.linalg.svd(filled - center, full_matrices=False)
    comp = comp[:3]
    out["fpca"] = center + (x @ ridge(X, (filled - center) @ comp.T)) @ comp
    # 유사 연도. 11월까지 아는 값만 견준다
    paths, mine = np.array([p["path"] / sd[p["item"]] for p in past]), r["path"] / r["sd"]
    far = {"knn": np.sqrt((((X - x) / X.std(axis=0).clip(0.1)) ** 2).sum(axis=1)), "dtw": np.array([dtw(p, mine) for p in paths]),
           "shape_analog": np.array([1 - np.corrcoef(p, mine)[0, 1] for p in paths])}
    for name, gap in far.items():
        out[name] = filled[np.argsort(gap, kind="stable")[:NEIGHBORS]].mean(axis=0)
    w = np.exp(-0.5 * (far["knn"] / np.median(far["knn"])) ** 2 * 4)
    out["scenario"] = w @ filled / w.sum()
    return {k: v * r["sd"] for k, v in out.items()}


def forecast(box: list[dict], years=range(2017, 2027)) -> tuple[pd.DataFrame, pd.DataFrame]:
    out, used = [], []
    for r in box:
        if r["year"] not in years:
            continue
        past = [p for p in box if p["year"] < r["year"] and (p["item"] in CROPS) == (r["item"] in CROPS)]
        main, coef = level_shape(r, past)
        used.append({"item": r["item"], "year": r["year"], "rows": len(past), **coef})
        prior = level_shape(r, past, k=1e9, damp=SHAPE)[0]
        aux = {k: r["normal"] + v for k, v in structures(r, past).items()}
        aux |= {"ls_prior": prior, "ls_fullshape": level_shape(r, past, damp=1.0)[0]}
        out.append(pd.DataFrame({"item": r["item"], "month": str(r["cut"]), "goal": [f"{r['year']}-{m:02d}" for m in M], "known_at": [str((ym(r["year"], m) + 1).start_time.date() + pd.Timedelta(days=2)) for m in M],
                                 "h": M + 1, **{c: r[c] for c in ("actual", "oper", *SIMPLE)}, "level_shape": main, **aux,
                                 **{f"mix_{k}": (v + r["oper"]) / 2 for k, v in {"level_shape": main, **aux}.items()}}))
    return pd.concat(out, ignore_index=True), pd.DataFrame(used)


def summary(d: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """2017~2026 전체, 급등락 달(품목마다 11월 가격에서 가장 멀리 간 20%), 해 단위로 다시 뽑은 90% 구간."""
    out = []
    for item, g in d.dropna(subset=["actual"]).groupby("item", sort=False):
        move, year = (g.actual - g["last"]).abs(), g.goal.str[:4]
        far = move >= move.quantile(0.8)
        b = pd.Series(J.ape(g.oper, g.actual), g.index)
        for m in methods:
            e = pd.Series(J.ape(g[m], g.actual), g.index)
            gain = (e - b).groupby(year).mean().to_numpy()
            draws = gain[np.random.default_rng(0).integers(len(gain), size=(4000, len(gain)))].mean(axis=1)
            out.append({"item": item, "method": m, "months_all": len(g), "years_all": len(gain), "mape_2017_2026": e.mean(), "oper_2017_2026": b.mean(), "better_years_all": int((gain < 0).sum()),
                        "year_ci_low": np.quantile(draws, 0.05), "year_ci_high": np.quantile(draws, 0.95), "surge_mape": e[far].mean(), "surge_oper": b[far].mean()})
    return pd.DataFrame(out)


# 오차 원인 분해 ------------------------------------------------------------------------------------------------

def switch_dates(data_dir: Path) -> dict[str, dict[int, pd.Timestamp]]:
    """햇양파·햇깐마늘 조사가 시작된 날. 마늘은 2020년부터만 있다."""
    out = {}
    for item, words in (("onion", ("햇양파",)), ("garlic", ("햇깐마늘(대서)",))):
        raw = load_raw(data_dir, "region_price", item)
        date = pd.to_datetime(raw.exmn_ymd.astype(str))[(raw.se_nm == "중도매") & raw.vrty_nm.isin(words)]
        out[item] = date.groupby(date.dt.year).min().to_dict()
    return out


class Formula:
    """운영의 12월 초 식을 다시 세운 것. 구성 요소를 하나씩 실제 값으로 바꿀 수 있다."""

    def __init__(self, data_dir: Path, item: str, panel: pd.DataFrame, switch: dict):
        self.item, self.fruit = item, item in fr.ITEMS
        if self.fruit:
            self.model = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
            self.model.settled = True
        else:
            self.model = fc.CropModel(panel, "onion" if item == "onion" else "garlic", {"onion": "wholesale", "bulb": fc.BULB, "clove": "wholesale"}[item])
        self.p, self.rho = self.model.prices, 0.9 if item in ("bulb", "clove") else 0.8
        self.switch = switch.get("onion" if item == "onion" else "garlic", {}) if not self.fruit else {}

    def slope(self, name: str, year: int, cut: pd.Period, true: bool) -> float:
        if self.fruit:
            return self.model.elasticity(self.p.index[-1] if true else cut, name == "old")
        known_ = self.p if true else self.p[self.p.index <= cut]
        return self.model.elasticity(known_, "next" if name == "old" else name, 9999 if true else year)

    def gap(self, year: int, cut: pd.Period, true: bool) -> float:
        if self.fruit:
            if true:
                past = [self.model.supply.production_kt[y] for y in range(year - 5, year)]
                return float(np.log(self.model.supply.production_kt[year]) - np.mean(np.log(past)))
            return self.model.gap(year, cut)
        return self.model.supply.actual_gap(year) if true else self.model.supply.expected_gap(year)

    def normal(self, m: pd.Period, cut: pd.Period, true: bool) -> float:
        if true:  # 구조 변화: 앞뒤 두 해씩의 같은 달 평균(그해는 뺌). 지나간 5년 대신 그 무렵의 수준
            near = [self.p.get(m + 12 * k, np.nan) for k in (-2, -1, 1, 2)]
            return float(np.nanmean(near))
        k = self.p[self.p.index <= cut]
        return fc._normal_price(k[k.index < m], m)

    def predict(self, year: int, on: frozenset = frozenset()) -> np.ndarray:
        cut = ym(year - 1, 11)
        begin = cut + 1 if "start" in on else cut
        last, prod, el, norm = self.p[begin], "production" in on, "elasticity" in on, "structure" in on
        gap = self.gap(year, cut, prod)
        n = {m: self.normal(m, cut, norm) for m in [begin, *(ym(year, k) for k in M)]}
        first = OLD_LAST[self.item] + 1
        slopes = {}

        def supply(m: pd.Period) -> float:
            name = ("new" if self.fruit else fc.season(self.model.item, m.month)) if m.month >= first else "old"
            if name not in slopes:
                slopes[name] = self.slope(name, year, cut, el)
            g = gap if m.year == year else self.gap(year - 1, cut, not self.fruit)  # 전년 11·12월은 전년산이다
            return n[m] + slopes[name] * g

        carry, out = last - supply(begin), []
        for k in M:
            m = ym(year, k)
            stored = last + (n[m] - n[begin] if self.fruit else 0.0)
            share = float(k >= first)  # 햇작물이 차지하는 몫
            if "transition" in on and year in self.switch and k <= 8:
                days = pd.bdate_range(m.start_time, m.end_time.normalize())
                share = float((days >= self.switch[year]).mean())
            fresh = supply(m) + self.rho ** (m - begin).n * carry if share else 0.0
            out.append(share * fresh + (1 - share) * stored)
        return np.array(out)


def proxies(data_dir: Path) -> dict[str, dict[str, pd.Series]]:
    """목표 달의 실제 값(그때는 모름)으로 본 수요·수입·도축의 대체 지표. 전년 같은 달 대비 로그 변화."""
    def get(name: str, item: str, factor: str, log: bool = True) -> pd.Series:
        t = pd.read_csv(data_dir / f"factors/{name}.csv")
        t = t[(t["item"] == item) & (t.factor == factor)]
        s = pd.Series(t.value.to_numpy(float), pd.PeriodIndex(t.month, freq="M")).sort_index()
        s = np.log(s.where(s > 0)) if log else s / 100
        return s - s.shift(12)

    demand = {"수요: 음식료품 소매판매": get("demand", "all", "소매판매액지수 음식료품(불변)"), "수요: 소비자심리지수": get("demand", "all", "소비자심리지수", False),
              "물가: 식료품 소비자물가": get("demand", "all", "소비자물가 식료품")}
    kill = pd.read_csv(data_dir / "raw/kmta/slaughter.csv")
    kill.index = pd.PeriodIndex(kill.month, freq="M")
    yoy = lambda s: np.log(s) - np.log(s.shift(12))  # noqa: E731
    out = {s: dict(demand) for s in (*CROPS, *STOCK)}
    for s, i in (("onion", "onion"), ("bulb", "garlic"), ("clove", "garlic"), *zip(STOCK, STOCK)):
        out[s]["수입량"] = get("import", i, "수입량(전체)")
    out["onion"]["대체 채소: 배추 물가"] = get("substitute", "all", "소비자물가 배추")
    out["beef"]["생산: 도축 마릿수"], out["pork"]["생산: 도축 마릿수"] = yoy(kill.hanwoo.astype(float)), yoy(kill.pork.astype(float))
    stock = pd.read_csv(data_dir / "events/krei_december_2010_2026.csv")
    for s, i in (("onion", "onion"), ("bulb", "garlic"), ("clove", "garlic")):
        v = stock[stock["item"] == i].set_index("target_year").stock_yoy_pct / 100
        out[s]["재고: 12월호 재고(그때도 앎)"] = pd.Series({ym(int(y), m): np.log1p(v[y]) if m <= OLD_LAST[s] else 0.0 for y in v.index for m in M})
    bought = {2021: 10000, 2024: 5000, 2025: 30000, 2026: 20000 + 48000}  # events.csv의 그해 수매·격리 물량(톤)
    out["onion"]["정책: 수매·시장격리 물량"] = pd.Series({ym(y, m): bought.get(y, 0) / 1.2e6 if m >= 5 else 0.0 for y in range(2010, 2027) for m in M})
    return out


def oracle(d: pd.DataFrame, data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel, switch, px, out = build_panel(data_dir, weather=False), switch_dates(data_dir), proxies(data_dir), []
    check = []
    for item, g in d.groupby("item", sort=False):
        g = g.dropna(subset=["actual"]).copy()
        year, month = g.goal.str[:4].astype(int), g.goal.str[5:].astype(int)
        add = lambda name, pred, kind, note="", q=g, year=year: out.append({"item": item, "components": name, "kind": kind, "months": int(pred.notna().sum()), "years": year[pred.notna()].nunique(),  # noqa: E731, B023
                                                                "oper_mape": J.ape(q.oper, q.actual)[pred.notna()].mean(), "mape": J.ape(pred, q.actual)[pred.notna()].mean(), "note": note})
        e = g.actual - g.oper
        add("(운영)", g.oper, "oper")
        add("수준(연평균)", g.oper + e.groupby(year).transform("mean"), "identity", "정답의 연평균을 그대로 넣음. 남는 것은 달 모양 오차")
        add("달 모양", g.oper + e - e.groupby(year).transform("mean"), "identity", "정답의 달 모양을 넣음. 남는 것은 수준 오차")
        if item in CROPS:
            old = month <= OLD_LAST[item]
            seg = e.groupby([year, old]).transform("mean")
            add("저장기 수준", g.oper + seg.where(old, 0), "identity")
            add("수확 뒤 수준", g.oper + seg.where(~old, 0), "identity")
            f, parts = Formula(data_dir, item, panel, switch), ["start", "production", "elasticity", "structure"] + (["transition"] if item not in fr.ITEMS else [])
            name = {"start": "시작 수준(12월 실제)", "production": "생산량", "elasticity": "탄력성(뒤 해까지 배움)", "structure": "구조 변화(앞뒤 해 수준)", "transition": "수확기 전환 시점"}
            avail = [y for y in sorted(year.unique()) if (y in f.model.supply.production_kt.dropna().index if f.fruit else y in f.model.supply.production.index)]
            if len(avail) < year.nunique():  # 사과·배 2026년산 통계가 아직 없다. 상호작용을 같은 표본에서 재려고 그해를 모두 뺀다
                keep = year.isin(avail)
                whole, g, year, month = (g, e, year, month), g[keep], year[keep], month[keep]
            else:
                whole = (g, e, year, month)
            for size in range(len(parts) + 1):
                for c in combinations(parts, size):
                    paths = {y: f.predict(y, frozenset(c)) for y in sorted(year.unique())}
                    pred = pd.Series([paths[y][m - 1] for y, m in zip(year, month)], g.index)
                    if not c:
                        check.append({"item": item, "max_abs_log_diff": float((pred - g.oper).abs().max())})
                        continue
                    add(" + ".join(name[k] for k in c), pred, "single" if size == 1 else "joint", f"{len(avail)}개 해(생산 통계가 있는 해)", g, year)
            g, e, year, month = whole
        for name_, s in px[item].items():  # 운영 오차 = b·지표. 그해를 빼고 배운 b를 써서 끼워 맞춘 몫을 뺀다
            x = pd.Series([s.get(pd.Period(k, freq="M"), np.nan) for k in g.goal], g.index)
            fix = pd.Series(np.nan, g.index)
            for y in year.unique():
                k = (year != y) & x.notna()
                if k.sum() > 24 and (x[k] ** 2).sum() > 0:
                    fix[year == y] = x[year == y] * float((x[k] * e[k]).sum() / (x[k] ** 2).sum())
            add(name_, g.oper + fix, "proxy", "실제 지표 값과 그해를 뺀 나머지 해로 배운 기울기")
    t = pd.DataFrame(out)
    t["change_pp"] = t.mape - t.oper_mape
    one = t[t.kind == "single"]
    single = dict(zip(zip(one["item"], one.components), one.change_pp))
    t["sum_of_singles_pp"] = [sum(single[i, c] for c in n.split(" + ")) if k == "joint" else np.nan for i, n, k in zip(t["item"], t.components, t.kind)]
    t["interaction_pp"] = t.change_pp - t.sum_of_singles_pp
    return t.assign(tag="ORACLE_DIAGNOSTIC"), pd.DataFrame(check)


# 공통 원리와 누수 검사 -----------------------------------------------------------------------------------------

def principles(series: dict[str, pd.Series], first: str = "2013-01") -> pd.DataFrame:
    """평년 편차의 지속성과 계절 모양의 안정성. 설명용이라 전 기간을 쓴다."""
    out = []
    for item, p in series.items():
        dev = deviations(p)
        dev = dev[dev.index >= first].dropna()
        p = p[p.index >= first]
        corr = {f"dev_corr_{k}m": dev.corr(pd.Series(dev.to_numpy(), dev.index + k)) for k in (1, 3, 6, 12)}
        wide = pd.DataFrame({y: g.set_axis(g.index.month) - g.mean() for y, g in p.groupby(p.index.year) if len(g) >= 11})
        pairs = [wide[a].corr(wide[b]) for a, b in combinations(wide, 2)]
        year = p.groupby(p.index.year).mean()
        within = (p - p.groupby(p.index.year).transform("mean")).var()
        last = p[p.index.month == 11]
        half = next((k for k in range(1, 25) if dev.corr(pd.Series(dev.to_numpy(), dev.index + k)) < 0.5), 25)
        out.append({"item": item, "years": wide.shape[1], **corr, "months_until_corr_below_half": half, "shape_corr_between_years": np.nanmean(pairs),
                    "seasonal_share_of_within_year": wide.mean(axis=1).var(ddof=0) / within, "year_mean_change_sd": year.diff().std(),
                    "within_year_sd": np.sqrt(within), "nov_vs_next_year_mean_corr": np.corrcoef([last[i] - year.mean() for i in last.index if i.year + 1 in year], [year[i.year + 1] - year.mean() for i in last.index if i.year + 1 in year])[0, 1]})
    return pd.DataFrame(out)


def leak_check(d: pd.DataFrame, series: dict, imports: dict, data_dir: Path) -> list[str]:
    """기준 달 뒤의 가격, 정답, 생산량을 아무 값으로 바꿔도 예측이 같은지 본다."""
    rng, said = np.random.default_rng(6), []
    for year in (2018, 2022, 2026):
        cut = ym(year - 1, 11)
        bad = {k: v.where(v.index <= cut, v + rng.normal(0, 1, len(v))) for k, v in series.items()}
        e = d.copy()
        late = e.month > cut
        e.loc[late, "actual"] = e.actual[late] + rng.normal(0, 1, late.sum())
        for c in ("oper", "last", "normal", "supply_only", "last_year", "normal_now"):  # 뒤에 한 예측도 바꾼다
            e.loc[e.cut > cut, c] = e[c][e.cut > cut] + 1
        imp = {k: v.where(v.index <= cut, 9.0) for k, v in imports.items()}
        a, b = (forecast(rows(*t), range(year, year + 1))[0].drop(columns="actual") for t in ((d, series, imports), (e, bad, imp)))
        num = a.select_dtypes("number").columns
        said.append(f"{year}: LONG 후보 {len(num) - 1}열, 최대 차이 {np.abs(a[num].to_numpy() - b[num].to_numpy()).max():.1e}")
        panel, diff = build_panel(data_dir, weather=False), 0.0
        for item in ("onion", "bulb", "clove"):  # 공급 계산값 자체도 원자료에서 다시 계산한다
            m = Formula(data_dir, item, panel, {}).model
            one = m.predict(year, cut).supply_only
            m.prices = m.prices.where(m.prices.index <= cut, 1.0)
            object.__setattr__(m.supply, "production", m.supply.production.where(m.supply.production.index < year, 1e3))
            object.__setattr__(m.supply, "crop_yield", m.supply.crop_yield.where(m.supply.crop_yield.index < year, 1.0))
            diff = max(diff, float((one - m.predict(year, cut).supply_only).abs().max()))
        for item in fr.ITEMS:
            f = Formula(data_dir, item, panel, {}).model
            one = f.predict(year, cut, ("supply_calc",)).supply_calc
            f.prices = f.prices.where(f.prices.index <= cut, 1.0)
            f.supply = f.supply.copy()
            f.supply.loc[f.supply.index >= year, "production_kt"] = 1.0
            f.supply.loc[f.supply.index >= year - 1, "production_kt"] = 1.0  # 전년산 통계도 12월 하순에 나와 아직 모른다
            diff = max(diff, float((one - f.predict(year, cut, ("supply_calc",)).supply_calc).abs().max()))
        said.append(f"{year}: 공급 계산값(농산물 다섯), 최대 차이 {diff:.1e}")
    return said


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data-dir", "r4", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    d, series = load(args.r4)
    imports = import_change(args.data_dir)
    p, used = forecast(rows(d, series, imports))
    p.to_csv(args.out / "long_predictions.csv", index=False)
    used.round(3).to_csv(args.out / "long_coefficients.csv", index=False)
    methods = [c for c in p.columns[p.columns.get_loc("level_shape"):]]
    j = pd.concat([J.judge(g, methods, "oper", SIMPLE, ("level_shape",), J.CROPS, lag=11, bundle="LONG", item=i, target="12월 초 연간") for i, g in p.groupby("item", sort=False)])
    j = j.merge(summary(p, methods), on=["item", "method"])
    j.to_csv(args.out / "judge_long.csv", index=False)
    t, check = oracle(p, args.data_dir)
    t.round(3).to_csv(args.out / "oracle_decomposition.csv", index=False)
    principles(series).round(3).to_csv(args.out / "principles.csv", index=False)
    print("운영 식 재현 차이:\n", check.to_string())
    print("\n".join(leak_check(d, series, imports, args.data_dir)))


if __name__ == "__main__":
    main()
