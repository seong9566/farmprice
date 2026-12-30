"""돼지 가상 시장(월 단위). 농가(여러 집), 수입업체, 육가공·유통업체, 소비자가 달마다 행동하고 경락가가 수급에서 정해진다.

    python scripts/research/r11/pork11.py --first 2012-08 --last 2021-11 --out pork_sim.parquet

달마다 하는 일
  1 농가      새끼돼지 수(가축동향)에서 이번 달 출하할 수 있는 마릿수가 나온다. 오를 것 같으면 조금 미루고, 내릴 것 같으면(군집 포함) 앞당긴다. 미룬 돼지는 다음 달에 반드시 남고, 가진 물량의 25%를 넘게 미루지 못한다.
  2 수입업체  국내 경락가 ÷ 원화 수입 단가가 평소보다 높으면 더 주문한다. 석 달 뒤 도착한다.
  3 유통업체  값이 평소보다 쌀 때 재고를 쌓고 비쌀 때 푼다. 재고는 0 이상, 창고 한도 안.
  4 소비자    역수요: 로그 가격 = 계절 평년 + 수급으로 설명 안 되는 몫(u) - f × 로그(소비 물량 ÷ 평년).
소비 = 국내 생산 + 수입 도착 + 재고에서 나온 양. 장부가 맞는지 매달 확인한다.
관측: 도축, 수입, 재고, 가격, 가축동향. 추정: 가격 신축성 f와 지속성 rho(그날까지의 자료로 회귀). 가정: 농가가 미룰 수 있는 한도, 집마다 다른 정도, 마리당 정육 56.5kg.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import behav11 as H
import data11 as D

KG = 0.0565  # 마리당 정육(톤). 가정
FX_FADE = 6  # 환율이 오르면 달러 단가가 내려 여섯 달쯤 뒤에는 원화 수입 단가 상승이 사라진다(fx11.csv의 회귀)
LAG = 3      # 수입 주문에서 도착까지(달)


@dataclass
class Params:
    flex: float = 0.9        # 소비 물량 1% 늘면 값이 몇 % 내리나
    rho: float = 0.85        # 값의 평년 차이가 한 달 뒤 남는 정도
    g_exp: float = 0.10      # 예상 가격 변화 10%에 출하를 몇 % 옮기나
    g_herd: float = 0.3      # 이웃이 앞당기면 따라 하는 정도
    g_mem: float = 0.05      # 최근 손실이 있으면 앞당김
    imp_e: float = 0.35      # 수입 주문의 상대가격 반응
    stk_e: float = 0.25      # 재고의 가격 반응
    sig: float = 0.055
    sig_kill: float = 0.03


@dataclass
class State:
    month: pd.Period
    price: float
    normal: np.ndarray       # 앞으로 달마다의 평년 로그 가격(계절 포함)
    kill: np.ndarray         # 앞으로 달마다의 평년 도축(마리, 영업일 반영)
    coh: np.ndarray          # 새끼돼지 수로 본 앞으로의 출하 여력(로그, 평년 대비)
    imports: np.ndarray      # 평년 수입(톤)
    pipe: np.ndarray         # 이미 주문돼 오는 중인 수입의 평년 대비 로그(석 달)
    stock: float
    norm_stock: float
    rel: float               # 국내 가격 ÷ 수입 단가의 평소 대비(로그)
    margin: float            # 최근 여섯 달 농가 이익의 평소 대비(로그)
    exp: float = 0.0


def simulate(s: State, p: Params, horizon: int, paths=300, farms=30, seed=11, shock=None, noise=True) -> dict:
    k = shock or {}
    r = np.random.default_rng(seed)
    z = (lambda *n: r.standard_normal(n)) if noise else (lambda *n: np.zeros(n))
    trait = 1 + 0.5 * r.standard_normal((paths, farms))                 # 가격 기대에 민감한 정도(집마다 다름, 가정)
    late = np.zeros((paths, farms))                                     # 미룬 돼지(평년 한 달 치 대비)
    lp = np.full(paths, s.price)
    # 지금 가격 가운데 이번 달 수급(출하 여력·수입·재고 방출)이 설명하는 몫을 뺀 나머지만 '설명 안 되는 몫'으로 둔다(두 번 세지 않게)
    plan0, norm0 = np.exp(s.coh[0]) * s.kill[0] * KG + np.exp(s.pipe[0]) * s.imports[0], s.kill[0] * KG + s.imports[0]
    move0 = np.clip(0.25 * (s.stock - s.norm_stock * np.exp(np.clip(-p.stk_e * (s.price - s.normal[0]) * 4, -1, 1))), -0.3 * plan0, s.stock)
    u = np.full(paths, s.price - s.normal[0] + p.flex * np.log((plan0 + move0) / norm0))
    stock = np.full(paths, s.stock * np.exp(k.get("stock", 0.0)))
    order = [np.full(paths, v) for v in s.pipe]
    rel, prev = np.full(paths, s.rel), np.full(paths, s.price)
    out = {n: np.zeros((paths, horizon)) for n in ("price", "kill", "imports", "stock", "use")}
    book, fix, pressure = 0.0, 0.0, np.zeros(paths)
    for t in range(1, horizon + 1):
        ready = np.exp(s.coh[t] + k.get("herd", 0.0) + (k.get("herd_path", 0.0) if t >= 10 else 0.0) + p.sig_kill * z(paths))[:, None] * np.ones((1, farms)) + late
        look = 0.6 * (s.normal[min(t + 1, horizon)] - s.normal[t]) - (1 - p.rho) * (lp - s.normal[t - 1])          # 다음 달 예상 변화(적응 + 계절)
        want = -p.g_exp * trait * look[:, None] - p.g_mem * min(s.margin, 0) + k.get("ship", 0.0) + p.g_herd * pressure[:, None]
        sell = ready * np.exp(np.clip(want, -0.29, 0.0))
        if (want > 0).any():                                             # 앞당김: 다음 달 몫을 끌어 쓴다(음수 이월)
            sell = np.where(want > 0, ready * np.exp(np.clip(want, 0, 0.2)), sell)
        cut = k.get("standstill", {}).get(t, 0.0) + (k.get("standstill_m", {}).get((s.month + t).month, 0.0) if t <= 12 else 0.0)
        sell = sell * (1 - cut)
        late = ready - sell                                              # 못 낸 돼지는 모두 다음 달로 넘어간다
        kill = sell.mean(axis=1) * s.kill[t]
        pressure = 0.5 * pressure + (sell.mean(axis=1) - ready.mean(axis=1))
        arr = np.exp(np.clip(order.pop(0) + (k.get("imports", 0.0) if t >= k.get("imports_from", 1) else 0), -3, 2)) * s.imports[t]
        dom = kill * KG
        plan = (dom + arr)
        base = s.normal[t] + k.get("demand", 0.0) + (k.get("demand_m", {}).get((s.month + t).month, 0.0) if t <= 12 else 0.0)
        normal_use = s.kill[t] * KG + s.imports[t]
        u = p.rho * u + p.sig * z(paths)
        guess = base + u
        for _ in range(20):
            goal = s.norm_stock * np.exp(np.clip(-p.stk_e * (guess - s.normal[t]) * 4, -1, 1))
            move = np.clip(0.25 * (stock - goal), -0.3 * plan, stock)     # 양수면 재고를 푼다
            use = plan + move
            new = base + u - p.flex * np.log(use / normal_use)
            fix = float(np.abs(new - guess).max())
            guess = 0.5 * guess + 0.5 * new
        before = stock
        stock = stock - move
        book = max(book, float(np.abs(dom + arr + before - stock - use).max()))
        prev, lp = lp, guess
        rel = 0.7 * rel + (lp - prev) - k.get("cost_fx", 0.0) * (t == 1)
        order.append(p.imp_e * rel - 0.6 * k.get("cost_fx", 0.0) * max(0.0, 1 - (t - 1) / FX_FADE))
        for n, v in (("price", lp), ("kill", kill), ("imports", arr), ("stock", stock), ("use", use)):
            out[n][:, t - 1] = v
    return out | {"ledger_gap": book, "last_fix": fix}


@lru_cache
def flex_rho(year: int) -> tuple[float, float, float]:
    """그해 1월 1일까지: 로그 가격의 전년 대비 변화를 도축·수입의 전년 대비 변화로 설명한 계수와, 평년 차이의 지속성, 한 달 충격의 크기."""
    d = H.pork_base()
    d = d[(d.index >= "2010-10") & (d.index < pd.Period(f"{year}-01", "M") - 1)]
    x = np.column_stack([np.log(d.kill / d.wd).diff(12), np.log(d.imports).diff(12), np.ones(len(d))])
    y = d.price.diff(12).to_numpy()
    ok = np.isfinite(x).all(1) & np.isfinite(y)
    f = 0.9
    if ok.sum() > 24:
        w = np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
        n = ok.sum()
        f = (n * np.clip(-w[0], 0.2, 2.5) * 0.75 + 36 * 0.9) / (n + 36)
    dev = pd.Series([d.price.get(m) - H.norm(d.price, m, m - 1) for m in d.index], d.index).dropna()
    r, sig = 0.85, 0.075
    if len(dev) > 24:
        c = np.polyfit(dev.iloc[:-1], dev.iloc[1:], 1)
        r, sig = c[0], float(np.std(dev.iloc[1:].to_numpy() - np.polyval(c, dev.iloc[:-1])))
    return float(f), float(np.clip(r, 0.6, 0.97)), float(np.clip(sig, 0.04, 0.12))


def state_at(o: pd.Timestamp, horizon=13) -> State:
    d, m = H.pork_base(), o.to_period("M")
    s = _daily()
    x = s[:o]
    now = float(np.log(np.exp(x[x.index > x.index[-1] - pd.Timedelta(days=7)]).mean()))
    L = m - 1 if o.day >= 21 else m - 2              # 도축·수입·사료값은 다음 달 15~20일에야 나온다
    fut = [m + t for t in range(horizon + 1)]
    trend = np.nanmean([d.price.get(L - j, np.nan) - H.norm(d.price, L - j, L - j - 1) for j in range(24)])
    normal = np.array([H.norm(d.price, g, L) for g in fut]) + 0.5 * trend
    pd_kill = np.log(d.kill / d.wd)
    kill = np.array([np.exp(H.norm(pd_kill, g, L)) * d.wd.get(g, 21) for g in fut])
    qs = [q for q in d.pig0.dropna().index if q.to_timestamp() + pd.Timedelta(days=55) <= o]
    q = qs[-1]
    rec = np.nanmean([pd_kill.get(L - j, np.nan) - H.norm(pd_kill, L - j, L - j - 1) for j in range(3)])
    coh = []
    for g in fut:  # 태어나 5~7달 뒤 출하: 조사 때 2개월 미만은 4~6달 뒤, 2~4개월은 2~4달 뒤
        a = (g - q).n
        c = "pig2" if a <= 4 else "pig0" if a <= 6 else "sow"
        h = np.log(d[c][q] / np.nanmean([d[c].get(q - 12 * y, np.nan) for y in range(1, 6)]))
        coh.append(0.5 * rec + 0.5 * h)
    li = np.log(d.imports)
    imp = np.array([np.exp(H.norm(li, g, L)) for g in fut])
    ir = np.nanmean([li.get(L - j, np.nan) - H.norm(li, L - j, L - j - 1) for j in range(3)])
    L2, dom = L - 1, d.stock_dom.ffill(limit=1)        # 수입산 재고 조사는 2016년부터. 그 전에는 국내산만으로 평년과 견준다
    both = dom + d.stock_imp
    st = both if both.loc[L2 - 59:L2].notna().sum() >= 24 and np.isfinite(both.get(L2, np.nan)) else dom
    if not np.isfinite(st.get(L2, np.nan)) or st.loc[L2 - 59:L2].notna().sum() < 12:  # 재고 조사가 아직 없던 때는 평년과 같다고 둔다
        st = pd.Series(25e4, d.index)
    rel = (d.price - d.imp_price).loc[:L]
    mg = (d.price - d.feed).loc[:L].dropna()
    return State(m, now, normal, kill, np.array(coh), imp, np.array([ir, 0.9 * ir, 0.8 * ir]), float(st[L2]), float(st.loc[L2 - 59:L2].mean()), float(rel.iloc[-3:].mean() - rel.iloc[-36:].mean()), float(mg.iloc[-6:].mean() - mg.iloc[-36:].mean()))


@lru_cache
def _daily() -> pd.Series:
    s = pd.read_parquet(D.W / "r10start/baseline/series8.parquet")
    s = s[s.key == "pork"]
    return pd.Series(s.x.to_numpy(), pd.DatetimeIndex(s.date)).sort_index()


def params_at(o) -> Params:
    f, r, sig = flex_rho(o.year)
    return Params(flex=f, rho=r, sig=sig)


def features(o) -> dict:
    s, p = state_at(o), params_at(o)
    return {"kill_rec": s.coh[1], "coh3": s.coh[3], "coh6": s.coh[6], "imp_rec": s.pipe[0], "stock_dev": np.log(s.stock / s.norm_stock), "dev": s.price - s.normal[0], "b_ship": -p.g_exp * (s.normal[1] - s.normal[0] - (1 - p.rho) * (s.price - s.normal[0])), "b_mem": min(s.margin, 0), "b_import": p.imp_e * s.rel, "margin": s.margin}


def _run(a) -> pd.DataFrame:
    rows = []
    for o in a[0]:
        s, p = state_at(o), params_at(o)
        r = simulate(s, p, a[1], paths=a[2])
        q = np.quantile(r["price"], [0.1, 0.5, 0.9], axis=0)
        f = features(o)
        rows += [{"origin": o, "k": h + 1, "now": s.price, "sim": q[1, h], "lo": q[0, h], "hi": q[2, h], "kill": r["kill"][:, h].mean(), "imports": r["imports"][:, h].mean(), "stock": r["stock"][:, h].mean(), "use": r["use"][:, h].mean(), "gap": r["ledger_gap"], "fix": r["last_fix"], "flex": p.flex, "rho": p.rho, **f} for h in range(a[1])]
    return pd.DataFrame(rows)


def run(origins, horizon=13, paths=200) -> pd.DataFrame:
    with ProcessPoolExecutor(4) as ex:
        return pd.concat(ex.map(_run, [(origins[i::4], horizon, paths) for i in range(4)]), ignore_index=True)


if __name__ == "__main__":
    import onionfc11 as F

    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="2012-08")
    ap.add_argument("--last", default="2021-11")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = run(F.origins(a.first, a.last))
    d.to_parquet(D.W / f"r11/{a.out}")
    print(d.groupby("k")[["gap", "fix", "flex", "rho"]].max().tail(2))
