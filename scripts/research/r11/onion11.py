"""양파 가상 시장(월 단위). 농민·저장업체·수입업체·소비자·정부가 월마다 행동하고 가격이 수급에서 정해진다.

상태(기준일에 알던 값)
  관측: 저장업체 입고량·출고량·재고(월보), 가격, 수입량(관세청), 재배면적·생산량(통계청), 재배의향(월보)
  추정: 농가 직접 출하의 달별 몫, 저장업체 사이의 원가·민감도 차이, 수요 충격(u). 추정이라고 따로 표시한다.
달마다 하는 일
  1 농민      새 양파를 밭에서 바로 파는 몫과 저장업체에 넘기는 몫(입고)을 정한다. 다음 작기 면적은 올해 값과 손익을 보고 정한다.
  2 저장업체  남은 재고에서 이번 달 낼 몫을 정한다. 평년 출고 달력 × 행동 항(가을 이익, 지난 연산 손익, 재고 압박, 가격 기대).
  3 수입업체  지난달 국내 가격과 들여오는 값의 비를 보고 다음 달 들여올 양을 정한다(한 달 늦게 도착).
  4 소비자    역수요: 로그 가격 = 평년 + 탄력성 × 로그(그달 공급 ÷ 평년 공급) + 수요 충격. 출고와 가격은 한 달 안에서 서로를 바꾸므로 여러 번 되풀이해 맞춘다.
  5 정부      기본은 개입 없음. 시나리오에서만 방출·수매를 넣는다.
제약: 재고 0 이상, 보유량보다 많이 못 냄, 창고 한도(지난 최대 입고 × 1.15), 감모, 저장업체 출고 = 구매 물량(장부가 맞는지 매달 확인).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

# 새 양파의 농가 직접 출하가 달에 나뉘는 몫(4~8월). 추정값: 조생종은 4~5월, 중만생종은 6~8월에 나온다
FRESH = {4: 0.12, 5: 0.18, 6: 0.28, 7: 0.24, 8: 0.18}
CARRY_FRESH = 0.35  # 새 연산이 4월부터 가격을 이끄는 정도(4월 0.35, 5월 0.7, 6월부터 1). 추정값
LEAD = {4: 0.35, 5: 0.7}
MONTH_END = {8: 62, 9: 92, 10: 123, 11: 153, 12: 184, 1: 215, 2: 243, 3: 274}


@dataclass
class Params:
    beta: float = -1.9          # 공급 1% 변화에 가격이 몇 % 움직이나(연산 단위). 1980년부터의 생산량과 생산자물가로 해마다 다시 구함
    beta_m: float = -0.35       # 달 안의 출고·수입 변화가 가격에 주는 크기(훨씬 작음)
    rho: float = 0.85           # 수요 충격(현재 가격이 수급으로 설명 안 되는 몫)이 한 달 뒤 남는 정도
    kappa: float = 0.5          # 새 연산으로 넘어갈 때 충격이 남는 정도
    g_margin: float = 0.0       # 가을 이익(가격 ÷ 손익분기)이 클수록 빨리 냄
    g_loss: float = 0.0         # 지난 연산에 손해를 봤으면 빨리 냄(기억)
    g_stock: float = 0.0        # 입고가 적으면 빨리 비움
    g_exp: float = 0.0          # 오를 것으로 기대하면 늦춤
    g_herd: float = 0.0         # 다른 업체의 지난달 출고를 따라 함
    imp_e: float = 0.6          # 수입의 국내 가격 반응
    area_e: float = 0.15        # 면적의 지난 가격 반응
    sig_u: float = 0.12         # 한 달 수요 충격의 표준편차
    sig_yield: float = 0.07     # 단수의 표준편차
    spread: float = 0.12        # 저장업체 사이의 매입 원가 차이(추정)


@dataclass
class State:
    month: int                  # 기준일의 달(1~12). 다음 달부터 계산한다
    price: float                # 현재 로그 가격(이번 달 예상 평균)
    normal: np.ndarray          # 달별 평년 로그 가격(길이 12, 1월부터)
    q_old: float                # 지금 팔리는 연산의 생산량 ÷ 평년의 로그
    q_new: float                # 다음 연산의 생산량 전망 ÷ 평년의 로그
    stock: float                # 저장업체 재고(천 톤, 감모 뺀 값)
    intake: float               # 입고량(천 톤)
    norm_intake: float          # 평년 입고량
    cal: dict                   # 평년 누적 출고율 {달: 몫}
    fresh: float                # 평년 농가 직접 출하량(한 해, 천 톤)
    imports: np.ndarray         # 평년 달별 수입량(천 톤, 길이 12)
    imp_dev: float = 0.0        # 최근 수입량의 평년 대비 로그
    cost: float = 0.0           # 저장업체 평균 손익분기(로그). 입고가 + 저장비
    last_margin: float = 0.0    # 지난 연산의 로그 이익(평년 대비)
    capacity: float = 0.0
    released: float = 0.0       # 지금까지 낸 몫
    q_unc: float = 0.08         # 다음 연산 생산량 전망의 불확실성(표준편차)
    seen: dict = field(default_factory=dict)


def lead(m: int) -> float:
    """그 달 가격을 새 연산이 이끄는 정도."""
    return LEAD.get(m, 1.0 if m >= 6 else 0.0)


def simulate(s: State, p: Params, horizon: int, paths: int = 300, firms: int = 40, seed: int = 11, shock: dict | None = None, noise: bool = True) -> dict:
    """반환: price(경로 × 달, 로그)와 달별 출고·수입·재고·직접 출하·소비(천 톤). shock: 시나리오(아래 이름만).

    shock 예: {"q_new": -0.1, "stock": -0.3, "imports": 0.5, "demand": -0.05, "release": 1.0(출고 앞당김 로짓), "gov": {달: 천 톤}(달마다 첫 열두 달 안에서 한 번), "cost_fx": 0.1}
    """
    k = shock or {}
    r = np.random.default_rng(seed)
    z = (lambda *n: r.standard_normal(n)) if noise else (lambda *n: np.zeros(n))
    stock0 = max(0.0, s.stock * np.exp(k.get("stock", 0.0)))
    w = np.ones((paths, firms)) / firms
    hold = stock0 * w                                  # 업체별 재고
    cost = s.cost + p.spread * r.standard_normal((paths, firms))
    margin_mem = s.last_margin + 0.5 * p.spread * r.standard_normal((paths, firms))
    q_new = s.q_new + k.get("q_new", 0.0) + s.q_unc * z(paths)
    u0 = s.price - fair(s, p, s.month, s.q_old, q_new=0.0 * q_new)[0]
    if s.month in (4, 5, 6):  # 새 연산이 가격에 들어가는 달은 새 연산 몫까지 뺀 것이 충격
        u0 = s.price - fair(s, p, s.month, s.q_old, q_new=np.full(paths, s.q_new))[0]
    u = np.full(paths, u0)
    u_new = np.zeros(paths)
    lp, last = np.full(paths, s.price), np.full(paths, s.price)
    out = {n: np.zeros((paths, horizon)) for n in ("price", "release", "imports", "stock", "fresh", "gov", "loss")}
    share, m, q_old = np.full((paths, firms), s.released), s.month, np.full(paths, s.q_old)
    intake_now, imp_arr = np.full(paths, s.intake), np.full(paths, s.imp_dev)
    book = 0.0
    for t in range(horizon):
        m = m % 12 + 1
        push = k.get("release", 0.0) if t < ((6 - s.month) % 12 + (12 if s.month in (3, 4, 5, 6) else 0)) else 0.0  # 출고 충격은 처음 만나는 저장 철에만
        if m == 7:  # 새 연산이 주인이 된다. 저장업체 지난 손익은 기억으로 넘어간다
            margin_mem = 0.5 * margin_mem + 0.5 * (last[:, None] - cost)
            q_old = q_new.copy()
            left = hold.sum(axis=1)
            out["loss"][:, t] += left
            intake_now = np.minimum(s.norm_intake * np.exp(1.0 * q_old), s.capacity or np.inf)
            hold = intake_now[:, None] * w
            cost = last[:, None] - 0.45 + p.spread * r.standard_normal((paths, firms))  # 입고가는 수확기 도매가보다 0.6배쯤(월보 평균) + 저장비
            share = np.zeros((paths, firms))
            q_new = p.area_e * (last - s.normal[5]) + p.sig_yield * np.sqrt(2) * z(paths)
        u = (p.rho if m != 6 else p.rho * p.kappa) * u + p.sig_u * z(paths)
        base = s.normal[m - 1] + k.get("demand", 0.0) + (k.get("demand_m", {}).get(m, 0.0) if t < 12 else 0.0)
        ld = lead(m)
        struct = p.beta * ((1 - ld) * q_old + ld * (q_new if m <= 6 else q_old))
        fresh = s.fresh * FRESH.get(m, 0.0) * np.exp(q_new if m <= 6 else q_old)
        n_imp = s.imports[m - 1]
        imp = n_imp * np.exp(np.clip(0.6 * imp_arr + k.get("imports", 0.0) - 1.0 * k.get("cost_fx", 0.0), -3, 2)) if n_imp > 0 else np.zeros(paths)
        gov = float(k.get("gov", {}).get(m, 0.0) if t < 12 else 0.0)
        n_rel = planned(s.cal, m)[1] * s.norm_intake
        norm_c = n_rel + s.fresh * FRESH.get(m, 0.0) + n_imp
        guess, eased = lp.copy(), 0.0
        for _ in range(6):  # 가격 ↔ 출고의 되먹임
            f0, _ = planned(s.cal, m)
            if f0 > 0:
                x = p.g_margin * np.clip(guess[:, None] - cost, -1, 1) - p.g_loss * np.clip(margin_mem, -1, 1) - p.g_stock * np.log(np.maximum(intake_now, 1) / s.norm_intake)[:, None] \
                    - p.g_exp * np.clip(base - guess, -0.5, 0.5)[:, None] + p.g_herd * (share.mean(axis=1, keepdims=True) - share) + push
                want = sigm(logit(f0) + x)
                sell = np.clip((want - share) / np.maximum(1 - share, 1e-6), 0, 1) * hold
            else:
                sell = hold * 1.0 if m in (4, 5) else np.zeros_like(hold)
            rel = sell.sum(axis=1)
            c = rel * 0.93 + fresh + imp + gov
            tight = np.log(np.maximum(c, 0.25 * norm_c) / norm_c) - structure_share(m, ld, q_old, q_new)
            new = base + struct + p.beta_m * np.clip(tight, -1.2, 1.2) + u
            eased = np.abs(new - guess).max()
            guess = 0.5 * guess + 0.5 * new
        before = hold.sum(axis=1)
        share = np.where(hold > 0, share + (1 - share) * sell / np.maximum(hold, 1e-9), share)
        hold = hold - sell
        rot = hold * LOSS.get(m, 0.0)
        hold = hold - rot
        book = max(book, float(np.abs(before - hold.sum(axis=1) - rel - rot.sum(axis=1)).max()))
        last, lp = lp, guess
        imp_arr = 0.5 * imp_arr + p.imp_e * (lp - s.normal[m - 1])
        for n, v in (("price", lp), ("release", rel), ("imports", imp), ("stock", hold.sum(axis=1)), ("fresh", fresh), ("gov", gov), ("loss", rot.sum(axis=1))):
            out[n][:, t] = v if n != "loss" else out[n][:, t] + v + 0.07 * rel  # 고르고 포장할 때 버리는 7%도 손실로 적는다
    out["ledger_gap"], out["last_fix"] = book, float(np.max(eased))
    return out


LOSS = {9: 0.02, 10: 0.02, 11: 0.025, 12: 0.03, 1: 0.03, 2: 0.04, 3: 0.05, 4: 0.06, 5: 0.06}  # 남은 재고의 한 달 감모(월보의 감모율에서 어림)


def structure_share(m, ld, q_old, q_new):
    """그달 공급 가운데 연산 크기로 이미 설명된 몫(두 번 세지 않게 뺀다)."""
    return (1 - ld) * q_old + ld * (q_new if m <= 6 else q_old)


def planned(cal: dict, m: int) -> tuple[float, float]:
    """그 달 말까지의 평년 누적 출고율과 그달 몫. 7월은 0, 4·5월은 남은 것을 모두 낸다."""
    f = {7: 0.01, **cal, 4: 0.995, 5: 1.0}
    if m == 6:
        return 0.0, 0.0
    prev = f.get(m - 1 if m > 1 else 12, 0.0) if m != 7 else 0.0
    if m in (4, 5):
        return 0.0, max(f[m] - prev, 0.0)
    return f[m], max(f[m] - prev, 0.0)


def fair(s: State, p: Params, m: int, q_old, q_new) -> np.ndarray:
    ld = lead(m)
    return np.atleast_1d(s.normal[m - 1] + p.beta * ((1 - ld) * q_old + ld * (q_new if m <= 6 else q_old)))


def logit(x):
    x = np.clip(x, 1e-4, 1 - 1e-4)
    return np.log(x / (1 - x))


def sigm(x):
    return 1 / (1 + np.exp(-x))
