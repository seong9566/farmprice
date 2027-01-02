"""13차 가상 거래소. 12차(market12.py)를 고쳐 만든 것. 주 단위, 참여자 94명, 가격은 지정가 주문이 맞붙어 생긴다.

12차에서 고친 것
  1. 이어서 돌릴 때 참여자의 크기·위험 성향·시장관·소매가·주문 이월이 난수로 다시 만들어지던 문제. 모두 상태(ag, aux)에 담아
     100주를 한 번에 돌린 것과 50주씩 나눠 돌린 것이 똑같다(tests/test_research_r13.py에서 확인).
  2. 공급 변화에 값이 실제의 절반만 움직이던 문제. 값이 평년으로 되돌아간다고 믿는 세기(anchor), 수입의 반응(impr),
     장 분위기의 지속(mrho)을 매개변수로 꺼내고, 급한 매수의 폭(urge)을 넓게 열었다.
  3. 참여자가 경험으로 배운다(lrn=2): 분기마다 같은 업종의 다른 사람과 번 돈을 견주어, 더 번 사람의 태도(버티기, 추세 믿기, 재고 폭, 저장 적극성)를
     일부 따라 하고 조금씩 바꿔 본다. lrn=1은 12차처럼 세 가지 전망 규칙의 무게만 배우고, lrn=0은 아무것도 배우지 않는다.
단위: 물량 1 = 평년 한 주 소비, 가격 1 = 평년 도매가. 가격 예측 모델의 값은 어디에도 들어가지 않는다.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import numpy as np
from numba import njit

NF, NS, NI, NW, NR, NG = 40, 15, 6, 12, 20, 1
N = NF + NS + NI + NW + NR + NG
F0, S0, I0, W0, R0, G0 = 0, NF, NF + NS, NF + NS + NI, NF + NS + NI + NW, N - 1
KIND = np.concatenate([np.full(n, i) for i, n in enumerate((NF, NS, NI, NW, NR, NG))])


@dataclass
class Par:
    """앞의 열한 개(cal)는 2013~2021년 가격의 특징에 맞춰 정하고, 나머지는 품목 구조와 가정이다."""
    eps: float = 0.45        # 소비자 수요의 가격 탄력성
    trend: float = 0.6       # 추세 추종의 세기
    signal: float = 0.8      # 재고·출하 신호를 값에 옮기는 세기
    noise: float = 0.10      # 신호의 잡음(정보 비대칭의 크기)
    risk: float = 0.06       # 저장·투기에 요구하는 위험 보상
    urge: float = 0.10       # 급한 매도·매수가 값을 양보하는 폭
    herd: float = 0.4        # 남들이 하는 대로 따라가는 정도
    dsd: float = 0.04        # 수요 충격(주)
    ssd: float = 0.05        # 출하 충격(주)
    hold: float = 2.0        # 기대가 출하 시기를 바꾸는 정도
    mood: float = 0.03       # 그날 장 전체의 분위기(모든 호가에 함께 실리는 한 주짜리 흔들림)
    storable: float = 1.0    # 1 = 양파·마늘(한 번 수확해 저장), 0 = 돼지·한우(날마다 출하)
    loss_f: float = 0.006    # 농가 보관 감모(주)
    loss_s: float = 0.004    # 저온창고 감모(주)
    loss_w: float = 0.010    # 유통 재고 감모(주)
    carry: float = 0.002     # 보관비(주, 평년 가격 대비)
    rate: float = 0.0010     # 자금 이자(주)
    freight: float = 0.03    # 운송비(평년 가격 대비)
    margin: float = 0.35     # 소매 마진
    up: float = 0.35         # 도매가 오름의 4주 전가율(11차 추정)
    down: float = 0.11       # 도매가 내림의 4주 전가율(11차 추정)
    imp_base: float = 0.08   # 늘 들어오는 수입의 비중
    imp_cap: float = 0.25    # 추가 수입의 한 주 한도
    lead: int = 5            # 수입 주문에서 도착까지(주)
    cost_imp: float = 0.95   # 수입 원가(평년 도매가 대비, 관세·운송 포함)
    gov_hi: float = 1.5      # 정부가 비축을 푸는 값
    gov_lo: float = 0.65     # 정부가 사들이는 값
    gov_cap: float = 0.10    # 정부의 한 주 한도
    learn: float = 0.94      # 예측 실패 기억의 남는 비율(주)
    cap_s: float = 26.0      # 저장업체 창고 전체
    talk: int = 3            # 소매상이 값을 묻는 도매상 수
    anchor: float = 0.35     # 값이 평년으로 되돌아간다고 믿는 세기
    impr: float = 2.0        # 늘 들어오는 수입이 값에 반응하는 세기
    mrho: float = 0.0        # 장 분위기가 다음 주로 이어지는 정도


NPAR = len(astuple(Par()))


@njit(cache=True)
def auction(ap, aq, bp, bq, last):
    """단일가 경매. 파는 주문(ap, aq)과 사는 주문(bp, bq)을 겹쳐 체결 가격과 사람별 체결량을 정한다. 끝자리는 주문량에 비례해 나눈다."""
    n = len(ap)
    fa, fb = np.zeros(n), np.zeros(n)
    so, bo = np.argsort(ap), np.argsort(-bp)
    i = j = 0
    ra, rb, vol = 0.0, 0.0, 0.0
    lo = hi = last
    while i < n and aq[so[i]] <= 0:
        i += 1
    while j < n and bq[bo[j]] <= 0:
        j += 1
    best_a, best_b = (ap[so[i]] if i < n else np.nan), (bp[bo[j]] if j < n else np.nan)
    if i < n:
        ra = aq[so[i]]
    if j < n:
        rb = bq[bo[j]]
    while i < n and j < n and ap[so[i]] <= bp[bo[j]]:
        q = min(ra, rb)
        fa[so[i]] += q
        fb[bo[j]] += q
        vol += q
        lo, hi = ap[so[i]], bp[bo[j]]
        ra -= q
        rb -= q
        if ra <= 1e-12:
            i += 1
            while i < n and aq[so[i]] <= 0:
                i += 1
            if i < n:
                ra = aq[so[i]]
        if rb <= 1e-12:
            j += 1
            while j < n and bq[bo[j]] <= 0:
                j += 1
            if j < n:
                rb = bq[bo[j]]
    if vol > 0:
        a2 = ap[so[i]] if i < n else hi            # 다음 매도 호가와 다음 매수 호가 사이에서 체결 가격을 정한다
        b2 = bp[bo[j]] if j < n else lo
        p = 0.5 * (max(lo, min(b2, hi)) + min(hi, max(a2, lo)))
    elif best_a == best_a and best_b == best_b:
        p = 0.5 * (best_a + best_b)               # 거래 없음: 호가의 가운데(체결량 0으로 적힌다)
    elif best_a == best_a:
        p = min(last, best_a)
    elif best_b == best_b:
        p = max(last, best_b)
    else:
        p = last
    return p, vol, fa, fb


@njit(cache=True)
def sim(par, weeks, w0, seed, stock, cash, belief, prev, norm, pipe, harvest, demand, cost, impcap, wseas, govq, fearful, out, acc, book, ag, aux, gene, t0, lrn):
    """par: 매개변수. stock·cash: 처음 상태(바뀐다). harvest·demand·cost·impcap: 주별 출하·수요·수입 원가·추가 수입 한도의 배수. out: 주별 기록."""
    (eps, trend, signal, noise, risk, urge, herd, dsd, ssd, hold, mood, storable, loss_f, loss_s, loss_w, carry, rate, freight, margin, up, down, imp_base, imp_cap, lead, cost_imp, gov_hi, gov_lo, gov_cap, learn, cap_s, talk, anchor, impr, mrho) = par
    np.random.seed(seed)
    n, lead, talk = len(stock), int(lead), int(talk)
    kind = np.zeros(n, np.int64)
    kind[S0:I0], kind[I0:W0], kind[W0:R0], kind[R0:G0], kind[G0] = 1, 2, 3, 4, 5
    ns = np.array([1.4, 1.0, 1.1, 0.6, 1.2, 0.8])                 # 정보 정확도(작을수록 잘 안다): 도매상이 가장 밝다
    m0 = cash.sum()
    x = np.log(prev[-1])
    if aux[0] == 0.0:                                             # 처음 한 번만 사람을 만든다
        aux[0] = 1.0
        for a, b in ((F0, S0), (S0, I0), (I0, W0), (W0, R0), (R0, G0)):
            for i in range(a, b):
                ag[i, 0] = np.exp(0.6 * np.random.normal())
            ag[a:b, 0] /= ag[a:b, 0].sum()
        ag[G0, 0] = 1.0
        for i in range(n):
            ag[i, 1] = np.exp(0.5 * np.random.normal())           # 위험 회피
            ag[i, 2] = np.random.normal()                         # 사람마다 다른 시장관(천천히 바뀜)
            ag[i, 5] = max(cash[i], 1e-6)                         # 처음 자본
            ag[i, 7] = cash[i] + np.exp(x) * stock[i]
        ag[W0:R0, 6] = ag[W0:R0, 0]
        aux[3] = x
        aux[8:8 + NR] = x + np.log(1 + margin)
        aux[8 + NR:8 + 2 * NR] = 1.0 / NR
    size, ra, bias, pnl, back, cap0, sale, worth = ag[:, 0], ag[:, 1], ag[:, 2], ag[:, 3], ag[:, 4], ag[:, 5], ag[:, 6], ag[:, 7]
    wt, wd, ref, buy_mood, mst = aux[1], aux[2], aux[3], aux[4], aux[5]
    ret, dem_prev, miss = aux[8:8 + NR], aux[8 + NR:8 + 2 * NR], aux[8 + 2 * NR:8 + 3 * NR]
    for t in range(weeks):
        wk = (w0 + t) % 52
        np.random.seed(seed * 10007 + t0 + t)                           # 주마다 난수를 다시 맞춘다: 충격이 있는 시장과 없는 시장이 끝까지 같은 난수를 쓰게
        jump = 4.0 if np.random.random() < 0.03 else 1.0           # 드물게 큰 충격(날씨, 사고)
        wd = 0.9 * wd + dsd * np.random.normal() * jump
        wt = 0.8 * wt + ssd * np.random.normal() * jump
        # 1. 수확·출하 준비
        h = harvest[t] * np.exp(wt + ssd * np.random.normal())
        for i in range(F0, S0):
            stock[i] += h * size[i]
        acc[t, 0] += h
        # 2. 수입품 도착
        lk = (t0 + t) % lead
        arr = pipe[lk].sum()
        for i in range(NI):
            stock[I0 + i] += pipe[lk, i]
            pipe[lk, i] = 0.0
        acc[t, 1] += arr
        # 3. 감모
        w = 0.0
        for i in range(n):
            r = loss_f if kind[i] == 0 else loss_s if kind[i] in (1, 2, 5) else loss_w
            stock[i] -= stock[i] * r
            w += stock[i] / (1 - r) * r
        # 4. 기대: 추세, 평년으로 되돌아감, 재고 신호를 자기 성적에 따라 섞는다
        T4 = x - np.log(prev[-5])
        tot = stock.sum()
        N8 = norm[(wk + 8) % 52] - norm[wk]
        gap = norm[wk] - x
        scarce = max(-0.6, min(0.6, np.log(max(wseas[wk], 1e-6)) - np.log(max(tot + pipe.sum(), 1e-6))))
        E = np.empty(n)
        view = np.empty((n, 3))
        for i in range(n):
            bias[i] = 0.97 * bias[i] + 0.243 * np.random.normal()
            view[i, 0] = trend * np.exp(gene[i, 1]) * T4 + noise * 0.5 * np.random.normal()
            view[i, 1] = anchor * gap + N8
            view[i, 2] = signal * (scarce + noise * 3 * ns[kind[i]] * bias[i]) + anchor * gap + N8
            s = 0.0
            e = 0.0
            for k in range(3):
                v = np.exp(-6.0 * belief[i, k])
                s += v
                e += v * view[i, k]
            E[i] = e / s
        crowd = E.mean()
        for i in range(n):
            E[i] = min(max((1 - herd) * E[i] + herd * (0.5 * crowd + 0.5 * trend * T4), -0.5), 0.5)
        mst = mrho * mst + mood * np.random.normal() * jump
        P = np.exp(0.6 * x + 0.1 * (np.log(prev[-2]) + np.log(prev[-3]) + np.log(prev[-4]) + np.log(prev[-5])) + mst)  # 호가의 기준: 지난주 값과 한 달 평균
        # 5. 산지·도매 경매: 지정가 주문
        ap, aq, bp, bq = np.full(n, np.inf), np.zeros(n), np.zeros(n), np.zeros(n)
        need = demand[t] * np.exp(wd)
        for i in range(F0, S0):
            if storable > 0.5:
                left = max(3.0, float((22 - wk) % 52))             # 다음 수확까지 남은 주
                base = 1.0 / min(left, 14.0)                       # 농가는 창고가 없어 석 달 안에 넘긴다
            else:
                base = 0.75
            tilt = np.exp(-hold * np.exp(gene[i, 0]) * ra[i] * (E[i] - 8 * carry / P) - (0.8 * fearful if T4 < -0.05 else 0.0) * T4 * 4)
            q = stock[i] * min(1.0, base * tilt)
            aq[i] = q
            ap[i] = max(0.2, P * np.exp(E[i] * 0.5 - urge * min(ra[i], 2.0) * (0.5 + 0.5 * (storable < 0.5)) + noise * 0.3 * np.random.normal()))  # 수확·운반비도 안 나오는 값에는 팔지 않는다
        cap_tot = cap_s
        for i in range(S0, I0):
            z1, z2 = np.random.normal(), np.random.normal()
            edge = E[i] + (norm[(wk + 16) % 52] - norm[wk]) * 0.5 - 12 * (carry / P + rate + loss_s) - risk * ra[i]
            room = max(0.0, cap_tot * size[i] - stock[i])
            if edge > 0 and room > 0:
                q = min(room, cap_tot * size[i] * min(0.25, 1.5 * np.exp(gene[i, 3]) * edge), max(0.0, cash[i]) / (P * 1.1))
                bq[i], bp[i] = q, P * np.exp(min(edge, 0.25) * 0.6 + noise * 0.3 * z1)
            left = max(3.0, float((20 - wk) % 52)) if storable > 0.5 else 14.0
            q = stock[i] * min(1.0, 1.0 / left * np.exp(-hold * ra[i] * E[i]) * (1.0 if edge <= 0 else 0.2))
            if bq[i] == 0:
                aq[i], ap[i] = q, P * np.exp(max(E[i], -0.3) * 0.5 - urge * 0.5 + noise * 0.3 * z2)
        for i in range(I0, W0):
            aq[i], ap[i] = stock[i] * min(1.0, 0.6 * np.exp(-hold * E[i])), P * np.exp(E[i] * 0.3 - urge * 0.7 + noise * 0.3 * np.random.normal())
        for i in range(W0, R0):
            want = sale[i] * (1.7 * np.exp(0.5 * gene[i, 2]) + 1.5 * max(-0.35, min(0.9, E[i] / max(0.3, ra[i])))) + back[i]
            q = max(0.0, want - stock[i])
            short = min(2.5, q / max(1e-9, sale[i]))
            bq[i] = min(q, max(0.0, cash[i]) / (P * 1.05))
            bp[i] = P * np.exp(E[i] * 0.5 + urge * (short - 1.0) + noise * 0.3 * np.random.normal())
        g = govq[t]
        if g > 0 and stock[G0] > 0:                                # 시나리오로 준 방출
            aq[G0], ap[G0] = min(stock[G0], g), P * 0.85
        elif g < 0:
            bq[G0], bp[G0] = -g, P * 1.1
        elif P > gov_hi and stock[G0] > 0:
            aq[G0], ap[G0] = min(stock[G0], gov_cap), P * 0.92
        elif P < gov_lo:
            bq[G0], bp[G0] = gov_cap, P * 1.05
        p, vol, fa, fb = auction(ap, aq, bp, bq, P)
        for i in range(n):
            stock[i] += fb[i] - fa[i]
            cash[i] += p * (fa[i] - fb[i])
            pnl[i] = 0.92 * pnl[i] + p * (fa[i] - fb[i])
            if stock[i] < 0 and stock[i] > -1e-9:
                stock[i] = 0.0
        if len(book) > t:                                          # 화면용 기록: 사람별 매도·매수 호가와 주문·체결량
            for i in range(n):
                book[t, i, 0], book[t, i, 1], book[t, i, 2] = ap[i], aq[i], fa[i]
                book[t, i, 3], book[t, i, 4], book[t, i, 5] = bp[i], bq[i], fb[i]
        ship = freight * vol                                       # 운송비는 산 쪽이 바깥에 낸다
        for i in range(n):
            cash[i] -= freight * fb[i]
        out[t, 0], out[t, 1], out[t, 2], out[t, 3] = p, vol, aq.sum(), bq.sum()
        out[t, 4] = aq.sum() - fa.sum()
        out[t, 5] = bq.sum() - fb.sum()
        # 6. 도매상-소매상 흥정: 소매상이 몇 곳에 묻고 서로 한 걸음씩 양보한다
        sold, deal = 0.0, 0.0
        got, ask_w = np.zeros(n), np.zeros(n)
        order = np.random.permutation(NR)
        whom = np.random.randint(0, NW, (NR, 12))
        for z in order:
            i = R0 + z
            fear = min(1.0, max(0.0, buy_mood))
            want = max(0.0, dem_prev[z] * (1.5 * np.exp(0.5 * gene[i, 2]) + 1.0 * max(-0.4, min(0.8, E[i])) + fear) - stock[i]) + 0.5 * back[i]
            back[i] = 0.0
            asks = want
            thin = min(1.0, stock[i] / max(dem_prev[z], 1e-9))
            keep = np.exp(ret[z]) / (1 + 0.3 * margin) * (1 + 0.5 * (1 - thin))   # 이 값을 넘으면 마진이 너무 얇다. 진열대가 비면 손해를 보고도 산다
            for c_ in range(talk):
                if want <= 1e-9:
                    break
                j = W0 + whom[z, c_]
                tight = min(4.0, sale[j] / max(stock[j], 1e-9))
                ask_w[j] += want / talk
                ask = p * (1.0 + 0.05 + 0.05 * min(2.0, tight)) + freight
                bid = min(keep, p * (1.0 + 0.10 * min(1.5, want / max(dem_prev[z], 1e-9))) + freight)
                for _r in range(3):                               # 세 번까지 양보
                    if bid >= ask:
                        break
                    ask, bid = ask - 0.25 * (ask - bid) * (1.0 if tight < 1 else 0.4), bid + 0.35 * (ask - bid) * (1.0 if stock[i] < dem_prev[z] else 0.3)
                if bid >= ask * 0.985 and stock[j] > 0:
                    c = 0.5 * (ask + bid)
                    q = min(want, stock[j], max(0.0, cash[i]) / c)
                    if q > 0:
                        stock[j] -= q
                        stock[i] += q
                        cash[j] += c * q
                        cash[i] -= c * q
                        want -= q
                        got[j] += q
                        sold += q
                        deal += c * q
                else:
                    out[t, 14] += 1.0
            back[i] = min(want, dem_prev[z])
            out[t, 6] += want
            out[t, 7] += asks
        for j in range(W0, R0):
            back[j] = 0.5 * max(0.0, ask_w[j] - got[j]) + 0.25 * back[j]          # 못 대 준 주문은 다음 주로 넘어간다
            back[j] = min(back[j], sale[j])
            sale[j] = max(0.02 / NW, 0.85 * sale[j] + 0.15 * max(got[j], min(ask_w[j], 1.5 * sale[j])))
        # 7. 소비자: 값이 오르면 늦게 반응하고, 가게끼리 값으로 겨룬다
        cp = deal / sold if sold > 0 else p + freight
        eaten = spend = 0.0
        ref = 0.96 * ref + 0.04 * x
        mean_ret = ret.mean()
        den = 0.0
        for z in range(NR):
            den += size[R0 + z] * np.exp(-4.0 * (ret[z] - mean_ret))
        for z in range(NR):
            i = R0 + z
            goal = np.log(cp * (1 + margin))
            d4 = goal - ret[z]
            ret[z] += (1 - (1 - up) ** 0.25) * d4 if d4 > 0 else (1 - (1 - down) ** 0.25) * d4
            ret[z] += 0.15 * miss[z]                               # 품절이 나면 값을 올린다
            share = size[i] * np.exp(-4.0 * (ret[z] - mean_ret)) / den
            d = need * share * np.exp(-eps * (ret[z] - np.log(1 + margin)))
            q = min(d, stock[i])
            stock[i] -= q
            cash[i] += q * np.exp(ret[z])
            eaten += q
            spend += q * np.exp(ret[z])
            out[t, 8] += d - q
            miss[z] = (d - q) / max(d, 1e-9)
            dem_prev[z] = 0.7 * dem_prev[z] + 0.3 * d
        buy_mood = 0.8 * buy_mood + 0.5 * max(0.0, out[t, 8] / need - 0.03)
        # 8. 수입 주문: 팔릴 값이 원가를 넘으면 늘린다. 물건값은 바로 바깥에 낸다
        land = cost_imp * cost[t]
        newq = paid = 0.0
        for i in range(NI):
            k = I0 + i
            e = (np.log(p) + 0.6 * E[k]) - np.log(land)
            q = imp_base * size[k] * min(2.0, max(0.1, 1 + impr * e)) + imp_cap * impcap[t] * size[k] * min(1.0, max(0.0, (e - 0.5 * risk * ra[k]) * 2.5))
            q = min(q * min(1.0, impcap[t]), max(0.0, cash[k]) / land)      # 1보다 작으면 수입 전체가 그만큼 준다(검역·물류 제한)
            pipe[lk, i] += q
            cash[k] -= q * land
            newq += q
            paid += q * land
        # 9. 비용(보관, 생산), 농가 생계비, 배우기
        keepc = prod = 0.0
        for i in range(n):
            c = carry * stock[i]
            cash[i] -= c
            keepc += c
        for i in range(F0, S0):
            c = 0.75 * h * size[i]
            cash[i] -= c
            prod += c
        inj = 0.0
        for i in range(n - 1):
            if cash[i] > 1.5 * cap0[i]:
                inj -= cash[i] - 1.5 * cap0[i]
                worth[i] -= cash[i] - 1.5 * cap0[i]
                cash[i] = 1.5 * cap0[i]
            elif cash[i] < 0.1 * cap0[i]:
                inj += 0.5 * cap0[i] - cash[i]
                worth[i] += 0.5 * cap0[i] - cash[i]
                cash[i] = 0.5 * cap0[i]
                out[t, 23] += 1.0
        acc[t, 15] = inj
        nx = np.log(p)
        for i in range(n):
            for k in range(3 if lrn > 0 else 0):
                belief[i, k] = learn * belief[i, k] + (1 - learn) * abs((nx - x) * 8 - view[i, k]) * 0.5
        x = nx
        if (t0 + t) % 13 == 12:                                    # 분기마다 번 돈을 견주고 배운다
            gain = np.empty(n)
            for i in range(n):
                w1 = cash[i] + p * stock[i]
                gain[i] = (w1 - worth[i]) / max(size[i], 1e-9)
                worth[i] = w1
            if lrn > 1:
                old = gene.copy()
                for a, b in ((F0, S0), (S0, I0), (I0, W0), (W0, R0), (R0, G0)):
                    for i in range(a, b):
                        j = np.random.randint(a, b)
                        for k in range(4):
                            if gain[j] > gain[i]:
                                gene[i, k] += 0.3 * (old[j, k] - old[i, k])
                            gene[i, k] = min(1.0, max(-1.0, gene[i, k] + 0.08 * np.random.normal()))
        for k in range(len(prev) - 1):
            prev[k] = prev[k + 1]
        prev[-1] = p
        norm[wk] = 0.8 * norm[wk] + 0.2 * x                        # 평년 기억은 한 해에 한 번 고친다
        acc[t, 2], acc[t, 3], acc[t, 4], acc[t, 5], acc[t, 6], acc[t, 7], acc[t, 8] = w, eaten, spend, paid, keepc, prod, ship
        acc[t, 9], acc[t, 10], acc[t, 11], acc[t, 12] = stock.sum(), cash.sum(), pipe.sum(), stock.min()
        acc[t, 13], acc[t, 14] = newq, cash.min()
        out[t, 9], out[t, 10], out[t, 11], out[t, 12] = eaten, np.exp(ret.mean()), newq, arr
        out[t, 13] = stock[F0:S0].sum()
        out[t, 15], out[t, 16], out[t, 17], out[t, 18] = stock[S0:I0].sum(), stock[W0:R0].sum() + stock[R0:G0].sum(), aq[F0:S0].sum() / max(1e-9, stock[F0:S0].sum() + fa[F0:S0].sum()), E[W0:R0].mean()
        out[t, 19], out[t, 20], out[t, 21], out[t, 22] = fb[S0:I0].sum(), aq[G0] if fa[G0] > 0 else 0.0, fa[G0], w
        out[t, 24], out[t, 25], out[t, 26], out[t, 27] = gene[F0:S0, 0].mean(), gene[:, 1].mean(), gene[W0:G0, 2].mean(), gene[S0:I0, 3].mean()
    aux[1], aux[2], aux[3], aux[4], aux[5] = wt, wd, ref, buy_mood, mst
    return m0


COL = ["price", "volume", "ask_qty", "bid_qty", "ask_unfilled", "bid_unfilled", "retail_unfilled", "retail_want", "consumer_short", "eaten", "retail_price", "import_order", "import_arrive", "farm_stock", "deal_failed", "store_stock", "trade_stock", "farm_sell_rate", "expect", "store_buy", "gov_offer", "gov_sold", "waste", "bankrupt", "g_hold", "g_trend", "g_buffer", "g_store"]


def season(p: Par) -> np.ndarray:
    """주별 평년 출하(합 52). 저장 작물은 20~27주에 몰리고, 축산은 고르며 여름에 조금 준다."""
    w = np.arange(52)
    if p.storable > 0.5:
        s = np.exp(-0.5 * ((w - 24) / 2.2) ** 2) + 0.10 * np.exp(-0.5 * ((w - 15) / 2.5) ** 2)
        s = s / s.sum() * 52 * (1 - p.imp_base) * 1.13               # 감모만큼 더 거둔다
    else:
        s = (1 + 0.06 * np.cos(2 * np.pi * (w - 48) / 52)) * (1 - p.imp_base) * 1.02
    return s


@dataclass
class State:
    stock: np.ndarray
    cash: np.ndarray
    belief: np.ndarray
    prev: np.ndarray
    norm: np.ndarray
    pipe: np.ndarray
    ag: np.ndarray
    aux: np.ndarray
    gene: np.ndarray
    t0: int = 0

    def copy(self) -> State:
        return State(*(v.copy() for v in (self.stock, self.cash, self.belief, self.prev, self.norm, self.pipe, self.ag, self.aux, self.gene)), self.t0)


def fresh(p: Par, w0: int = 0) -> State:
    st = np.zeros(N)
    if p.storable > 0.5:
        st[S0:I0], st[F0:S0] = 20 / NS, 1.0 / NF
    else:
        st[S0:I0], st[F0:S0] = 1.5 / NS, 0.3 / NF
    st[W0:R0], st[R0:G0], st[G0], st[I0:W0] = 1.6 / NW, 1.2 / NR, 3.0, 0.1 / NI
    cash = np.concatenate([np.full(NF, 40 / NF), np.full(NS, 40 / NS), np.full(NI, 20 / NI), np.full(NW, 40 / NW), np.full(NR, 60 / NR), np.full(1, 1000.0)])
    return State(st, cash, np.full((N, 3), 0.1), np.ones(9), np.zeros(52), np.full((int(p.lead), NI), p.imp_base / NI), np.zeros((N, 8)), np.zeros(8 + 3 * NR), np.zeros((N, 4)))


def run(p: Par, weeks: int, seed: int, w0: int = 0, state: State | None = None, wseas: np.ndarray | None = None, harvest=1.0, demand=1.0, cost=1.0, impcap=1.0, gov=0.0, fearful: float = 0.0, keep: bool = False, lrn: int = 2) -> dict:
    """harvest·demand·cost·impcap·gov: 숫자 하나 또는 주별 배열(평년 대비 배수, gov는 물량)."""
    s = (state or fresh(p, w0)).copy()
    arr = lambda v: np.broadcast_to(np.asarray(v, float), (weeks,)).copy()
    base = season(p)[(w0 + np.arange(weeks)) % 52]
    out, acc, book = np.zeros((weeks, len(COL))), np.zeros((weeks, 16)), np.zeros((weeks if keep else 0, N, 6))
    a0, c0, pi0 = s.stock.sum(), s.cash.sum(), s.pipe.sum()
    ws = np.full(52, s.stock.sum() + s.pipe.sum()) if wseas is None else wseas
    sim(tuple(float(v) for v in astuple(p)), weeks, w0, seed, s.stock, s.cash, s.belief, s.prev, s.norm, s.pipe, arr(harvest) * base, arr(demand), arr(cost), arr(impcap), ws.astype(float), arr(gov), fearful, out, acc, book, s.ag, s.aux, s.gene, s.t0, lrn)
    s.t0 += weeks
    A = acc
    goods = a0 + pi0 + np.cumsum(A[:, 0] + A[:, 13] - A[:, 2] - A[:, 3]) - A[:, 9] - A[:, 11]
    money = c0 + np.cumsum(A[:, 4] - A[:, 5] - A[:, 6] - A[:, 7] - A[:, 8] + A[:, 15]) - A[:, 10]
    return {"out": out, "state": s, "goods_error": float(np.abs(goods).max()), "money_error": float(np.abs(money).max()), "min_stock": float(A[:, 12].min()), "min_cash": float(A[:, 14].min()), "total": A[:, 9] + A[:, 11], "acc": acc, "book": book}


def warm(p: Par, seed: int, years: int = 6, lrn: int = 2) -> tuple[State, np.ndarray]:
    """평년 조건으로 여러 해 돌려 자리를 잡힌 뒤의 상태(0주 시작)와 주별 평년 재고. 재고 기준을 두 번 고쳐 잡는다."""
    s, ws = None, None
    for _ in range(2):
        r = run(p, 52 * years, seed, 0, s, ws, lrn=lrn)
        s = r["state"]
        ws = r["total"].reshape(years, 52)[years // 2:].mean(axis=0)
    return s, ws


if __name__ == "__main__":
    import time

    for q in (Par(), Par(storable=0.0, imp_base=0.3, cap_s=4.0, loss_s=0.001, loss_f=0.0)):
        s, ws = warm(q, 1)
        t0 = time.time()
        r = run(q, 520, 2, 0, s, ws)
        o = r["out"]
        P = o[:, 0]
        d = np.diff(np.log(P))
        print("초", round(time.time() - t0, 3), "가격 평균·최소·최대", P.mean().round(2), P.min().round(2), P.max().round(2), "주간 변동", d.std().round(3), "물건·돈 오차", r["goods_error"], r["money_error"], "최소 재고", r["min_stock"], "최소 현금", r["min_cash"])
        print(" 계절", np.exp(np.log(P).reshape(10, 52).mean(0))[::4].round(2), "소비", o[:, 9].mean().round(2), "품절", o[:, 8].mean().round(3), "체결", o[:, 1].mean().round(2), "창고", o[:, 15].reshape(10, 52).mean(0)[::4].round(1))
