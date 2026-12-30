"""조건부 시나리오: 2026-12-28의 가격·재고에서 시작해 한 조건만 바꾼 시장과 그대로 둔 시장을 같은 난수로 견준다. 예측이 아니고 일어날 확률도 아니다.

    <numba 환경>/bin/python scripts/research/r12/scenario12.py      # scenario12.csv, scenario12_path.csv, scenario12_past.csv

충격은 2주 뒤 시작한다. onset: 값 차이가 처음 2%를 넘은 주. normal: 가장 컸던 차이의 4분의 1(적어도 2%) 안으로 돌아와 끝까지 머문 첫 주.
past_elastic_pct: 같은 크기의 공급 변화를 실제 과거의 탄력성(양파 -1.71, 돼지 -2.00)으로 옮긴 값. 가상 거래소는 큰 충격을 실제보다 작게 내는 버릇이 있어 함께 적는다.
"""

from __future__ import annotations

import market12 as K
import numpy as np
import pandas as pd
from common12 import OUT, W
from marketuse12 import PARAMS, start

N, SEEDS, W0 = 78, 40, 51
ELA = {"onion": -1.71, "pork": -2.00}
FX = 1.1


def shocks(item: str) -> dict:
    one, z = np.ones(N), np.zeros(N)
    t = np.arange(N)
    on = lambda v, a=2, b=N: np.where((t >= a) & (t < b), v, 1.0)
    fade = np.where(t < 2, 0, np.exp(-np.maximum(0, t - 8) / 13)) if item == "pork" else (t >= 2).astype(float)   # 돼지는 여섯 달에 걸쳐 사라짐(11차 추정), 양파는 이어짐
    crop = (t >= 23).astype(float)                                                                                   # 저장 작물의 생산 충격은 다음 수확(6월)부터
    S = {}
    for x in (5, 10, 20):
        S[f"환율 +{x}%"] = ({"cost": 1 + FX * x / 100 * fade}, None, "추정(환율→수입 단가 1.1배)")
    for x in (10, 20, 30):
        S[f"{'수입육' if item == 'pork' else '수입량'} -{x}%"] = ({"impcap": on(1 - x / 100)}, None, "가정")
    if item == "pork":
        S["도축량 -5%(석 달)"] = ({"harvest": on(0.95, 2, 15)}, -0.05, "관측 범위 안")
        S["도축량 -10%(석 달)"] = ({"harvest": on(0.90, 2, 15)}, -0.10, "가정")
        S["사료값 급등(+30%, 반년 뒤 출하 -5%)"] = ({"harvest": on(0.95, 28)}, -0.05, "가정(입식 감소의 크기는 확인 못 함)")
        S["폭염(여름 출하 -6%)"] = ({"harvest": on(0.94, 28, 38)}, -0.06, "가정")
        S["가축질병(8주 출하 -15%, 4주 소비 -5%)"] = ({"harvest": on(0.85, 2, 10), "demand": on(0.95, 2, 6)}, -0.15, "가정(2019년 ASF·2011년 구제역 참고)")
        S["출하 몰림(4주 +15%)"] = ({"harvest": on(1.15, 2, 6)}, 0.15, "가정")
        big = {"harvest": on(0.90, 2, 15)}
        bq = -0.10
    else:
        for n, v, b in (("생산량 -10%", -0.10, "관측: 단수 편차 하위 10%"), ("생산량 -20%", -0.20, "가정"), ("폭염(단수 -9%)", -0.09, "관측: 하위 10%"), ("폭우(단수 -9%, 부패 +)", -0.12, "관측 + 가정"), ("한파·냉해(단수 -16%)", -0.16, "관측: 2012년")):
            S[n] = ({"harvest": 1 + v * crop}, v, b)
        S["비축 물량 대량 방출(4주)"] = ({"gov": np.where((t >= 2) & (t < 6), 0.35, 0)}, None, "가정(시장에 0.35주 치씩 더 나옴)")
        big, bq = {"harvest": 1 - 0.10 * crop}, -0.10
    seol = (t >= 3) & (t < 6)
    S["명절 수요(설 앞 3주 +10%)"] = ({"demand": np.where(seol, 1.10, 1.0)}, None, "가정")
    S["정부 비축 방출(8주)"] = ({"gov": np.where((t >= 2) & (t < 10), 0.12, 0)}, None, "가정(한 주 소비의 12%씩)")
    S["복합: 환율 +10%·수입 -20%·공급 -10%"] = ({"cost": 1 + FX * 0.10 * fade, "impcap": on(0.8), **big}, bq, "추정 + 가정")
    return S


def main() -> None:
    s = pd.read_parquet(W / "r10start/baseline/series8.parquet", columns=["date", "x", "key"])
    f = pd.read_parquet(OUT / "frame10.parquet", columns=["key", "date", "now"])
    rows, paths = [], []
    for item in PARAMS:
        x = pd.concat([s[s.key == item].set_index("date").x, f[f.key == item].set_index("date").now]).sort_index()
        x = x[~x.index.duplicated(keep="last")]
        x = x.reindex(pd.date_range(x.index[0], x.index[-1])).ffill(limit=10).rolling(7, min_periods=2).mean()
        nm = pd.concat([x.shift(364 * j) for j in range(1, 6)], axis=1).mean(axis=1)
        o = x.index[-1]
        dev = (x - nm).reindex(o - pd.to_timedelta(np.arange(8, -1, -1) * 7, "D")).ffill().fillna(0).to_numpy()
        h = pd.read_parquet(W / f"r11/head_{item}.parquet").sort_values("origin").iloc[-1]
        mul = float(np.exp(np.clip(h.stock_dev, -0.6, 0.6)))
        base = {}
        for sd in range(SEEDS):
            st, ws = start(item, sd, W0, dev, mul)
            base[sd] = (st, ws, K.run(PARAMS[item], N, 800 + sd, W0, st, ws)["out"])
        for name, (kw, dq, basis) in shocks(item).items():
            D, B = [], []
            for sd, (st, ws, b) in base.items():
                a = K.run(PARAMS[item], N, 800 + sd, W0, st, ws, **kw)["out"]
                D.append(np.log(a[:, 0] / b[:, 0]))
                i0 = min(int(np.flatnonzero(np.broadcast_to(np.asarray(v, float), (N,)) != (0 if k == "gov" else 1))[0]) for k, v in kw.items() if np.any(np.asarray(v) != (0 if k == "gov" else 1)))
                u = lambda x, j, i0=i0: x[i0 : i0 + 26, K.COL.index(j)].mean()                                                # 충격이 시작한 주부터 반년
                e = lambda j: (u(a, j) / u(b, j) - 1) * 100 if u(b, j) > 0.02 else np.nan                                      # 기준이 0에 가까우면 비율을 내지 않는다
                B.append({"farm_sell_rate": e("farm_sell_rate"), "store_buy": e("store_buy"), "store_stock": e("store_stock"), "import_order": e("import_order"), "eaten": e("eaten"), "retail_price": e("retail_price")})
            D = pd.DataFrame(D).T.rolling(4, min_periods=1).mean().T.to_numpy()                  # 넉 주 평균
            m = np.expm1(np.median(D, axis=0)) * 100
            j = int(np.abs(m).argmax())
            on = np.flatnonzero(np.abs(m) > 2)
            lim = max(2.0, abs(m[j]) / 4)
            back = np.flatnonzero(np.abs(m[j:]) > lim)
            nb = j + int(back[-1]) + 1 if len(back) else j
            q = np.expm1(np.quantile(D[:, j], [0.1, 0.9])) * 100
            rows.append({"item": {"onion": "양파", "pork": "돼지"}[item], "scenario": name, "basis": basis, "supply_change_pct": None if dq is None else dq * 100, "peak_change_pct": m[j], "low": q[0], "high": q[1], "peak_week": j + 1, "max_up_pct": m.max(), "max_down_pct": m.min(), "onset_week": int(on[0]) + 1 if len(on) else None, "normal_week": (nb + 1 if nb < N else None) if len(on) else None, "past_elastic_pct": None if dq is None else (np.expm1(ELA[item] * np.log1p(dq)) * 100), "same_sign_pct": float((np.sign(D[:, j]) == np.sign(m[j])).mean() * 100), **{k: float(np.nanmedian([b[k] for b in B])) if np.isfinite([b[k] for b in B]).sum() >= SEEDS // 2 else None for k in B[0]}, "causal": "확인 안 됨(조건부 계산)" if "환율" in name or "수입" in name or "사료" in name else "공급과 값의 관계는 과거 자료로 확인, 크기는 조건부" if dq is not None else "확인 안 됨(가정한 조건의 계산)"})
            paths += [{"item": item, "scenario": name, "week": w + 1, "mid": m[w], "low": np.expm1(np.quantile(D[:, w], 0.1)) * 100, "high": np.expm1(np.quantile(D[:, w], 0.9)) * 100} for w in range(N)]
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "scenario12.csv", index=False)
    pd.DataFrame(paths).to_csv(OUT / "scenario12_path.csv", index=False)
    print(r.drop(columns=["basis", "causal"]).round(1).to_string())
    past()


def past() -> None:
    """실제 사건 앞뒤의 가격: 사건 달 앞 석 달 평균 대비, 전년 같은 달들의 변화를 뺀 값."""
    s = pd.read_parquet(W / "r10start/baseline/series8.parquet", columns=["date", "x", "key"])
    ev = [("pork", "2010-11-29", "구제역(2010~2011)"), ("pork", "2019-09-17", "ASF 첫 발생"), ("pork", "2020-10-09", "ASF 재발생"), ("pork", "2025-12-06", "스페인산 수입 금지"), ("onion", "2012-06-15", "2012년 냉해(단수 -16%)"), ("onion", "2020-06-15", "2020년산 감소"), ("onion", "2019-06-15", "2019년산 과잉"), ("onion", "2021-04-15", "2021년산 증가"), ("beef", "2023-10-20", "럼피스킨 첫 발생")]
    rows = []
    for k, d, n in ev:
        x = s[s.key == k].set_index("date").x.sort_index()
        d = pd.Timestamp(d)
        if x.index[0] > d - pd.Timedelta(days=90):
            continue
        r = {"item": k, "event": n, "date": str(d.date())}
        for h in (1, 3, 6):
            mv = lambda t: x[t + pd.Timedelta(days=30 * (h - 1)) : t + pd.Timedelta(days=30 * h)].mean() - x[t - pd.Timedelta(days=60) : t - pd.Timedelta(days=1)].mean()
            nor = np.nanmean([mv(d - pd.DateOffset(years=j)) for j in (1, 2, 3)])
            r[f"m{h}_pct"] = float(np.expm1(mv(d)) * 100)
            r[f"m{h}_vs_normal_pct"] = float(np.expm1(mv(d) - nor) * 100)
        rows.append(r)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "scenario12_past.csv", index=False)
    print(r.round(1).to_string())


if __name__ == "__main__":
    main()
