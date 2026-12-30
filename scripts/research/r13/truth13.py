"""정답 창고. 회차가 배운 정의(targets13.basis)별로 가격 줄을 만들고, 목표 기간의 정답과 '못 매기는 까닭'을 돌려준다.

자료는 가진 것 가운데 가장 늦은 것을 이어 쓴다: 10차 저장소의 과거 원자료 -> 10차 저장소에 날마다 쌓인 줄 -> region_price, ekape_auction_recent.
같은 날의 값은 나중에 받은 것이 이긴다. 서로 다른 정의를 이어 붙이지 않는다(12차는 여기서 사과 12-29를 6,641원으로 만들었다).
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
for r in ("r2", "r8", "r12", "r9", "r10", "r11"):
    p = str(HERE.parent / r)
    if p not in sys.path:
        sys.path.append(p)
sys.path.append(str(HERE.parents[2] / "src"))
W = Path(os.environ.get("FARMPRICE_W", "/home/user/w"))
RAW = Path(os.environ.get("FARMPRICE_RAW", "/home/user/d/raw"))
HOME = Path(os.environ.get("FARMPRICE_HOME", W / "r10x/home"))
FOUR = {"onion": "onion", "garlic": "clove", "apple": "apple", "pear": "pear"}
OFFICIAL = {"apple": "apple_rep", "pear": "pear_rep", "bulb": "bulb_daeseo"}
LEAST = {"mean7": 3, "mean": 10, "month": 10}


def _need(days: int, month: bool) -> int:
    """평균에 필요한 조사일. 배울 때의 규칙(7일 3번, 30일 15번, 한 달 10번)과 같다."""
    return 10 if month else 3 if days <= 10 else 15


class Truth:
    def __init__(self, asof: str | pd.Timestamp | None = None):
        """asof: 이날까지 나온 자료만 쓴다(되짚기와 시험용)."""
        self.asof = pd.Timestamp(asof) if asof else None

    def _cut(self, x: pd.Series) -> pd.Series:
        return x if self.asof is None else x[x.index <= self.asof]

    @cached_property
    def kamis(self) -> pd.DataFrame:
        """aT 5개 도시 중도매 원자료(모든 품목). region_price의 네 품목이 더 늦으면 덧댄다."""
        import series8 as S
        import sources10 as X
        from store10 import Store

        d = S.load(HOME / "baseline/kamis")
        cols = ["sgg_cd", "item_nm", "vrty_nm", "grd_nm", "unit", "unit_sz", "date", "p"]
        parts = [d[cols]]
        if (HOME / "store.sqlite").exists():
            q = Store(HOME / "store.sqlite").read("kamis")
            if len(q):
                parts.append(X.kamis_frame(q)[cols])
        from farmprice.model.panel import load_raw

        for i in FOUR:
            if (RAW / "region_price" / i).exists():
                r = load_raw(RAW.parent, "region_price", i)
                r = r[(r.se_nm == "중도매") & r.sgg_cd.astype(str).isin(S.CITIES)]
                r = r.assign(sgg_cd=r.sgg_cd.astype(str), date=pd.to_datetime(r.exmn_ymd.astype(str)), p=pd.to_numeric(r.exmn_dd_avg_prc, errors="coerce") / pd.to_numeric(r.unit_sz, errors="coerce"))
                parts.append(r[(r.p > 0) & (r.date >= "2026-12-01")][cols])
        a = pd.concat(parts, ignore_index=True)
        a["unit_sz"] = pd.to_numeric(a.unit_sz, errors="coerce")
        return a.drop_duplicates(["sgg_cd", "item_nm", "vrty_nm", "grd_nm", "unit", "unit_sz", "date"], keep="last").reset_index(drop=True)

    @cached_property
    def arith(self) -> dict[str, pd.Series]:
        """산술 평균 정의의 로그 가격(63개 줄, 대표 줄 포함)."""
        import series8 as S

        k = self.kamis                          # 바꿔 끼우기 전에 읽어 둔다(안에서 S.load를 부른다)
        keep, S.load = S.load, lambda _: k
        try:
            s, _ = S.build(None)
        finally:
            S.load = keep
        return {k: self._cut(g.set_index("date").x.sort_index()) for k, g in s.groupby("key")}

    @cached_property
    def geo(self) -> dict[str, pd.Series]:
        """기하 평균 정의(2·3차). 원자료는 region_price 하나."""
        import daily as D2

        return {k: self._cut(D2.load(RAW.parent, i).price) for i, k in FOUR.items()}

    @cached_property
    def live(self) -> dict[str, pd.DataFrame]:
        """경락가: price(로그), heads. 거래가 평소의 20%도 안 되는 날은 뺀다(10차와 같은 규칙)."""
        from live12_model import wide

        s, out = pd.read_parquet(HOME / "baseline/live.parquet"), {}
        for i in ("beef", "pork"):
            g = s[s.key == i].set_index("date").sort_index()
            w = wide(RAW / "ekape_auction_recent" / i, i)[["price", "heads"]]
            new = w[(w.index > g.index[-1]) & (w.heads >= 0.2 * g.heads.tail(60).median())]
            both = pd.concat([g[["x", "heads"]].rename(columns={"x": "price"}), new])
            if (HOME / "store.sqlite").exists():
                from store10 import Store

                a = Store(HOME / "store.sqlite").read("auction")
                a = a[(a.series == i) & (a.extra >= 0.2 * g.heads.tail(60).median())]
                if len(a):
                    f = pd.DataFrame({"price": np.log(a.value.to_numpy(float)), "heads": a.extra.to_numpy(float)}, pd.to_datetime(a.day))
                    both = pd.concat([both[~both.index.isin(f.index)], f]).sort_index()
            both.index.name = "date"
            out[i] = both if self.asof is None else both[both.index <= self.asof]
        return out

    @cached_property
    def parts(self) -> dict[tuple[str, str], float]:
        from store10 import Store

        q = Store(HOME / "store.sqlite").read("parts")
        q = q if self.asof is None else q[pd.to_datetime(q.day) <= self.asof - pd.Timedelta(days=9)]
        return {(a, b): float(v) for a, b, v in zip(q.series, q.day, q.value)}

    @cached_property
    def cuts(self) -> dict[str, float]:
        return pd.read_csv(HOME / "baseline/spike_cut.csv").set_index("key").cut.to_dict()

    def series(self, basis: str, key: str) -> pd.Series | None:
        if basis == "geo5":
            return self.geo.get(key)
        if basis == "auction":
            return self.live[key].price
        if basis == "official":
            return self.arith.get(OFFICIAL.get(key, key))
        return self.arith.get(key)

    # ------------------------------------------------------------ 가격 정답

    def window(self, x: pd.Series | None, s, today: pd.Timestamp) -> tuple[float, str]:
        """(정답 원 가격, 까닭). s: targets13.Spec."""
        if x is None or x.empty:
            return np.nan, "정답 자료 없음"
        if s.kind in ("point", "direction", "jump"):
            q = x[s.end : s.end + pd.Timedelta(days=3)]
            if len(q):
                return float(np.exp(q.iloc[0])), ""
            late = min(x.index[-1], today) > s.end + pd.Timedelta(days=3)
            return np.nan, "목표일 사흘 안에 조사 없음" if late else "자료 대기"
        if x.index[-1] < s.end and not (x.index[-1] >= s.end - pd.Timedelta(days=4) and today > s.end + pd.Timedelta(days=3)):
            return np.nan, "자료 대기"                                   # 기간 끝이 연휴면 며칠 앞에서 끝나도 받는다
        q = x[s.start : s.end]
        need = _need((s.end - s.start).days + 1, s.kind == "month")
        return (float(np.exp(q).mean()), "") if len(q) >= need else (np.nan, "기간 안 조사일 부족")

    # ------------------------------------------------------------ 행동 정답

    @cached_property
    def garak(self) -> pd.DataFrame:
        """가락시장 하루 반입량(kg). 9차 표에 10차 이후 받은 날을 덧댄다."""
        import supply9 as G

        v = pd.read_parquet(W / "r9/volume9.parquet")[["key", "date", "kg"]]
        f = RAW / "r10_latest/garak.csv.gz"
        if f.exists():
            d = pd.read_csv(f)
            d["date"] = pd.to_datetime(d.date)
            d = d[d.date > v.date.max()]
            for k, (item, cond) in G.ITEMS.items():
                q = d[d["item"] == item]
                if cond:
                    hit = q.variety.astype(str).str.contains(cond.lstrip("~"))
                    q = q[~hit if cond[0] == "~" else hit]
                q = q.groupby("date").kg.sum().reset_index().assign(key=k)
                v = pd.concat([v, q[["key", "date", "kg"]]], ignore_index=True)
        return v if self.asof is None else v[v.date <= self.asof]

    def flow(self, actor: str, key: str, s) -> tuple[float, str]:
        """앞으로 h일의 영업일당 물량. behav12.table의 y와 같은 셈."""
        import behav12 as B

        if actor.startswith("농가"):
            q, sat = self.live[key].heads, False
        else:
            g = self.garak
            q, sat = g[g.key == key].set_index("date").kg.sort_index(), True
        end = q.index.max() if actor.startswith("농가") else self.garak.date.max()
        if len(q) == 0 or end < s.end:
            return np.nan, "자료 대기"
        n = B.cal(pd.date_range(s.start, s.end), sat).sum()
        v = q[s.start : s.end].sum()
        return (float(v / n), "") if n > 0 and v > 0 else (np.nan, "기간 안 거래 없음")

    @cached_property
    def retail(self) -> dict[str, pd.Series]:
        """소매가(그날 조사 매장들의 가운데 값, 로그). behav12.margin과 같은 재료."""
        import behav12 as B

        spec = [("onion", "245", None, "양파"), ("garlic", None, None, "깐마늘"), *[("pork", "4304", v, v) for v in ("삼겹살", "목심", "앞다리", "갈비")], *[("beef", "4301", v, f"한우 {v}") for v in ("등심", "양지", "안심", "설도")]]
        out, cache = {}, {}
        for it, cd, vr, name in spec:
            if it not in cache:
                cache[it] = B.lines(RAW / "retail_price" / it)
                extra = RAW / f"r10_latest/retail_{it}.jsonl"
                for f in (extra, Path(f"{extra}.gz")):
                    if f.exists():
                        with (gzip.open if f.suffix == ".gz" else open)(f, "rt") as h:
                            cache[it] = pd.concat([cache[it], pd.DataFrame([json.loads(z) for z in h])], ignore_index=True)
            d = cache[it]
            d = d[(d.se_nm == "소매") & (d.item_cd.astype(str) == cd if cd else d.item_nm.str.contains("깐마늘|마늘"))]
            d = d[d.vrty_nm.str.contains("깐마늘") & ~d.vrty_nm.str.contains("수입")] if it == "garlic" else d[d.vrty_nm.str.contains(vr)] if vr else d
            d = d[d.grd_nm.str.startswith("1등급")] if it == "beef" else d[d.grd_nm == "상품"] if it in ("onion", "garlic") else d
            col = "exmn_dd_cnvs_prc" if it in ("onion", "garlic") else "exmn_dd_prc"
            d = d.assign(v=pd.to_numeric(d[col], errors="coerce"), date=pd.to_datetime(d.exmn_ymd))
            d = d[d.v > 0].drop_duplicates(["date", "sgg_cd", "mrkt_cd", "vrty_cd", "grd_cd"], keep="last")
            out[name] = self._cut(np.log(d.v).groupby(d.date).median())
        return out

    def shop(self, name: str, s) -> tuple[float, str]:
        x = self.retail.get(name)
        if x is None or x.empty:
            return np.nan, "정답 자료 없음"
        if x.index[-1] < s.end:
            return np.nan, "자료 대기"
        q = np.exp(x.reindex(pd.date_range(x.index[0], s.end)).ffill(limit=10))[s.start : s.end]
        return (float(q.mean()), "") if q.notna().sum() >= 20 else (np.nan, "기간 안 조사일 부족")

    @cached_property
    def monthly_behavior(self) -> pd.DataFrame:
        import behav11 as H

        b = H.pork_base()
        b["use"] = b.kill * 0.0565 + b.imports - b.stock_dom.diff() - b.stock_imp.diff()
        return b[["kill", "imports", "stock_dom", "stock_imp", "use"]]

    def total(self, name: str, s) -> tuple[float, str]:
        v = self.monthly_behavior[name].get(s.end.to_period("M"), np.nan)
        return (float(v), "") if np.isfinite(v) else (np.nan, "자료 대기")
