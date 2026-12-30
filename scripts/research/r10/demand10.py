"""10차 수요 자료: 정육 판매량·패널 구매·음식점/소매 지수를 월별로 모으고, 가격 모델이 남긴 오차를 설명하는지 시험한다.

    python scripts/research/r10/demand10.py --ek <저장한 다봄 화면 폴더> --ecos ecos.csv --w <작업 폴더>    # demand10.csv, demand_value.csv, demand_fc.csv

관측값: 판매량(대형마트·체인슈퍼·조합마트, 표본이라 전체 수요가 아님. 2023-01부터 조합마트가 더해져 끊김), 한 번에 사는 양(패널), 음식점·대형마트 불변지수(통계청, 한국은행 ECOS).
공개 지연: 판매·패널 한 달 반(달이 끝나고 45일 뒤부터 안다고 봄), 지수 두 달, 심리지수는 그달 말.
쇠고기 판매 화면은 저장했지만 숫자가 돼지고기와 모두 같았다(화면 주소만 다르고 돼지고기 값이 나옴). 그래서 쇠고기 판매량은 쓰지 않는다.
판매량은 그때의 가격에 대한 반응이기도 하므로 '가격과 따로 움직이는 수요'라고 부르지 않는다. 시험은 '그날까지 공개된 값이 다음 달 가격 오차를 줄이나'만 본다.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r7")]
from score7 import block_ci, block_p

LAG = {"sales_kg": 45, "sales_won_kg": 45, "panel_kg": 45, "panel_won": 45, "food_service": 62, "mart": 62, "food_retail": 62, "csi": 0}  # 달이 끝난 뒤 며칠부터 아는가


def sales(folder: Path, sp: str, code: str) -> pd.DataFrame:
    rows = []
    for f in sorted(folder.glob(f"{sp}_{code}_*.html")):
        t = re.sub(r"(?s)<script.*?</script>|<style.*?</style>", "", f.read_text(errors="ignore"))
        t = re.sub(r"[\s|]+", "|", re.sub(r"<[^>]+>", "|", t))
        year = int(f.stem[-4:])
        got = [re.search(rf"\|{k}\|구분\|(?:\d\d월\|)+합계\|\d\d년\|([\d,|.\-]+)", t) for k in ("판매액", "판매량")]
        if not all(got):
            continue
        won, kg = ([float(v.replace(",", "")) if re.search(r"\d", v) else np.nan for v in g.group(1).split("|") if v][:12] for g in got)
        n = min(len(won), len(kg), 12)
        rows += [{"month": f"{year}-{m + 1:02d}", "won": won[m], "kg": kg[m]} for m in range(n)]
    d = pd.DataFrame(rows)
    return d[(d.kg > 0) & (d.won > 0)].drop_duplicates("month") if len(d) else d


def panel(f: Path) -> pd.DataFrame:
    """소비자 패널의 주별 한 번 구매 중량(g)과 금액(원)."""
    got = re.findall(r'Time:\s*"(\d\d)년\s*(\d+)주차"\s*,\s*dispStYmd\s*:\s*"(\d\d)/\d\d~[^"]*"\s*,\s*s2:\s*([\d.]+)\s*,\s*s1:\s*([\d.]+)', f.read_text(errors="ignore"))
    d = pd.DataFrame(got, columns=["yy", "week", "mm", "kg", "won"]).drop_duplicates(["yy", "week"]).astype(float)
    d["month"] = [f"{2000 + int(y) - (w < 5 and m == 12):d}-{int(m):02d}" for y, w, m in zip(d.yy, d.week, d.mm)]
    return d.groupby("month")[["kg", "won"]].mean()


def monthly(ek: Path, ecos: Path) -> pd.DataFrame:
    out = []
    add = lambda sp, name, s: out.append(pd.DataFrame({"species": sp, "name": name, "month": s.index, "value": s.to_numpy(float)}))
    for sp, kind, code in (("pork", "pig", "4304"), ("pork_import", "pig", "4402")):
        s = sales(ek / "s", kind, code)
        if len(s):
            s = s.set_index("month")
            add(sp, "sales_kg", s.kg)
            add(sp, "sales_won_kg", s.won * 1000 / s.kg)
    for sp, kind in (("beef", "cow"), ("pork", "pig")):
        p = panel(ek / f"pn/{kind}.html")
        if len(p):
            add(sp, "panel_kg", p.kg)
            add(sp, "panel_won", p.won)
    e = pd.read_csv(ecos, dtype={"TIME": str})
    e = e[e.ITEM_NAME2.isin(["불변지수", "전체"])]
    for name, src in (("food_service", "food_service"), ("mart", "retail_food"), ("food_retail", "retail_vol"), ("csi", "csi")):
        q = e[e.series == src].drop_duplicates("TIME")
        s = pd.Series(pd.to_numeric(q.DATA_VALUE).to_numpy(), index=q.TIME.str[:4] + "-" + q.TIME.str[4:])
        add("all", name, s)
    return pd.concat(out, ignore_index=True)


def known(d: pd.DataFrame, sp: str, name: str, day: pd.DatetimeIndex) -> np.ndarray:
    """그날 아는 마지막 달까지 석 달의 전년 대비 로그 변화(심리지수는 100에서의 차이)."""
    s = d[(d.name == name) & d.species.isin([sp, "all"])]
    v = pd.Series(s.value.to_numpy(), index=pd.PeriodIndex(s.month, freq="M")).sort_index()
    v = v.reindex(pd.period_range(v.index[0], v.index[-1], freq="M"))
    y = (v - 100) / 100 if name == "csi" else np.log(v / v.shift(12).to_numpy())
    if name.startswith("sales"):
        y[(y.index >= "2023-01") & (y.index <= "2023-12")] = np.nan  # 조합마트가 더해진 해의 전년 대비는 뜻이 없다
    y = y.rolling(3, min_periods=2).mean()
    last = (day - pd.Timedelta(days=LAG[name])).to_period("M") - 1
    return y.reindex(last).to_numpy()


def value(d: pd.DataFrame, w: Path) -> pd.DataFrame:
    """한 자료씩: 다음 달·석 달 뒤 오차(정답 - g10)를 그 자료의 전년 대비로 설명한다. 달마다 그때까지 정답이 나온 줄로 배운다. 채점 2022-01~."""
    rows = []
    for t, h in (("d30", 1), ("m1", 1), ("m3", 3)):
        e = pd.read_parquet(w / f"r10/walk/{t}.parquet", columns=["key", "date", "y", "known", "lgb", "lgbr", "rid", "krid"])
        g = pd.read_parquet(w / f"r10/grp/{t}.parquet", columns=["key", "date", "grp"])
        e = e.merge(g, on=["key", "date"])
        e["p"] = (e[["lgb", "lgbr", "rid", "krid"]].mean(axis=1) + e.grp) / 2
        for key in ("beef", "pork"):
            q = e[(e.key == key) & (e.date >= "2016-01-01")].dropna(subset=["p"]).sort_values("date")
            q = q[q.date == q.groupby(q.date.dt.to_period("W")).date.transform("max")].reset_index(drop=True)
            for name in LAG:
                src = d[(d.name == name) & d.species.isin([key, "all"])]
                if src.empty:
                    continue
                x = known(d, key, name, pd.DatetimeIndex(q.date))
                ok = np.isfinite(x)
                add = np.zeros(len(q))
                months = q.date.dt.to_period("M")
                for m in sorted(months[months >= "2022-01"].unique()):
                    tr = (q.known < m.start_time) & ok & q.y.notna()
                    te = (months == m) & ok
                    if tr.sum() < 60 or not te.any():
                        continue
                    sd = np.nanstd(x[tr]) or 1
                    add[te] = Ridge(alpha=20).fit((x[tr] / sd)[:, None], (q.y - q.p)[tr].clip(-0.3, 0.3)).predict((x[te] / sd)[:, None])
                z = q[(q.date >= "2022-01-01") & q.y.notna() & (add != 0)]
                if len(z) < 60:
                    rows.append({"key": key, "target": t, "source": name, "n": len(z), "note": "겹치는 기간이 짧아 판정 못 함"})
                    continue
                a = add[z.index]
                e0, e1 = np.abs(np.expm1(z.p - z.y)) * 100, np.abs(np.expm1(z.p + a - z.y)) * 100
                b = (z.date.dt.to_period("M") + h).astype(str).to_numpy()
                lo, hi = block_ci(b, (e1 - e0).to_numpy())
                rows.append({"key": key, "target": t, "source": name, "n": len(z), "without": e0.mean(), "with": e1.mean(), "diff_pp": (e1 - e0).mean(), "ci_low": lo, "ci_high": hi, "p": block_p(b, (e1 - e0).to_numpy())})
    return pd.DataFrame(rows)


def forecast(d: pd.DataFrame) -> pd.DataFrame:
    """수요 자체를 앞서 맞히기: 1·3달 뒤 값. 작년 같은 달, 작년 × 최근 석 달 전년비, 마지막 값."""
    rows = []
    for (sp, name), g in d.groupby(["species", "name"]):
        v = pd.Series(np.log(g.value.to_numpy()), index=pd.PeriodIndex(g.month, freq="M")).sort_index()
        v = v.reindex(pd.period_range(v.index[0], v.index[-1], freq="M"))
        lag = int(np.ceil(LAG[name] / 30))
        yo = v - v.shift(12)
        if name.startswith("sales"):
            yo[(yo.index >= "2023-01") & (yo.index <= "2023-12")] = np.nan
        for h in (1, 3):
            k = h + lag
            f = pd.DataFrame({"y": v, "last": v.shift(k), "same_ly": v.shift(12), "ly_x_recent": v.shift(12) + yo.shift(k).rolling(3, min_periods=2).mean()})
            f = f[f.index >= "2022-01"]
            if name.startswith("sales"):
                f = f[f.index >= "2024-01"]
            f = f.dropna()
            if len(f) >= 12:
                rows.append({"species": sp, "name": name, "months_ahead": h, "n": len(f), **{c: (np.abs(np.expm1(f[c] - f.y)) * 100).mean() for c in ("last", "same_ly", "ly_x_recent")}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ek", type=Path, required=True)
    ap.add_argument("--ecos", type=Path, required=True)
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--check", action="store_true", help="자료 범위만 본다(대표 기간 채점 안 함)")
    a = ap.parse_args()
    d = monthly(a.ek, a.ecos)
    d.to_csv(a.w / "r10/demand10.csv", index=False)
    print(d.groupby(["species", "name"]).month.agg(["min", "max", "size"]).to_string())
    if not a.check:
        v, f = value(d, a.w), forecast(d)
        v.round(4).to_csv(a.w / "r10/demand_value.csv", index=False)
        f.round(3).to_csv(a.w / "r10/demand_fc.csv", index=False)
        print(v.round(3).to_string(), f.round(2).to_string(), sep="\n")
