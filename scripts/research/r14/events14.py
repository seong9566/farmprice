"""글로벌 시장 사건 DB. -> r14/events14.parquet(사건 x 품목), stations14.csv

두 갈래만 넣는다. ① 문서로 확인한 사건(docs14.csv, 앞선 연구의 events.csv, KAHIS 발생 기록) ② 관측소 기록에서 정해진 기준으로 뽑은 기상 사건
(그 달 평균 기온, 강수량, 봄 최저기온이 1981~2010년 같은 달 분포의 상하위 5%). 가격이 움직였다는 까닭만으로는 넣지 않는다.
사건일과 공개일을 따로 적는다. 기상은 그 달이 끝난 이틀 뒤, 문서는 발표일이 공개일이다. 반응은 공개일이 든 칸을 0으로 잡는다.
"""

import json

import numpy as np
import pandas as pd
from common14 import HERE, OUT, RAW14, W, tix
from table14 import H
from transfer14 import GROUP

ST = {"IN": ["IN012190100", "IN011170400", "IN005150100"], "IN_N": ["IN008010200"], "MX": ["MXM00076577", "MXM00076685", "MXM00076525"], "ES": ["SP000008280", "SPE00120242", "SPE00120332"], "NL": ["NLM00006260"], "IT": ["ITM00016148"], "FR": ["FRM00007222", "FR000007630"], "PL": ["PLM00012375"], "RO": ["ROE00100829"], "BE": ["BE000006447"], "PT": ["PO000008546"], "EL": ["GR000016648"], "DE": ["GMW00035032"], "KR": ["KS000047165", "KSM00047159", "KSM00047168", "KSM00047133", "KSM00047105", "KSM00047108", "KSM00047138"], "LK": ["CE000434730"]}
POME = {"apple", "pear", "peach", "plum", "cherry", "apricot", "kiwi", "grape"}
FARFROM = {"banana", "mango", "pineapple", "papaya"}                       # 관측소 지역에서 거의 기르지 않는 품목
INDOOR = {"beef", "pork", "mushroom", "strawberry"}


def station(s: str) -> pd.DataFrame:
    d = pd.read_csv(RAW14 / f"ghcn/{s}.csv", low_memory=False)
    d.columns = ["id", "d", "el", "v", "m", "q", "s", "o"][: d.shape[1]]
    d = d[d.q.isna() & d.el.isin(["TAVG", "TMAX", "TMIN", "PRCP"]) & (d.d >= 19750101)].drop_duplicates(["d", "el"])
    p = d.pivot(index="d", columns="el", values="v") / 10
    p.index = pd.to_datetime(p.index.astype(str))
    base = p["1981":"2010"]
    mid = (p.TMAX + p.TMIN) / 2
    t = p.TAVG if "TAVG" in p and base.TAVG.notna().sum() > 6000 else mid
    g = p.index.to_period("M")
    out = {}
    n = t.groupby(g).count()
    out["기온"] = t.groupby(g).mean().where(n >= 20)
    out["강수"] = p.PRCP.groupby(g).sum().where(p.PRCP.groupby(g).count() >= 24)
    spring = p.TMIN[(p.index.month == 4) | ((p.index.month == 3) & (p.index.day >= 20)) | ((p.index.month == 5) & (p.index.day <= 10))]
    sg = spring.index.to_period("M")
    out["봄 최저"] = spring.groupby(sg).min().where(spring.groupby(sg).count() >= 10)
    return pd.DataFrame(out)


def weather() -> pd.DataFrame:
    rows, stat = [], []
    for c, ss in ST.items():
        parts = [station(s) for s in ss]
        for s, p in zip(ss, parts):
            stat.append({"나라": c[:2], "관측소": s, **{k: f"{p[k]['1981':'2010'].notna().mean():.0%} / {p[k]['2011':].notna().mean():.0%}" for k in p}})
        rank = {}
        for k in ("기온", "강수", "봄 최저"):
            q = []
            for p in parts:
                v = p[k]
                b = v["1981":"2010"]
                r = pd.Series(np.nan, v.index)
                for m in range(1, 13):
                    h = np.sort(b[b.index.month == m].dropna().to_numpy())
                    i = v.index[(v.index.month == m) & v.notna()]
                    if len(h) >= 15:
                        r[i] = (np.searchsorted(h, v[i], side="left") + np.searchsorted(h, v[i], side="right")) / 2 / len(h)
                q.append(r)
            rank[k] = pd.concat(q, axis=1)
        for k, r in rank.items():
            n, lo, hi = r.notna().sum(axis=1), (r <= 0.05).sum(axis=1), (r >= 0.95).sum(axis=1)
            for m in r.index[(n > 0)]:
                if m.year < 1991:
                    continue
                need = max(1, np.ceil(n[m] / 2))
                for sign, cnt, name in ((-1, lo, {"기온": "저온", "강수": "가뭄", "봄 최저": "봄 서리"}[k]), (1, hi, {"기온": "고온", "강수": "큰비", "봄 최저": None}[k])):
                    if name and cnt[m] >= need:
                        if name == "봄 서리" and pd.concat([p["봄 최저"] for p in parts], axis=1).loc[m].min() > 0:
                            continue
                        rows.append({"나라": c[:2], "지역": c, "종류": name, "발생일": m.start_time.normalize(), "공개일": (m + 1).start_time.normalize() + pd.Timedelta(days=2), "크기": float((r.loc[m].mean())), "단위": "1981~2010년 같은 달 안의 자리", "출처": "NOAA GHCN-Daily", "믿음": "관측", "설명": f"{m} {name}, 관측소 {int(cnt[m])}/{int(n[m])}곳"})
    pd.DataFrame(stat).to_csv(OUT / "stations14.csv", index=False)
    d = pd.DataFrame(rows)
    # 한 나라에서 이어진 달의 같은 종류는 한 사건
    d["mm"] = d.발생일.dt.year * 12 + d.발생일.dt.month
    d = d.sort_values(["지역", "종류", "mm"])
    new = (d.groupby(["지역", "종류"]).mm.diff() != 1).cumsum()
    keep = d.groupby(new).agg(달수=("mm", "size"))
    d = d.groupby(new).first().join(keep)
    return d.drop(columns="mm").reset_index(drop=True)


def documents() -> pd.DataFrame:
    a = pd.read_csv(HERE / "docs14.csv", dtype=str)
    e = pd.read_csv(W / "base/events/events.csv", dtype=str)
    e = e[e.type.isin(["import_ban", "import_rule", "disease_FMD", "disease_ASF", "disease_LSD", "stock_purchase", "stock_release", "tariff_quota", "market_isolation"]) & (e.date.str.len() >= 7)]
    kind = {"import_ban": "수입 금지", "import_rule": "수입 재개", "disease_FMD": "구제역", "disease_ASF": "아프리카돼지열병", "disease_LSD": "럼피스킨", "stock_purchase": "정부 수매", "stock_release": "비축 방출", "tariff_quota": "할당관세", "market_isolation": "시장격리"}
    full = lambda s: pd.to_datetime(s.where(s.str.len() == 10, s + "-28"))
    b = pd.DataFrame({"나라": e.country, "지역": "", "종류": e.type.map(kind), "품목": e["item"], "발생일": full(e.date), "공개일": full(e.date), "끝": e.end_date, "크기": e.magnitude, "단위": e.unit, "출처": e.source_url, "믿음": np.where(e.verified == "Y", "문서 확인", "부분 확인"), "설명": e.note, "묶음": ""})
    b["나라"] = b.나라.where(~b.종류.isin(["수입 금지", "수입 재개"]), "KR")           # 한국의 조치는 한국 시장 사건
    k = pd.read_csv(W / "base/factors/disease.csv")
    k = k[k.factor.str.contains("발생 농장수") & (k.value > 0)]
    out = []
    for (i, f), g in k.groupby(["item", "factor"]):
        m = pd.PeriodIndex(g.month, freq="M")
        ix = m.year * 12 + m.month
        first = np.r_[True, np.diff(ix) > 6]                                    # 여섯 달 넘게 없다가 다시 난 달
        for x in g[first].itertuples():
            out.append({"나라": "KR", "지역": "", "종류": "아프리카돼지열병" if "ASF" in f else "구제역" if ("구제역" in f or "FMD" in f) else "럼피스킨" if ("럼피" in f or "LSD" in f) else "그 밖의 가축병", "품목": i, "발생일": pd.Period(x.month, "M").start_time, "공개일": pd.Timestamp(x.known), "크기": x.value, "단위": "농장(그 달)", "출처": x.source_url, "믿음": "공식 기록", "설명": f"{f} {x.month} 첫 발생 묶음", "묶음": ""})
    a["발생일"], a["공개일"] = pd.to_datetime(a.발생일), pd.to_datetime(a.공개일)
    d = pd.concat([a, b, pd.DataFrame(out)], ignore_index=True)
    d["품목"] = d.품목.str.split(";")
    d = d.explode("품목").sort_values("공개일")
    # 같은 나라, 종류, 품목이 45일 안에 겹치면 자세한 쪽(먼저 적은 문서)을 남긴다
    keep, seen = [], {}
    for i, x in enumerate(d.itertuples()):
        q = (x.나라, x.종류, x.품목)
        if q in seen and (x.공개일 - seen[q]).days < 45:
            continue
        seen[q] = x.공개일
        keep.append(i)
    return d.iloc[keep]


def reactions(d: pd.DataFrame) -> pd.DataFrame:
    """공개일이 든 칸 뒤의 가격 변화. 평소 계절 변화(지난 다섯 해 같은 때)를 뺀 값도 적는다."""
    f = pd.read_parquet(OUT / "table14.parquet")
    f["grp"] = np.where(f.country == "KR", f["item"].map(GROUP), f["item"])
    g = {k: v.set_index("t").sort_index() for k, v in f.groupby(["country", "item"])}
    lines = f.drop_duplicates(["country", "item"]).groupby(["country", "grp"])["item"].apply(list).to_dict()
    main = {"onion": "onion", "garlic": "clove", "apple": "apple_rep", "pear": "pear_rep", "citrus": "citrus_noji", "grape": "grape_shine"}
    rows = []
    for x in d.itertuples(index=False):
        r = x._asdict()
        L = lines.get((x.나라, x.품목), [])
        key = (x.나라, main.get(x.품목, L[0]) if x.나라 == "KR" and L else x.품목)
        t = int(tix([x.공개일])[0])
        r["t"] = t
        if key in g and t in g[key].index:
            q = g[key]
            v = q.loc[t]
            for h in (1, 3, 6, 12):
                r[f"변화{h}"], r[f"계절뺀{h}"] = v[f"y{h}"], v[f"y{h}"] - (v[f"U{h}"] if np.isfinite(v[f"U{h}"]) else 0)
            w = q.p.loc[t + 1: t + 48] - v.p
            if len(w) >= 24:
                r["한해최대오름"], r["한해최대내림"] = max(w.max(), 0), min(w.min(), 0)
                far = w.abs().idxmax()
                r["최대까지_칸"] = int(far - t)
                back = w.loc[far:][w.loc[far:].abs() < abs(w[far]) / 2]
                r["정상화_칸"] = int(back.index[0] - t) if len(back) else np.nan
            b = q.p.loc[t - 5: t - 1]
            r["공개전한달변화"] = v.p - b.iloc[0] if len(b) >= 4 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def supply(d: pd.DataFrame) -> pd.DataFrame:
    """그 나라 그 품목의 그해 생산량 변화(FAOSTAT). 이듬해 말에야 나오므로 '나중 정보'로만 둔다."""
    import io
    import zipfile
    area = {"IN": "India", "MX": "Mexico", "ES": "Spain", "IT": "Italy", "FR": "France", "NL": "Netherlands (Kingdom of the)", "PL": "Poland", "RO": "Romania", "BE": "Belgium", "PT": "Portugal", "EL": "Greece", "DE": "Germany", "KR": "Republic of Korea", "LK": "Sri Lanka", "CN": "China, mainland", "US": "United States of America"}
    item = {"onion": "Onions and shallots, dry (excluding dehydrated)", "garlic": "Green garlic", "apple": "Apples", "pear": "Pears", "potato": "Potatoes", "tomato": "Tomatoes", "cabbage": "Cabbages", "carrot": "Carrots and turnips", "cucumber": "Cucumbers and gherkins", "pork": "Meat of pig with the bone, fresh or chilled", "beef": "Meat of cattle with the bone, fresh or chilled", "peach": "Peaches and nectarines", "grape": "Grapes", "citrus": "Oranges", "watermelon": "Watermelons", "pepper": "Chillies and peppers, green (Capsicum spp. and Pimenta spp.)", "chilli": "Chillies and peppers, green (Capsicum spp. and Pimenta spp.)", "eggplant": "Eggplants (aubergines)", "strawberry": "Strawberries", "spinach": "Spinach", "lettuce": "Lettuce and chicory", "zucchini": "Pumpkins, squash and gourds"}
    with zipfile.ZipFile(RAW14 / "faostat/Production_Crops_Livestock.zip") as z:
        n = max((i for i in z.infolist() if i.filename.endswith((".csv", ".parquet"))), key=lambda i: i.file_size)
        q = pd.read_csv(io.BytesIO(z.read(n)), encoding="utf-8", encoding_errors="replace", low_memory=False, usecols=lambda c: c in ("Area", "Item", "Element", "Year", "Unit", "Value"))
    q = q[(q.Element == "Production") & (q.Unit == "t") & q.Area.isin(area.values()) & q["Item"].isin(item.values())]
    s = q.drop_duplicates(["Area", "Item", "Year"]).set_index(["Area", "Item", "Year"]).Value.astype(float).to_dict()
    y = d.발생일.dt.year
    out = []
    for c, i, yr in zip(d.나라, d.품목, y):
        a, b = s.get((area.get(c), item.get(i), yr)), s.get((area.get(c), item.get(i), yr - 1))
        out.append(np.log(a / b) if a and b else np.nan)
    d["생산량변화_나중"] = out
    return d


def errors(d: pd.DataFrame) -> pd.DataFrame:
    """한국 사건에 그때 모델들의 다음 달 예측과 오차를 붙인다(공개된 뒤 첫 23일 예측). 13차까지의 저장한 백테스트 예측을 읽기만 한다."""
    p = pd.read_parquet(W / "r13/final_NM.parquet", columns=["item", "goal", "now", "actual", "r9", "r12", "r13"])
    p["item"] = p["item"].astype(str).replace({"clove": "garlic"})
    k = d[(d.나라 == "KR") & d.품목.isin(["onion", "garlic", "apple", "pear", "beef", "pork"])].copy()
    pub = pd.to_datetime(k.공개일)
    k["goal"] = (pub.dt.to_period("M") + 1 + (pub.dt.day > 22).astype(int)).astype(str)
    k = k.merge(p.rename(columns={"item": "품목"}), on=["품목", "goal"], how="left")
    out = pd.DataFrame({"번호": k.번호, "예측한 달": k.goal, "실제 움직임(%)": np.expm1(k.actual - k.now) * 100})
    for c, n in (("r9", "9차"), ("r12", "12차"), ("r13", "13차")):
        out[f"{n} 예측(%)"], out[f"{n} 오차(%)"] = np.expm1(k[c] - k.now) * 100, np.abs(np.expm1(k[c] - k.actual)) * 100
    return d.merge(out, on="번호", how="left")


def main() -> None:
    f = pd.read_parquet(OUT / "table14.parquet", columns=["country", "item"]).drop_duplicates()
    f["grp"] = np.where(f.country == "KR", f["item"].map(GROUP), f["item"])
    grow = f[~f.grp.isin(INDOOR | FARFROM)].groupby("country").grp.apply(lambda s: sorted(set(s.dropna()))).to_dict()
    w = weather()
    w["품목"] = [([i for i in grow.get(c, []) if (i in POME if (k == "봄 서리" or a == "IN_N") else True)] if a != "IN_N" else ["apple"]) for c, a, k in zip(w.나라, w.지역, w.종류)]
    w = w.explode("품목").dropna(subset=["품목"])
    w["묶음"] = ""
    d = pd.concat([w, documents()], ignore_index=True)
    # 묶음 번호: 기상은 (대륙, 종류, 분기), 문서는 적힌 묶음이나 나라·종류·분기
    cont = {**{c: "유럽" for c in ("ES", "NL", "IT", "FR", "PL", "RO", "BE", "PT", "EL", "DE", "HU", "EU", "AT")}}
    d["묶음"] = [b if isinstance(b, str) and b else f"{cont.get(c, c)}_{k}_{t:%Y}{(t.month - 1) // 3 + 1}" for b, c, k, t in zip(d.묶음, d.나라, d.종류, d.공개일)]
    d["크기"] = d.크기.astype(str)
    d = supply(reactions(d))
    d.insert(0, "번호", [f"E{i:05d}" for i in range(len(d))])
    d = errors(d)
    d.to_parquet(OUT / "events14.parquet")
    print(len(d), d.묶음.nunique(), d.groupby(["종류"]).agg(줄=("번호", "size"), 묶음=("묶음", "nunique"), 나라=("나라", "nunique"), 반응=("계절뺀3", "count"), 셋달=("계절뺀3", "median")).round(3).to_string())
    print(json.dumps({"나라": d.나라.value_counts().to_dict()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
