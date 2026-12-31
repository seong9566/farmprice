"""글로벌 대시보드에 쓰는 나라별 생산·소비·수출입·값·수확철과 세계 지도 윤곽. -> atlas14.json

생산량, 소비, 수출입은 FAOSTAT(마지막 해 2023~2024), 값은 FAOSTAT 생산자 가격(달러/톤), 수확철은 우리가 모은 지수에서 값이 가장 싼 달로 본다.
나라끼리의 짝 무역 자료(UN Comtrade)는 접속이 막혀 쓰지 못했다. 나라별 총 수출입만 있다.
"""

import json
import zipfile

import numpy as np
import pandas as pd
from common14 import OUT, RAW14

ISO = {"KR": (410, "Republic of Korea", "대한민국"), "IN": (356, "India", "인도"), "MX": (484, "Mexico", "멕시코"), "LK": (144, "Sri Lanka", "스리랑카"), "US": (840, "United States of America", "미국"), "ES": (724, "Spain", "스페인"), "IT": (380, "Italy", "이탈리아"), "FR": (250, "France", "프랑스"), "NL": (528, "Netherlands (Kingdom of the)", "네덜란드"), "PL": (616, "Poland", "폴란드"), "RO": (642, "Romania", "루마니아"), "BE": (56, "Belgium", "벨기에"), "PT": (620, "Portugal", "포르투갈"), "EL": (300, "Greece", "그리스"), "DE": (276, "Germany", "독일"), "HU": (348, "Hungary", "헝가리"), "AT": (40, "Austria", "오스트리아"), "BG": (100, "Bulgaria", "불가리아"), "CY": (196, "Cyprus", "키프로스"), "CZ": (203, "Czechia", "체코"), "HR": (191, "Croatia", "크로아티아"), "DK": (208, "Denmark", "덴마크"), "SK": (703, "Slovakia", "슬로바키아"), "SI": (705, "Slovenia", "슬로베니아"), "LT": (440, "Lithuania", "리투아니아"), "LV": (428, "Latvia", "라트비아"), "IE": (372, "Ireland", "아일랜드"), "FI": (246, "Finland", "핀란드"), "SE": (752, "Sweden", "스웨덴"), "CN": (156, "China, mainland", "중국"), "JP": (392, "Japan", "일본"), "BR": (76, "Brazil", "브라질"), "ID": (360, "Indonesia", "인도네시아"), "VN": (704, "Viet Nam", "베트남"), "TH": (764, "Thailand", "태국"), "PH": (608, "Philippines", "필리핀"), "CA": (124, "Canada", "캐나다"), "AR": (32, "Argentina", "아르헨티나"), "CL": (152, "Chile", "칠레"), "AU": (36, "Australia", "호주"), "NZ": (554, "New Zealand", "뉴질랜드"), "TW": (158, "China, Taiwan Province of", "대만")}
CROP = {"onion": ("Onions and shallots, dry (excluding dehydrated)", "Onions", "양파"), "garlic": ("Green garlic", None, "마늘"), "apple": ("Apples", "Apples and products", "사과"), "pear": ("Pears", None, "배"), "potato": ("Potatoes", "Potatoes and products", "감자"), "beef": ("Meat of cattle with the bone, fresh or chilled", "Bovine Meat", "소고기"), "pork": ("Meat of pig with the bone, fresh or chilled", "Pigmeat", "돼지고기")}


def read(name: str, items: set, elements: set, cols=("Area", "Item", "Element", "Year", "Unit", "Value")) -> pd.DataFrame:
    area, out = {v[1] for v in ISO.values()}, []
    with zipfile.ZipFile(RAW14 / f"faostat/{name}.zip") as z:
        f = max(z.infolist(), key=lambda i: i.file_size)
        for q in pd.read_csv(z.open(f), encoding="utf-8", encoding_errors="replace", usecols=list(cols), chunksize=1_000_000, low_memory=False):
            out.append(q[q.Area.isin(area) & q["Item"].isin(items) & q.Element.isin(elements) & (q.Year >= 2000)])
    return pd.concat(out)


def shapes() -> dict:
    """TopoJSON(Natural Earth 1:110m, 공공 영역)을 등장방형 SVG 길로."""
    t = json.load(open(RAW14 / "world/package/countries-110m.json"))
    s, o = t["transform"]["scale"], t["transform"]["translate"]
    arcs = [np.cumsum(np.array(a), 0) * s + o for a in t["arcs"]]

    def ring(r):
        p = np.concatenate([(arcs[i] if i >= 0 else arcs[~i][::-1])[(1 if k else 0):] for k, i in enumerate(r)])
        x, y = (p[:, 0] + 180) / 360 * 1000, (84 - p[:, 1]) / 144 * 460
        cut = np.flatnonzero(np.abs(np.diff(x)) > 500)
        seg = np.split(np.c_[x, y], cut + 1)
        return "".join("M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in g) + "Z" for g in seg if len(g) > 2)
    out = {}
    for g in t["objects"]["countries"]["geometries"]:
        if g.get("id") == "010" or g["type"] not in ("Polygon", "MultiPolygon"):
            continue
        ps = [g["arcs"]] if g["type"] == "Polygon" else g["arcs"]
        out[str(int(g["id"])) if g.get("id") else g["properties"]["name"]] = "".join(ring(r) for p in ps for r in p)
    return out


def main() -> None:
    inv = {v[1]: k for k, v in ISO.items()}
    p = read("Production_Crops_Livestock", {v[0] for v in CROP.values()}, {"Production", "Area harvested", "Yield"})
    b = read("FoodBalanceSheets", {v[1] for v in CROP.values() if v[1]}, {"Production", "Import quantity", "Export quantity", "Food supply quantity (kg/capita/yr)", "Domestic supply quantity", "Stock Variation"})
    r = read("Prices", {v[0] for v in CROP.values()}, {"Producer Price (USD/tonne)"}, ("Area", "Item", "Element", "Year", "Months", "Unit", "Value"))
    r = r[r.Months == "Annual value"]
    c1, c2 = {v[0]: k for k, v in CROP.items()}, {v[1]: k for k, v in CROP.items() if v[1]}
    for q, m in ((p, c1), (b, c2), (r, c1)):
        q["c"], q["i"] = q.Area.map(inv), q["Item"].map(m)
    out = {"나라": {k: {"iso": v[0], "이름": v[2]} for k, v in ISO.items()}, "품목": {k: v[2] for k, v in CROP.items()}, "지도": shapes(), "생산": {}, "식품수지": {}, "값": {}, "싼달": {}}
    q = p[(p.Element == "Production") & (p.Unit == "t")]
    for (c, i), g in q.groupby(["c", "i"]):
        g = g.drop_duplicates("Year").sort_values("Year")
        out["생산"].setdefault(i, {})[c] = [[int(y), round(float(v))] for y, v in zip(g.Year, g.Value) if np.isfinite(v)]
    el = {"Import quantity": "수입", "Export quantity": "수출", "Food supply quantity (kg/capita/yr)": "한 사람 소비(kg)", "Domestic supply quantity": "국내 공급", "Production": "생산", "Stock Variation": "재고 변화"}
    for (c, i), g in b.groupby(["c", "i"]):
        g = g[g.Year == g.Year.max()].drop_duplicates("Element")
        out["식품수지"].setdefault(i, {})[c] = {"해": int(g.Year.iloc[0]), **{el[e]: round(float(v), 2) for e, v in zip(g.Element, g.Value) if np.isfinite(v)}}
    for (c, i), g in r.groupby(["c", "i"]):
        g = g.drop_duplicates("Year").sort_values("Year")
        out["값"].setdefault(i, {})[c] = [[int(y), round(float(v), 1)] for y, v in zip(g.Year, g.Value) if np.isfinite(v)]
    f = pd.read_parquet(OUT / "index14.parquet", columns=["country", "item", "t", "p"])
    from transfer14 import GROUP
    f["i"] = np.where(f.country == "KR", f["item"].map(GROUP), f["item"])
    f = f[f.i.isin(CROP) & ~((f.country == "KR") & f["item"].isin(["apple", "pear"]))]
    f["m"], f["yr"] = f.t % 48 // 4 + 1, f.t // 48
    m = f.groupby(["country", "i", "yr", "m"]).p.mean().unstack()
    m = m[m.notna().sum(axis=1) >= 10]
    m = m.sub(m.mean(axis=1), axis=0).groupby(level=[0, 1])
    for (c, i), g in m:
        if len(g) >= 5:
            s = g.mean()
            out["싼달"].setdefault(i, {})[c] = {"싼 달": int(s.idxmin()), "비싼 달": int(s.idxmax()), "계절": [round(float(np.expm1(x)) * 100, 1) if np.isfinite(x) else None for x in s], "해": len(g)}
    json.dump(out, open(OUT / "atlas14.json", "w"), ensure_ascii=False)
    for k in ("생산", "식품수지", "값", "싼달"):
        print(k, {i: len(v) for i, v in out[k].items()})
    print({i: {c: v["싼 달"] for c, v in x.items()} for i, x in out["싼달"].items()})


if __name__ == "__main__":
    main()
