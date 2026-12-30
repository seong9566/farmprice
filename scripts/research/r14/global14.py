"""나라별 도매가를 같은 시간 눈금의 가격 지수로 만든다. -> r14/index14.parquet, coverage14.csv

같은 시장·같은 품종끼리 앞 칸과의 로그 변화를 내고, 양끝 10%를 뺀 평균을 이어 지수를 만든다(시장 구성이 바뀌어도 값이 튀지 않게).
값은 자기 통화의 로그. 나라끼리 수준을 견주지 않는다. n은 그 칸의 변화에 쓰인 시장·품종 수.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import polars as pl
from common14 import MEX, OUT, RAW14, USA, W, tix

INDIA = {"Onion": "onion", "Garlic": "garlic", "Apple": "apple", "Pear (Marasebu)": "pear", "Potato": "potato", "Tomato": "tomato", "Cabbage": "cabbage", "Cucumbar (Kheera)": "cucumber", "Carrot": "carrot", "Raddish": "radish", "Green Chilli": "chilli", "Capsicum": "pepper", "Ginger (Green)": "ginger", "Spinach": "spinach", "Brinjal": "eggplant", "Cauliflower": "cauliflower", "Bhindi (Ladies Finger)": "okra", "Bottle gourd": "gourd", "Bitter gourd": "bitter_gourd", "Pumpkin": "pumpkin", "Grapes": "grape", "Water Melon": "watermelon", "Orange": "citrus", "Lemon": "lemon", "Banana": "banana", "Pomegranate": "pomegranate", "Beetroot": "beet", "Onion Green": "green_onion", "Sweet Potato": "sweetpotato", "Papaya": "papaya", "Guava": "guava", "Coriander (Leaves)": "herb", "Peas Wet": "peas", "Mango": "mango", "Pineapple": "pineapple", "Rice": "rice"}
MEXICO = {"onion": "Cebolla (Bola|Bola grande|Morada)$", "green_onion": "Cebolla de rabo", "garlic": "Ajo ", "apple": "Manzana", "pear": "Pera (D|Bartlett|Mantequilla|Ángel|Bosco|Roja)", "potato": "Papa (Alpha|Galeana|San José|Marciana)", "tomato": "Tomate (Saladette|Bola)", "tomatillo": "Tomate Verde", "cabbage": "Col (mediana|grande)", "cucumber": "Pepino", "carrot": "Zanahoria", "radish": "Rábano", "chilli": "Chile (Jalapeño|Serrano|Poblano|Habanero|Caribe|Chilaca|de Árbol fresco)", "dried_chilli": "Chile (ancho|Guajillo|Pasilla|de Árbol seco|Puya seco)", "pepper": "Chile Pimiento", "spinach": "Espinaca", "eggplant": "Berenjena", "cauliflower": "Coliflor", "broccoli": "Brócoli", "lettuce": "Lechuga", "zucchini": "Calabacita", "pumpkin": "Calabaza de|Calabaza$", "grape": "Uva", "watermelon": "Sandía", "melon": "Mel[oó]n", "citrus": "Naranja|Mandarina", "grapefruit": "Toronja", "lemon": "Lim[oó]n", "banana": "Plátano", "strawberry": "Fresa", "peach": "Durazno", "beet": "Betabel", "sweetpotato": "Camote", "herb": "Cilantro", "peas": "Chícharo", "papaya": "Papaya", "guava": "Guayaba", "mango": "Mango", "pineapple": "Piña", "avocado": "Aguacate", "celery": "Apio", "beans": "Ejote", "corn": "Elote", "mushroom": "Champiñón", "kiwi": "Kiwi", "plum": "Ciruela", "jicama": "Jícama", "chayote": "Chayote", "nopal": "Nopal"}
LANKA = {"Big Onion": "onion", "Red Onion": "shallot", "Potato": "potato", "Tomato": "tomato", "Cabbage": "cabbage", "Cucumber": "cucumber", "Carrot": "carrot", "Raddish": "radish", "Green Chil": "chilli", "Capsicum": "pepper", "Brinjal": "eggplant", "Beet": "beet", "Leeks": "leek", "Pumpkin": "pumpkin", "Beans": "beans", "Bitter": "bitter_gourd", "Knol": "knolkhol", "Ladies": "okra", "Snake": "gourd", "Luffa": "luffa", "Manioc": "manioc", "Sweet": "sweetpotato", "Lime": "lemon", "Ash": "banana"}
EU = {"Onions": "onion", "Garlic": "garlic", "Apples": "apple", "Pears": "pear", "Tomatoes": "tomato", "Cucumbers": "cucumber", "Carrots": "carrot", "Cabbage": "cabbage", "Cauliflowers": "cauliflower", "Lettuces": "lettuce", "Peppers": "pepper", "Strawberries": "strawberry", "Courgettes": "zucchini", "Cultivated Mushrooms": "mushroom", "Egg Plants": "eggplant", "Leeks": "leek", "Oranges": "citrus", "Mandarins": "citrus", "Clementines": "citrus", "Satsumas": "citrus", "Lemons": "lemon", "Peaches": "peach", "Nectarines": "peach", "Table Grapes": "grape", "Plums": "plum", "Melons": "melon", "Water Melons": "watermelon", "Kiwis Hayward": "kiwi", "Cherries": "cherry", "Apricots": "apricot", "Beans": "beans", "Asparagus": "asparagus", "Avocados": "avocado", "Ware potatoes": "potato"}
MEAT = {"pork", "beef"}
STORE = {"onion", "garlic", "apple", "pear", "potato", "shallot", "ginger", "pumpkin", "sweetpotato", "rice", "dried_chilli"}


def chain(d: pl.DataFrame, least: int = 3) -> pd.DataFrame:
    """d: item, u(시장·품종), t, p(로그). 칸마다 가운데 값 -> 앞 칸(최대 4칸 전)과의 변화 -> 양끝 10%를 뺀 평균."""
    g = d.group_by("item", "u", "t").agg(pl.col("p").median()).sort("item", "u", "t")
    g = g.with_columns((pl.col("t") - pl.col("t").shift(1).over("item", "u")).alias("gap"), (pl.col("p") - pl.col("p").shift(1).over("item", "u")).alias("ch"))
    a = g.filter((pl.col("gap") == 1) & (pl.col("ch").abs() < 1.5))
    q = a.group_by("item", "t").agg(pl.col("ch").quantile(0.1).alias("lo"), pl.col("ch").quantile(0.9).alias("hi"), pl.len().alias("n"))
    m = a.join(q, on=["item", "t"]).filter((pl.col("ch") >= pl.col("lo")) & (pl.col("ch") <= pl.col("hi"))).group_by("item", "t").agg(pl.col("ch").mean(), pl.col("n").first())
    out = []
    for (item,), k in m.sort("t").group_by("item", maintain_order=True):
        k = k.to_pandas().set_index("t").sort_index()
        k = k[k.n >= least]
        if len(k) < 100:
            continue
        full = k.reindex(range(k.index[0], k.index[-1] + 1))
        run = full.ch.isna()                                              # 두 달 넘게 끊기면 거기서 새 토막
        blk = (run.groupby((~run).cumsum()).transform("sum") > 8) & run
        x = full.ch.fillna(0).cumsum().where(~run)
        out.append(pd.DataFrame({"item": item, "t": full.index, "p": x.to_numpy(), "n": full.n.to_numpy(), "seg": blk.astype(int).diff().eq(1).cumsum().to_numpy()}))
    return pd.concat(out).dropna(subset=["p"])


def levels(d: pd.DataFrame) -> pd.DataFrame:
    """나라 대표값이 하나로 나오는 자료(한국, 유럽 축산): 칸 평균 그대로."""
    return d.groupby(["item", "t"]).agg(p=("p", "mean"), n=("p", "size")).reset_index().assign(seg=0)


def india() -> pd.DataFrame:
    q = pl.scan_parquet(str(RAW14 / "india/*.parquet")).filter(pl.col("Commodity").cast(pl.String).is_in(list(INDIA)) & (pl.col("Modal_Price") > 1))
    d = q.select(pl.col("Commodity").cast(pl.String).replace(INDIA).alias("item"), pl.concat_str([pl.col("Market").cast(pl.String), pl.col("Variety").cast(pl.String)], separator="|").alias("u"), pl.col("Arrival_Date").cast(pl.String).str.slice(0, 10).str.to_date().alias("d"), pl.col("Modal_Price").log().alias("p")).collect()
    return chain(tt(d), 8)


def tt(d: pl.DataFrame) -> pl.DataFrame:
    day = pl.col("d").dt.day()
    q = pl.when(day <= 7).then(0).when(day <= 15).then(1).when(day <= 22).then(2).otherwise(3)
    return d.with_columns((pl.col("d").dt.year() * 48 + (pl.col("d").dt.month().cast(pl.Int32) - 1) * 4 + q).cast(pl.Int64).alias("t"))


def mexico() -> pd.DataFrame:
    q = pl.scan_parquet(str(MEX / "frutas_hortalizas/*.parquet")).filter(pl.col("precio_frec") > 0)
    names = q.select("producto").unique().collect()["producto"].to_list()
    m = {n: k for k, r in MEXICO.items() for n in names if re.match(r, n)}
    d = q.filter(pl.col("producto").is_in(list(m))).select(pl.col("producto").replace(m).alias("item"), pl.concat_str(["destino", "producto", pl.col("calidad").fill_null("")], separator="|").alias("u"), pl.col("fecha").cast(pl.String).str.slice(0, 10).str.to_date().alias("d"), pl.col("precio_frec").log().alias("p")).collect()
    return chain(tt(d), 4)


def lanka() -> pd.DataFrame:
    d = pd.read_parquet(RAW14 / "srilanka/prices.parquet")
    d["k"] = [next((v for k, v in LANKA.items() if str(i).startswith(k)), None) for i in d["item"]]
    d = d[d.k.notna() & (d.price_avg > 0)]
    q = pl.DataFrame({"item": d.k.astype(str).to_numpy(), "u": (d.market.astype(str) + "|" + d["item"].astype(str)).to_numpy(), "t": tix(d.date), "p": np.log(d.price_avg.to_numpy(float))})
    return chain(q, 2)


def usa() -> pd.DataFrame:
    d = pd.read_csv(USA / "data/processed/spreads_weekly.csv", low_memory=False)
    m = {"onions": "onion", "apples": "apple", "potatoes": "potato", "carrots": "carrot", "tomatoes": "tomato", "cucumbers": "cucumber", "peppers": "pepper", "cabbage": "cabbage", "broccoli": "broccoli", "oranges": "citrus", "grapes": "grape", "lettuce-iceberg": "lettuce", "lettuce-romaine": "lettuce", "strawberries": "strawberry"}
    d = d[(d.market == "All terminals") & (d.terminal > 0)].assign(k=lambda x: x.series.map(m)).dropna(subset=["k"])
    u = d[["variety", "package", "origin", "grade", "organic"]].fillna("").astype(str).agg("|".join, axis=1)
    return chain(pl.DataFrame({"item": d.k.to_numpy(), "u": u.to_numpy(), "t": tix(pd.to_datetime(d.week) + pd.Timedelta(days=6)), "p": np.log(d.terminal.to_numpy(float))}), 3)


def eu_plants() -> dict[str, pd.DataFrame]:
    d = pd.read_parquet(RAW14 / "eu_fv_all.parquet")
    d = d[(d.periodType == "Week") & (d.p > 0) & d.productStage.isin(["Ex-packaging station price", "Farmgate price"])]
    d["item"] = d.variety.str.split(" - ").str[0].map(EU)
    d = d.dropna(subset=["item"])
    out = {}
    for c, g in d.groupby("memberStateCode"):
        u = g.variety + "|" + g.productStage + "|" + g.market.fillna("")
        try:
            out[c] = chain(pl.DataFrame({"item": g["item"].to_numpy(), "u": u.to_numpy(), "t": tix(g.end), "p": np.log(g.p.to_numpy(float))}), 1)
        except ValueError:                                                 # 이어지는 줄이 없는 나라
            continue
    return out


def eu_meat() -> dict[str, pd.DataFrame]:
    out: dict[str, list] = {}
    for f in sorted((RAW14 / "eu_meat").glob("*.json")):
        d = pd.DataFrame(json.load(open(f)))
        k = "pork" if "pig" in f.name else "beef"
        d["p"] = pd.to_numeric(d.price.str.replace("€", "").str.replace(",", ""), errors="coerce")
        d = d[d.p > 0]
        d = d[d.pigClass.eq("E")] if k == "pork" else d[d.category.isin(["Young bulls", "Steers", "Heifers"])]
        for c, g in d.groupby("memberStateCode"):
            out.setdefault(c, []).append(pd.DataFrame({"item": k, "u": (g.category + g.productCode if k == "beef" else k), "t": tix(pd.to_datetime(g.endDate, format="%d/%m/%Y")), "p": np.log(g.p)}))
    res = {}
    for c, v in out.items():
        q = pd.concat(v).drop_duplicates()
        a = [levels(q[q["item"] == "pork"])] if (q["item"] == "pork").any() else []
        b = q[q["item"] == "beef"]
        if len(b) > 300:
            a.append(chain(pl.from_pandas(b.astype({"u": str}).reset_index(drop=True)), 1))
        res[c] = pd.concat(a)
    return res


def korea() -> pd.DataFrame:
    s = pd.read_parquet(W / "r13/series13.parquet")
    return levels(pd.DataFrame({"item": s.key.astype(str), "t": tix(s.date), "p": s.x}))


def main() -> None:
    parts = {"KR": korea(), "IN": india(), "MX": mexico(), "LK": lanka(), "US": usa()}
    for src in (eu_plants(), eu_meat()):
        for c, q in src.items():
            parts[c] = pd.concat([parts[c], q]) if c in parts else q
    d = pd.concat([q.assign(country=c) for c, q in parts.items() if c not in ("EU",)], ignore_index=True)
    d = d[["country", "item", "t", "p", "n", "seg"]].drop_duplicates(["country", "item", "t"]).sort_values(["country", "item", "t"])
    d.to_parquet(OUT / "index14.parquet")
    v = d.groupby(["country", "item"]).agg(칸=("t", "size"), 처음=("t", "min"), 끝=("t", "max"), 시장품종=("n", "median")).reset_index()
    v["처음"], v["끝"] = v.처음.floordiv(48), v.끝.floordiv(48)
    v.to_csv(OUT / "coverage14.csv", index=False)
    print(v.groupby("country").agg(품목=("item", "nunique"), 칸=("칸", "sum"), a=("처음", "min"), b=("끝", "max")).to_string())


if __name__ == "__main__":
    main()
