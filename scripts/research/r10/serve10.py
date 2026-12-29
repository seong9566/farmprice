"""채택 규칙(계획 문서): 10차 최종(final10)이 지금 운영 방식보다 나쁜 칸은 운영 방식을 그대로 쓴다. 채점 결과를 본 뒤 정해지는 표이므로 '사후 선택'이다.

    python scripts/research/r10/serve10.py --w <작업 폴더>    # 이 폴더의 keep10.csv(줄 × 대상 → ops 또는 now)와 이용자가 받는 값의 과거 오차 serve_mape.csv

운영 방식: 양파·깐마늘·사과·배·한우·돼지의 다음 달·3·6개월은 운영 화면의 예측(ops), 그 밖은 현재 가격 유지(now).
"""

import argparse
from pathlib import Path

import pandas as pd

from score10 import NAME

HERE = Path(__file__).parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    w = ap.parse_args().w / "r10"
    back = {v: k for k, v in NAME.items()}
    o, p = pd.read_csv(w / "head10_old.csv"), pd.read_csv(w / "head10_pool.csv")
    o = o[(o["view"] == "all") & o.target.isin(["NM", "M3", "M6"]) & (o["item"] != "bulb")].assign(key=lambda d: d["item"], base="ops", base_mape=lambda d: d.oper_mape)
    p = p[p["view"] == "all"].assign(base="now", base_mape=lambda d: d.now_mape)
    a = pd.concat([o, p])[["key", "target", "base", "base_mape", "final", "final_mape", "n", "blocks"]].drop_duplicates(["key", "target"])
    a["target_name"] = a.target.map(back)
    a["serve"] = a.base.where(a.final_mape > a.base_mape, a.final)
    a["serve_mape"] = a[["final_mape", "base_mape"]].min(axis=1)
    a[a.serve == a.base][["key", "target_name", "serve", "base_mape", "final_mape"]].round(3).to_csv(HERE / "keep10.csv", index=False)
    a.round(3).to_csv(w / "serve_mape.csv", index=False)
    print(len(a), "칸 가운데 운영 방식 유지", (a.serve == a.base).sum())
