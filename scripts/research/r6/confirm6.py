"""한우 거세 일별(2023~2025, 공식 정의)로 mtd_05와 adapt_smooth를 다시 본다. 규칙은 RESEARCH_PLAN_R6.md 덧붙임 3.

    python scripts/research/r6/confirm6.py --out out/r6b --before out/r6 [--ridge <3차 릿지 예측 livestock_formal.parquet>]

--out은 거세 일별을 넣어 굳힌 코드(frame6, adapt6, shock6, score6 --tag holdout)로 다시 만든 폴더, --before는 첫 새 구간 채점 폴더다(돼지 배관 확인용).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from holdout6 import GAP, METHODS, score
from judge6 import holm

PRIMARY = ["mtd_05", "adapt_smooth"]
SAME_DAY = [*PRIMARY, "ma7", "ma30", "reanchor"]


def sample(path: Path, item: str) -> pd.DataFrame:
    d = pd.read_parquet(path / "scored_holdout.parquet")
    return d[(d["item"] == item) & d.month.between(*GAP[item]) & d.actual.notna() & (d.seen.fillna(0) > 0) & (d.k == 1)].dropna(subset=["oper", *METHODS])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--ridge", type=Path)
    args = parser.parse_args()
    new, old = sample(args.out, "pork"), sample(args.before, "pork")
    gap = np.abs(new[["oper", *METHODS]].to_numpy() - old[["oper", *METHODS]].to_numpy()).max()
    print("돼지 배관 확인: 가장 큰 차이", gap)
    d = sample(args.out, "beef")
    if not (d.definition == "A").all():
        raise SystemExit("공식 정의가 아닌 줄이 섞였습니다.")
    sets = {"all": d, "early": d[d.s < 1 / 3], "middle": d[d.s.between(1 / 3, 2 / 3)], "late": d[d.s > 2 / 3], "day23": d[d.on == 23], "day28": d[d.on == 28]}
    t = pd.concat([score(g).assign(sample=n, against="oper") for n, g in sets.items()] + [score(d, "mtd_05").assign(sample="all", against="mtd_05").rename(columns={"oper": "base"})])
    t["base"] = t.base.fillna(t.pop("oper"))
    main_rows = (t["sample"] == "all") & (t.against == "oper") & t.method.isin(PRIMARY)
    t.loc[main_rows, "holm_p"] = t[main_rows].method.map(holm(t[main_rows].set_index("method").p.to_dict()))
    if args.ridge:
        r = pd.read_parquet(args.ridge)
        r = r[(r["item"] == "beef") & (r.target == "next_month")].assign(goal=lambda x: x.goal.astype(str)).rename(columns={"actual": "answer"})[["date", "goal", "answer", "ridge_heads"]]
        # 릿지는 거래일마다 하나씩이다. 같은 날 만든 줄만 견준다
        j = d[pd.to_datetime(d.date) == pd.to_datetime(d.origin)].merge(r, on=["date", "goal"])
        print("릿지 쪽 정답(일별 평균)과 공식 월 가격의 평균 차이", (j.actual - j.answer).abs().mean(), "공식 가격으로 채점한다")
        as_method = j.assign(before=j.adapt_smooth, adapt_smooth=j.ridge_heads)  # score는 정해진 이름만 재므로 자리를 빌린다
        rows = [score(as_method, col).query("method == 'adapt_smooth'").rename(columns={"oper": "base"}).assign(method="ridge_heads", sample="same_day", against=name)
                for name, col in {"oper": "oper", "mtd_05": "mtd_05", "adapt_smooth": "before", "ma7": "ma7", "ma30": "ma30"}.items()]
        t = pd.concat([t, score(j).query("method in @SAME_DAY").rename(columns={"oper": "base"}).assign(sample="same_day", against="oper"), *rows])
    t.to_csv(args.out / "beef_confirm.csv", index=False)
    print(t[(t["sample"].isin(["all", "same_day"])) | t.method.isin(PRIMARY)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
