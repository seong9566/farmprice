"""정산정보 중복 정제와 그 전후 비교. 계획은 RESEARCH_PLAN_R3.md의 R3-BASE.

    python scripts/research/r3/dataquality.py --settlement st_all --r2 data/processed/research-r2 --data-dir data --out data/processed/research-r3

2차의 읽기는 한 줄의 모든 값이 같을 때만 중복으로 봤다. 같은 날을 두 번 받은 파일은 줄 번호(ROW_NUM)가 달라 걸러지지 않았다.
여기서는 날짜가 여러 파일에 겹치면 그날 줄이 가장 많은 파일(같으면 이름이 뒤인 파일) 하나만 쓴다.
한 파일 안에서 금액과 물량이 같은 줄은 서로 다른 거래일 수 있어 지우지 않는다.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r2"))

USE = ("SALEDATE", "SMALLNAME", "DANQ", "SIZENAME", "LVNAME", "SANNAME", "TOTQTY", "TOTAMT")


def owners(folder: Path) -> tuple[dict[str, str], dict[str, int]]:
    """날짜마다 쓸 파일 하나, 그리고 버리는 파일별 줄 수."""
    count: dict[str, Counter] = {}
    for f in sorted(folder.glob("*.jsonl")):
        with f.open(encoding="utf-8") as lines:
            count[f.name] = Counter(json.loads(line)["SALEDATE"] for line in lines)
    own: dict[str, str] = {}
    for name, days in count.items():  # 이름순이라 줄 수가 같으면 뒤 파일이 이긴다
        for day, n in days.items():
            if day not in own or n >= count[own[day]][day]:
                own[day] = name
    dropped = {name: sum(n for day, n in days.items() if own[day] != name) for name, days in count.items()}
    return own, {k: v for k, v in dropped.items() if v}


def read(folder: Path) -> tuple[pd.DataFrame, dict]:
    """settlement_formal.read와 같은 표를 돌려주되 겹친 날짜를 한 번만 센다."""
    own, dropped = owners(folder)
    rows, n, same = [], 0, Counter()
    for f in sorted(folder.glob("*.jsonl")):
        with f.open(encoding="utf-8") as lines:
            for line in lines:
                r, n = json.loads(line), n + 1
                if own[r["SALEDATE"]] == f.name:
                    rows.append([r.get(c) for c in USE])
                    same[tuple(str(v) for k, v in r.items() if k != "ROW_NUM")] += 1
    d = pd.DataFrame(rows, columns=["date", "kind", "box", "size", "level", "origin", "kg", "amount"])
    for c in ("box", "kg", "amount"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["date"] = pd.to_datetime(d.date.astype(str))
    for c in ("kind", "size", "level", "origin"):
        d[c] = d[c].fillna("").astype(str).str.strip()
    bad = ~((d.kg > 0) & (d.amount > 0))
    good = d[~bad].assign(won=lambda x: x.amount / x.kg)
    middle = good.groupby("date").won.transform("median")
    ok = good.won.between(middle / 10, middle * 10)
    return good[ok], {"rows": n, "overlap_dropped": n - len(d), "overlap_files": dropped,
                      "same_values_kept": int(sum(v - 1 for v in same.values() if v > 1)),  # 줄 번호만 다른 줄: 지우지 않음
                      "nonpositive": int(bad.sum()), "odd_price": int((~ok).sum()), "days": int(d.date.nunique()),
                      "from": str(d.date.min().date()), "to": str(d.date.max().date())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settlement", type=Path, required=True, help="품목별 폴더(onion, garlic, apple, pear)에 jsonl을 모은 곳")
    parser.add_argument("--r2", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import settlement_formal as F

    work = args.out / "settlement_dedup"
    work.mkdir(parents=True, exist_ok=True)
    for name in ("short_term.parquet", "judge_A.csv"):
        shutil.copy(args.r2 / name, work / name)
    F.read = lambda folder: read(args.settlement / folder.name)  # 같은 채점 코드에 읽기만 바꿔 끼운다
    sys.argv = ["settlement_formal.py", "--data-dir", str(args.data_dir), "--out", str(work)]
    F.main()
    new, old = pd.read_csv(work / "settlement_formal.csv"), pd.read_csv(args.r2 / "settlement_formal.csv")
    key = ["item", "target", "candidate"]
    m = old.merge(new, on=key, suffixes=("_before", "_after"))
    cols = [*key, "decision_before", "decision_after", "confirm_before", "confirm_after", "relative_gain_before", "relative_gain_after"]
    m = m[cols].assign(mape_change=lambda x: x.confirm_after - x.confirm_before)
    m.round(5).to_csv(args.out / "settlement_dedup_compare.csv", index=False)
    quality = json.loads((work / "settlement_formal_quality.json").read_text(encoding="utf-8"))
    before = json.loads((args.r2 / "settlement_formal_quality.json").read_text(encoding="utf-8"))
    summary = {"rows_before_after": {k: [before[k]["rows"] - before[k]["exact_duplicates"], quality[k]["rows"] - quality[k]["overlap_dropped"]] for k in quality},
               "quality_after": quality, "candidates": len(m), "decision_changed": int((m.decision_before != m.decision_after).sum()),
               "decisions_after": m.decision_after.value_counts().to_dict(), "max_abs_mape_change_pp": float(m.mape_change.abs().max())}
    (args.out / "settlement_dedup_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
