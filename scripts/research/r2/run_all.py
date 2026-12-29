"""2차 연구를 처음부터 다시 돌리거나, 새 자료가 들어온 뒤 필요한 단계만 돌린다. 운영 코드와 화면은 건드리지 않는다.

    python scripts/research/r2/run_all.py --data-dir data --r1 data/processed/research-r1 --out data/processed/research-r2
    python scripts/research/r2/run_all.py ... --only livestock_formal record  # 자료가 늘어난 묶음만
    python scripts/research/r2/run_all.py ... --shadow                                      # 채점하고 새 예측을 남긴다

단계 하나가 실패하면 그 뒤를 돌리지 않는다. 예약 실행은 등록하지 않았다(사용자 승인 범위).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
CUT_SHADOW = Path("docs/research/round2/shadow/pork_cuts.jsonl")


def steps(a: argparse.Namespace) -> list[tuple[str, list]]:
    data, out, r1 = ["--data-dir", a.data_dir], ["--out", a.out], ["--r1", a.r1]
    crops = r1[1] / "crops_predictions.csv"
    monthly = a.out.parent / "research-r3" / "livestock_monthly_predictions.csv"  # 3차가 원점마다 다시 만든 운영 월 예측
    return [
        ("short_term", [*data, *out]), ("champion", [*data, *out]), ("krei_test", [*data, "--reports-csv", a.out / "krei_reports.csv", *out]),
        ("krei_december", ["--crops", crops, "--reports-csv", a.out / "krei_reports.csv", *out]),
        ("settlement", [*data, *out]), ("settlement_formal", [*data, *out]), ("livestock_daily", [*data, *out]),
        ("livestock_formal", [*data, "--monthly", monthly, "--items", "beef", "pork", *out]), ("direction", [*data, *out]), ("confidence_r1", [*r1, *out]),
        ("purchase", [*data, *out]), ("evaluate", [*r1, *out]), ("loop2", [*data, *r1, *out]),
        ("fetch_garak", ["--raw", a.data_dir / "raw/seoul_auction", *out]), ("auction_lead", [*data, *out]),
        ("frost_hourly", [*data, *out]), ("frost_orchard", [*data, *out]),
        ("import_cost", [*data, *r1, *out]), ("cut_lags", [*data, *r1, *out]),
        ("apple_grade", [*data, *out]), ("shock_relative", [*data, *out]), ("leak_check", [*data, *out]), ("record", out),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--r1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="돌릴 단계 이름")
    parser.add_argument("--shadow", action="store_true", help="연구 단계 대신 Shadow 채점과 새 예측만")
    args = parser.parse_args()
    todo = steps(args)
    if args.shadow:
        shared = ["--data-dir", args.data_dir, "--results", args.out]
        todo = [("shadow", ["verify", *shared]), ("shadow", ["score", *shared]), ("shadow", ["predict", *shared]), ("shadow", ["report", *shared]),
                ("cut_lags", ["--data-dir", args.data_dir, "--r1", args.r1, "--out", args.out, "--shadow", CUT_SHADOW])]
    elif args.only:
        if unknown := set(args.only) - {n for n, _ in todo}:
            parser.error(f"없는 단계: {', '.join(sorted(unknown))}")
        todo = [x for x in todo if x[0] in args.only]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    for name, options in todo:
        began = time.time()
        done = subprocess.run([sys.executable, HERE / f"{name}.py", *map(str, options)], env=env, capture_output=True, text=True)
        print(f"{name}: {'끝' if done.returncode == 0 else '실패'} ({time.time() - began:.0f}초)", flush=True)
        if done.returncode:
            sys.exit(done.stderr[-2000:])


if __name__ == "__main__":
    main()
