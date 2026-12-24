"""축평원 일별 경락가의 빈 날을 찾아 하루 한도 안에서 이어 받는다(돼지 탕박, 한우 거세).

    python scripts/research/r6/fetch_ekape6.py --out new6/ekape --have data/raw/ekape_auction --have dl --limit 900
    python scripts/research/r6/fetch_ekape6.py --out new6/ekape --dry-run        # 남은 날만 센다. 열쇠가 없어도 된다

받은 날은 out/<품목>/<YYYYMMDD>.jsonl 하나씩 두고(휴장일은 빈 파일) 다시 묻지 않는다. 그래서 언제 끊겨도 같은 명령으로 이어진다.
요청 수는 out/usage.json에 날짜별로 적어 같은 날 여러 번 돌려도 --limit을 넘지 않는다. 오류 99(활용신청 안 됨), 22(하루 한도 초과)와
열쇠 오류에서는 바로 멈춘다. 열쇠는 환경변수 DATA_GO_KR_SERVICE_KEY이고 화면과 파일에 남기지 않는다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[3] / "src"))
from farmprice.collectors.base import data_go_kr_items  # noqa: E402
from farmprice.collectors.ekape import BASE  # noqa: E402
from farmprice.httpclient import ApiError, ClientError, Request, fetch_json  # noqa: E402

KEY = "DATA_GO_KR_SERVICE_KEY"
# 공식 월 가격과 같은 정의. 바꾸면 이미 받은 날과 섞이므로 고정한다
WANT = {"pork": ("auct/pigGrade", {"skinYn": "Y"}, {"skinNm": "탕박"}),
        "beef": ("auct/cattle", {"breedCd": "024001", "sexCd": "025003"}, {"judgeBreedNm": "한우", "judgeSexNm": "거세"})}
GAPS = {"pork": ("2022-07-20", "2025-02-28"), "beef": ("2023-01-01", "2025-12-31")}
SETTLE = 3  # 이만큼 지나지 않은 날의 빈 응답은 아직 안 올라온 것일 수 있어 휴장으로 적지 않는다
KST = timezone(timedelta(hours=9))


class Stop(RuntimeError):
    """더 부르면 안 되는 오류(신청 안 됨, 한도 초과, 열쇠 오류, 정의가 다른 응답)."""


def today() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(KST).date())


def right(record: dict, item: str) -> bool:
    return all(record.get(k) == v for k, v in WANT[item][2].items())


def received(out: Path, have: list[Path], item: str) -> set[str]:
    """이미 받은 날. 다른 정의('전체')로 받은 날은 세지 않는다."""
    days = {f.stem for f in (out / item).glob("*.jsonl")}
    for folder in have:
        for f in (folder / item).glob("*.jsonl"):
            for line in f.open(encoding="utf-8"):
                r = json.loads(line)
                if right(r, item):
                    days.add(r["auctYmd"])
    return days


def missing(out: Path, have: list[Path], item: str, first: str, last: str) -> list[str]:
    """빠진 평일, 최근부터."""
    end = min(pd.Timestamp(last), today() - pd.Timedelta(days=1))
    done = received(out, have, item)
    return [d for d in pd.bdate_range(first, end)[::-1].strftime("%Y%m%d") if d not in done]


class Budget:
    """날짜(한국 시각)별 요청 수. 부르기 전에 적으므로 도중에 죽어도 덜 세지 않는다."""

    def __init__(self, file: Path, limit: int):
        self.file, self.limit = file, limit
        self.used = json.loads(file.read_text()) if file.exists() else {}

    def take(self) -> bool:
        day = str(today().date())
        if self.used.get(day, 0) >= self.limit:
            return False
        self.used[day] = self.used.get(day, 0) + 1
        self.file.write_text(json.dumps(self.used))
        return True


def ask(item: str, day: str, key: str, budget: Budget, session=None, tries: int = 3, wait: float = 2.0) -> list[dict] | None:
    """하루치. 한도가 다하면 None. 연결 오류와 5xx만 다시 부르고 그것도 한도에 센다."""
    path, condition, _ = WANT[item]
    request = Request(f"{BASE}/{path}", {"serviceKey": key, "startYmd": day, "endYmd": day, **condition})
    for n in range(tries):
        if not budget.take():
            return None
        try:
            rows, _ = data_go_kr_items(fetch_json(request, session, retries=1, xml=True))
        except ClientError as e:
            raise Stop(str(e).replace(key, "***")) from None
        except ApiError as e:
            if n == tries - 1:
                raise ApiError(str(e).replace(key, "***")) from None  # 원인 예외에는 열쇠가 든 주소가 있어 끊는다
            time.sleep(wait * 2**n)
            continue
        except RuntimeError as e:  # resultCode 오류
            raise Stop(str(e).replace(key, "***")) from None
        if any(not right(r, item) for r in rows):
            raise Stop(f"{item} {day}: 요청한 정의(탕박/한우 거세)와 다른 응답")
        return [{"_source": "ekape_auction", "_item": item, "auctYmd": day, **r} for r in rows]
    return None


def save(out: Path, item: str, day: str, rows: list[dict]) -> bool:
    if not rows and pd.Timestamp(day) > today() - pd.Timedelta(days=SETTLE):
        return False
    file = out / item / f"{day}.jsonl"
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(".part")
    part.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    part.replace(file)
    return True


def run(out: Path, have: list[Path], items: list[str], key: str, limit: int, span=None, session=None, pause: float = 0.2, wait: float = 2.0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    budget, result, failed = Budget(out / "usage.json", limit), {"saved": 0, "failed": 0, "stopped": ""}, 0
    todo = [(d, i) for i in items for d in missing(out, have, i, *(span or GAPS[i]))]
    for day, item in sorted(todo, reverse=True):
        try:
            rows = ask(item, day, key, budget, session, wait=wait)
        except Stop as e:
            result["stopped"] = str(e)
            break
        except ApiError as e:
            result["failed"] += 1
            failed += 1
            print(e, file=sys.stderr)
            if failed >= 5:  # 서버가 멈춘 것으로 보고 한도를 아낀다. 빠진 날은 다음에 다시 찾는다
                result["stopped"] = "잇따라 5일 실패"
                break
            continue
        if rows is None:
            result["stopped"] = f"오늘 한도 {limit}회를 다 씀"
            break
        failed = 0
        result["saved"] += save(out, item, day, rows)
        time.sleep(pause)
    result["left"] = {i: len(missing(out, have, i, *(span or GAPS[i]))) for i in items}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--have", type=Path, action="append", default=[], help="이미 받은 자료 폴더(아래에 pork, beef)")
    parser.add_argument("--items", nargs="+", choices=list(WANT), default=list(WANT))
    parser.add_argument("--first", help="비우면 품목별 빈 구간")
    parser.add_argument("--last")
    parser.add_argument("--limit", type=int, default=900, help="하루 요청 수. 공개 화면의 자동 갱신이 같은 열쇠를 쓰므로 남겨 둔다")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if bool(args.first) != bool(args.last):
        parser.error("--first와 --last는 함께 적습니다")
    span = (args.first, args.last) if args.first else None
    if args.dry_run:
        for i in args.items:
            d = missing(args.out, args.have, i, *(span or GAPS[i]))
            print(i, len(d), "일 남음", *(d[-1:] + d[:1]))
        return
    key = os.environ.get(KEY)
    if not key:
        sys.exit(f"{KEY}가 없습니다")
    result = run(args.out, args.have, args.items, key, args.limit, span)
    print(json.dumps(result, ensure_ascii=False))
    sys.exit(bool(result["stopped"]) and "한도" not in result["stopped"])


if __name__ == "__main__":
    main()
