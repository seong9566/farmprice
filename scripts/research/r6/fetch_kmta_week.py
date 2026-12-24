"""한국육류유통수출협회 '주간판매동향' 붙임 PDF에서 돼지 탕박(제주 제외)과 한우 도매시장 일별 경락가를 읽는다.

    python scripts/research/r6/fetch_kmta_week.py get 2022-07-01 2026-01-31 --out new6/kmta_week
    python scripts/research/r6/fetch_kmta_week.py read --out new6/kmta_week      # daily.csv

협회 일별 조회 화면은 2022-07-20부터 비었지만 주간 시황 PDF 3절에는 거래일마다 가격과 두수가 있다. 로그인 없이 누구나 보는 글이고
robots.txt도 막지 않는다. 재배포 조건은 확인하지 않았으므로 원값은 저장소와 외부 묶음에 넣지 않는다. 받은 글과 파일은 다시 받지 않는다.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

SITE = "https://www.kmta.or.kr"
LIST = "/kr/info/week.php"
WAIT = 1.0
DAY = re.compile(r"(\d{1,2})월\s*(\d{1,2})일")


def post(path: str, **data) -> bytes:
    body = urllib.parse.urlencode({"mode": "weekselltrend", "list_url": LIST, **data}).encode()
    with urllib.request.urlopen(SITE + path, data=body, timeout=60) as r:
        raw = r.read()
    time.sleep(WAIT)
    return raw


def text_of(raw: bytes) -> str:
    return raw.decode("utf-8" if b"utf-8" in raw[:3000].lower() else "cp949", "replace")


def posts(text: str) -> list[tuple[str, str]]:
    """목록 한 쪽의 (글 번호, 올린 날)."""
    return re.findall(r"fnBbsEdit\('(\d+)'\).*?<td class=\"\">(\d{4}-\d\d-\d\d)</td>", text, flags=re.S)


def get(out: Path, first: str, last: str) -> None:
    index_file = out / "posts.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else {}
    for page in range(1, 60):
        found = posts(text_of(post(LIST, typ="list", page=page)))
        for number, day in found:
            index.setdefault(number, {"posted": day})
        if not found or found[-1][1] < first:
            break
    todo = [n for n, p in index.items() if first <= p["posted"] <= last and "file" not in p]
    for number in sorted(todo, key=lambda n: index[n]["posted"], reverse=True):
        names = re.findall(r"comFileDown\('([^']+)',\s*'([^']+)'\)", text_of(post(f"{LIST}/{number}", typ="view", number=number, page=1)))
        names = [n for n in names if n[0].lower().endswith((".pdf", ".hwp"))]
        index[number]["file"] = names[0][0] if names else None
        if names:
            (out / names[0][0]).write_bytes(post("/module/include/filedownload.php", filename=names[0][0], filereal=names[0][1], number=number))
        index_file.write_text(json.dumps(index, ensure_ascii=False))
    print(len(todo), "건 받음")


def numbers(line: str) -> list[tuple[int, float]]:
    """(칸 위치, 값). 위치는 오른쪽 끝이다."""
    return [(m.end(), float(m[0].replace(",", ""))) for m in re.finditer(r"(?<![\d.])\d[\d,]*(?:\.\d+)?(?![\d.%])", line)]


def parse(text: str, posted: str) -> list[dict]:
    """머리줄의 날짜 여섯(지난주 마지막 날 포함)에 가까운 칸을 붙인다. 휴장일은 칸이 비어 위치로 맞춘다."""
    lines = text.splitlines()
    head = next((i for i, s in enumerate(lines) if len(DAY.findall(s)) >= 3 and "평균" in s), None)
    if head is None:
        return []
    ends = [m.end() for m in DAY.finditer(lines[head])]
    cut = lines[head].find("한주평균") - 1
    cut = cut if cut > 0 else lines[head].find("평균") - 3
    at = pd.Timestamp(posted)
    days = []
    for m, d in DAY.findall(lines[head]):
        day = pd.Timestamp(year=at.year, month=int(m), day=int(d))
        days.append(day - pd.DateOffset(years=1) if day > at + pd.Timedelta(days=3) else day)

    def row(line: str) -> dict:
        got = {}
        for pos, v in numbers(line):
            if pos <= cut + 2:
                k = min(range(len(ends)), key=lambda i: abs(ends[i] - pos))
                if abs(ends[k] - pos) <= 6:
                    got[days[k]] = v
        return got

    body, rows = lines[head + 1:head + 50], []
    where = lambda pat, start=0: next((i for i in range(start, len(body)) if re.search(pat, body[i])), None)  # noqa: E731
    seen = {"pork_all": (where(r"가격\(원\)"), r"두수\(두\)")}
    second = where(r"가격\(원\)", seen["pork_all"][0] + 1) if seen["pork_all"][0] is not None else None
    seen["pork"] = (second, r"두수\(두\)")
    seen["beef"] = (where(r"전국\s*가격"), r"전국\s*두수")
    after = where(r"전국\s*가격")
    kind = "거세" if after is not None and any("거세" in s for s in body[max(0, after - 1):after + 6]) else "전체"
    for name, (i, count) in seen.items():
        if i is None:
            continue
        j = where(count, i)
        price, heads = row(body[i]), row(body[j]) if j is not None else {}
        rows += [{"item": name, "date": d, "price": p, "heads": heads.get(d), "definition": kind if name == "beef" else "탕박", "posted": posted} for d, p in price.items()]
    return rows


def read(out: Path) -> pd.DataFrame:
    rows, bad = [], []
    for number, p in json.loads((out / "posts.json").read_text()).items():
        if p.get("file", "") and p["file"].lower().endswith(".pdf"):
            text = subprocess.run(["pdftotext", "-layout", out / p["file"], "-"], capture_output=True, text=True).stdout
            got = parse(text, p["posted"])
            rows += got
            if not got:
                bad.append((number, p["posted"]))
    # 같은 날이 두 호에 나오면(지난주 마지막 날) 나중 호의 값을 쓴다
    d = pd.DataFrame(rows).sort_values(["item", "date", "posted"])
    d["revised"] = d.groupby(["item", "date"]).price.transform("nunique") > 1
    d = d.drop_duplicates(["item", "date"], keep="last")
    d.to_csv(out / "daily.csv", index=False)
    print(d.groupby(["item", "definition"]).date.agg(["min", "max", "size"]), "읽지 못한 호", bad, "호마다 값이 다른 날", int(d.revised.sum()))
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["get", "read"])
    parser.add_argument("first", nargs="?")
    parser.add_argument("last", nargs="?")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    get(args.out, args.first, args.last) if args.step == "get" else read(args.out)


if __name__ == "__main__":
    main()
