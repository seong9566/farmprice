"""농업관측 월보(엽근채소·과채·양념채소·과일·감자)의 출하량 전망과 가격 전망을 숫자로 뽑는다.

    python scripts/research/r9/krei9.py --work <krei·txt 가 있는 폴더> --out krei9.csv

한 줄 = 발표일 × 품목 × 목표 달. 발표 시각은 목록의 등록 시각(isrt_DT)이고, 쓸 수 있는 날은 그 다음 날부터로 본다.
    ship   출하량 전년 대비 증감률(%),  ship_n  평년 대비 증감률(%)
    fc     그달 도매가격 전망(원, 월보의 단위),  prev  직전 달 실제 가격(원, 같은 단위),  ly  전년 같은 달 가격(원)
원문은 재게시하지 않는다. 숫자마다 뽑은 문장(evidence)은 확인용이며 저장소와 묶음에 넣지 않는다.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

KINDS = {"08": "엽근채소", "31": "과채", "36": "양념채소", "13": "과일", "21": "감자"}
# 품목 이름(월보 표기) → 우리 이름. 앞에 있는 것이 먼저 맞는다
NAMES = {
    "08": [("양배추", "yangbaechu"), ("당근", "carrot"), ("배추", "baechu"), ("무", "radish")],
    "31": [("원형방울토마토", "cherry_round"), ("원형 방울토마토", "cherry_round"), ("대추형방울토마토", "cherry"), ("대추형 방울토마토", "cherry"), ("방울토마토", "cherry"), ("일반토마토", "tomato"), ("일반 토마토", "tomato"), ("토마토", "tomato"),
           ("딸기", "strawberry"), ("수박", "watermelon"), ("참외", "chamoe"), ("청양계풋고추", "pepper_cheongyang"), ("청양계 풋고추", "pepper_cheongyang"), ("오이맛고추", "pepper_oimat"),
           ("일반풋고추", "pepper_green"), ("일반 풋고추", "pepper_green"), ("녹광", "pepper_green"), ("파프리카", "paprika"), ("애호박", "aehobak"), ("쥬키니", "zucchini"), ("주키니", "zucchini"),
           ("백다다기", "cucumber_dadagi"), ("취청", "cucumber_chwi"), ("가시오이", "cucumber_gasi")],
    "36": [("대파", "daepa"), ("쪽파", "jjokpa"), ("양파", "onion"), ("마늘", "clove"), ("건고추", "dry_pepper")],
    "13": [("사과", "apple"), ("감귤", "citrus"), ("포도", "grape"), ("복숭아", "peach"), ("단감", "persimmon"), ("배", "pear")],
    "21": [("감자", "potato")],
}
NUM = r"(\d{1,3}(?:\.\d+)?)\s*%"
UP, DOWN = r"증가|많|늘|상승|높", r"감소|(?<!면)적|줄|하락|낮"


def clean(t: str) -> str:
    t = re.sub(r"[\u200b\u200c\ufeff\x01-\x08■●•ㆍ·◆▶]+", " ", t.replace("�", " ").replace("∼", "~").replace("～", "~").replace("〜", "~").replace("\xa0", " "))
    return re.sub(r"[ \t]+", " ", t)


def mentions(line: str, kind: str) -> list[str]:
    s, out = line, []
    for word, key in NAMES[kind]:
        if word == "무":
            hit = re.search(r"(?:^|[\s(])(?:일반|봄|여름|가을|겨울|월동|고랭지|노지|시설)?무(?=[\s은는이가의,)]|$)", s)
        elif word == "배":
            hit = re.search(r"(?:^|[\s(])배(?=[\s은는이가의,)]|$)|신고", s)
        else:
            hit = word in s
        if hit:
            out.append(key)
            s = s.replace(word, " ")
    return out


def sections(doc: Path, kind: str, mark: str | None) -> list[tuple[str, str]]:
    """(품목, 글) 쪽 단위. 목차 정보가 있으면 그것을, 없으면 그 쪽에 가장 많이 나온 품목을 쓴다."""
    pages = [clean(p.read_text(encoding="utf8")) for p in sorted(doc.glob("[0-9]*.txt"))]
    if kind == "21":
        return [("potato", p) for p in pages]
    starts = {}
    for part in (mark or "").split("|"):
        if "^" in part:
            name, n = part.rsplit("^", 1)
            who = mentions(name, kind)
            starts[int(n)] = who[0] if who else None
    out, cur = [], None
    for i, p in enumerate(pages, 1):
        if starts:
            cur = starts.get(i, cur)
        else:
            c: dict[str, int] = {}
            for line in p.split("\n"):
                for k in mentions(line, kind):
                    c[k] = c.get(k, 0) + 1
            if c:
                top = max(c, key=c.get)
                if c[top] >= 3:
                    cur = top
        if cur:
            out.append((cur, p))
    return out


def signed(num: str, word: str) -> float:
    return float(num) * (-1 if re.search(DOWN, word) else 1)


def ship_of(line: str) -> tuple[float | None, float | None]:
    """'전년 및 평년 대비 각각 14.3%, 3.0% 증가' '전년 대비 7.3% 증가, 평년 대비 5.6% 감소' '전년보다 2% 감소 전망' '전년 수준'"""
    both = re.search(rf"전년\s*(?:및|과|,)\s*평년\s*(?:대비|보다)\s*(?:각각)?\s*{NUM}\s*,?\s*{NUM}[^\d%]{{0,8}}({UP}|{DOWN})", line)
    if both:
        return signed(both[1], both[3]), signed(both[2], both[3])
    y = n = None
    for who, get in (("전년|작년", "y"), ("평년", "n")):
        m = re.search(rf"(?:{who})\s*(?:동기|동월)?\s*(?:대비|보다)\s*(?:약)?\s*{NUM}[^\d%]{{0,14}}?({UP}|{DOWN})", line)
        v = None
        if m:
            v = signed(m[1], m[2])
        elif (m := re.search(rf"(?:{who})\s*(?:대비|보다)\s*{NUM}\s*,\s*평년\s*(?:대비|보다)\s*{NUM}[^\d%]{{0,8}}({UP}|{DOWN})", line)):
            v = signed(m[1], m[3])
        elif re.search(rf"(?:{who})\s*(?:과|와)?\s*(?:수준|비슷)", line):
            v = 0.0
        if get == "y":
            y = v
        else:
            n = v
    return y, n


def won(s: str) -> float | None:
    s = s.replace(" ", "").replace(",", "")
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)만)?(?:(\d)천)?(\d+)?", s)
    if not m or not any(m.groups()):
        return None
    return float(m[1] or 0) * 1e4 + float(m[2] or 0) * 1e3 + float(m[3] or 0)


PRICE = r"(\d+(?:\.\d+)?만\s?(?:\d천)?\s?(?:\d{1,3}(?:,\d{3})?)?|\d천\s?\d{0,3}|\d{1,3}[,.]\d{3}|\d{3,5})"


def price_of(line: str) -> tuple[float | None, float | None]:
    """(값, 전년 값). 범위는 가운데."""
    x = re.sub(r"(\d)\.(\d{3})(?!\d)", r"\1,\2", line)
    m = re.search(rf"{PRICE}\s*(?:원)?\s*(?:~|-)\s*{PRICE}\s*원", x) or re.search(rf"{PRICE}\s*원", x)
    if not m:
        return None, None
    v = [won(g) for g in m.groups() if g]
    v = [a for a in v if a and a >= 200]
    if not v or max(v) > 3 * min(v):
        return None, None
    rest = x[m.end():]
    ly = re.search(rf"(?:전년|작년)\s*(?:동월)?\s*(?:은|:)?\s*{PRICE}\s*원", rest)
    return sum(v) / len(v), (won(ly[1]) if ly else None)


def parse(doc: Path, kind: str, mark: str | None, day: str) -> list[dict]:
    issue = pd.Period(f"{day[:4]}-{day[4:6]}", "M")
    if int(day[6:8]) >= 18:  # 월말에 나온 호는 다음 달 호
        issue += 1
    got: dict[tuple, dict] = {}

    def put(item, month: int, field: str, value: float, text: str):
        goal = min((issue + j for j in range(-2, 11)), key=lambda p: (p.month != month, abs((p - issue).n)))
        slot = got.setdefault((item, goal), {})
        slot.setdefault(field, value)
        slot.setdefault(field + "_text", text.strip()[:160])

    for item, page in sections(doc, kind, mark):
        lines = [x for x in page.split("\n") if x.strip()]
        for i, line in enumerate(lines):
            who = mentions(line, kind)
            it = who[0] if who else item
            near = line if len(line) > 60 else line + " " + (lines[i + 1] if i + 1 < len(lines) else "")
            for m in re.finditer(r"(?<![\d~])(1[0-2]|[1-9])\s*월\s*(?:[가-힣]{0,12}\s*)?(?:출하량|반입량|출하면적)", line):
                if re.search(r"생산량|재배면적", line[max(0, m.start() - 14):m.start()]):
                    continue
                part = near[m.end():m.end() + 90]
                nxt = re.search(r"(?<![\d~])(?:1[0-2]|[1-9])\s*월", part)
                part = part[:nxt.start()] if nxt else part
                y, n = ship_of(part)
                f = "area" if "출하면적" in m[0] else "ship"
                if y is not None and abs(y) <= 90:
                    put(it, int(m[1]), f, y, line)
                if n is not None and abs(n) <= 90 and f == "ship":
                    put(it, int(m[1]), "ship_n", n, line)
            if "가격" in line and re.search(r"원", near) and not re.search(r"수입|포전|산지|판매가능|소매|중품|순별|가공", line):
                m = re.search(r"(?<![\d~])(1[0-2]|[1-9])\s*월", line)
                mon = int(m[1]) if m else None
                v, ly = price_of(near[near.find("가격"):])
                if v is None:
                    continue
                if mon is None:  # '도매가격(상품/가락시장) : 15,000원/5kg 내외 (전년 16,900원)' 은 앞 줄들의 제목에서 달을 찾는다
                    for back in range(1, 4):
                        prior = lines[i - back] if i >= back else ""
                        h = re.search(r"(?<![\d~])(1[0-2]|[1-9])\s*월\s*(?:평균)?\s*(?:도매)?\s*가격", prior)
                        if h:
                            mon = int(h[1])
                            break
                if mon is None:
                    mon = issue.month if re.search(r"내외|전망|~", near) else None
                if mon is None:
                    continue
                put(it, mon, "price", v, line)
                if ly:
                    put(it, mon, "ly", ly, line)
    rows = []
    for (item, goal), g in got.items():
        prev = got.get((item, issue - 1), {}).get("price")
        rows.append({"item": item, "issue": str(issue), "goal": str(goal), "k": (goal - issue).n, "ship": g.get("ship"), "ship_n": g.get("ship_n"), "area": g.get("area"), "price": g.get("price"), "ly": g.get("ly"),
                     "prev": prev, "ship_text": g.get("ship_text"), "price_text": g.get("price_text")})
    return rows


def run(work: Path) -> pd.DataFrame:
    rows = []
    for a in json.loads((work / "krei/index.json").read_text(encoding="utf8")):
        kind, day = a["item_CD"][-2:], a["pub_YYYYMMDD"]
        doc = work / "txt" / kind / f"{day}_{a['org_ID']}"
        if kind not in KINDS or not (doc / "done").exists() or "속보" in (a["orgtext_TITLE"] or ""):
            continue
        pub = pd.to_datetime(a["isrt_DT"][:8]) if a["isrt_DT"] else pd.to_datetime(day)
        pub = max(pub, pd.to_datetime(day)) if (pub - pd.to_datetime(day)).days < 40 else pd.to_datetime(day)
        for r in parse(doc, kind, a["book_MARK"], day):
            rows.append({"kind": kind, "pub": pub, "source": (doc / "done").read_text(), **r})
    return pd.DataFrame(rows).sort_values(["item", "pub", "goal"]).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = run(a.work)
    d.to_csv(a.out, index=False)
    q = d[d.k.isin([0, 1])]
    print(d.shape, d.pub.min(), d.pub.max())
    print(q.groupby(["kind", "item", "k"])[["ship", "ship_n", "area", "price", "ly", "prev"]].count().to_string())
    print(d.groupby(["kind", d.pub.dt.year]).pub.nunique().unstack().to_string())
