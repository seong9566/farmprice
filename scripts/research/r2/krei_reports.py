"""농업관측센터 월보(과일, 양념채소)에서 발표 당시의 가격 전망, 재고량, 출하량 전망, 저온 피해를 뽑는다.

    python scripts/research/r2/krei_reports.py --reports reports --out data/processed/research-r2/krei_reports.csv

reports/{veg,fruit}/{발표일}.pdf가 있어야 한다(fetch_krei.py). 글자가 그림으로 든 PDF는 reports/ocr/의 문자 인식 결과를 쓴다.
한 줄 = 발표일 × 품목. 숫자마다 뽑은 문장(evidence)과 쪽 번호를 남겨 사람이 원문과 견줄 수 있다.
"""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

KIND = {"onion": "veg", "garlic": "veg", "apple": "fruit", "pear": "fruit"}
OTHERS = {"veg": ("양파", "마늘", "건고추", "대파", "풋고추", "배추"),
          "fruit": ("사과", "배", "감귤", "포도", "복숭아", "단감", "감귤", "바나나")}
NAME = {"onion": "양파", "garlic": "마늘", "apple": "사과", "pear": "배"}
VARIETY = {"onion": "양파", "garlic": "깐마늘", "apple": "후지", "pear": "신고"}
RANGE = {"onion": (200, 5000), "garlic": (1500, 12000), "apple": (900, 12000), "pear": (700, 9000)}  # 원/kg
NUMBER = r"\d[\d,]*(?:\.\d+)?만(?:\d천)?(?:\d,?\d{2})?|\d천(?:\d{3})?|\d{1,3},\d{3}|\d{3,5}"
UP, DOWN = r"많|증가|늘|높|상승", r"적|감소|줄|낮|하락|부족"
LAST = r"(?:전년|작년|지난해|20\d\d년)"


# 다른 이야기로 넘어가는 곳. 여기서부터의 증감률은 재고량·출하량의 것이 아니다
STOCK_STOP = r"입고량(?::|은)|출고량은|생산전망|재배면적|재배동향|생산량(?:은|도)?(?:전년|작년)|도매가격|격동향|공급량"
SHIP_STOP = r"노지온주|까지|착과|생산량(?:은|도)?(?:전년|작년)|단감|포도|성수기|전체출하량"


def squeeze(text: str) -> str:
    text = re.sub(r"[\s\u200b\u200c\ufeff\x01-\x1f▶■•●█◆❖ˍ▒┃]+", "", text)
    text = text.replace("∼", "~").replace("～", "~").replace("ŭ", "~").replace("〜", "~")
    # 문자 인식이 '1,250원'을 '1[250원'으로 읽는 일이 잦다
    text = re.sub(r"(?<!\d)1?1[\[\]](\d{3}원)", r"1,\1", text)
    return re.sub(r"(?<!\d)(\d{2})[/.](\d{3}원)", r"\1,\2", text)


def won(s: str) -> float:
    """'3만8천' '38,000' '2만1,000' '1만8,500' → 원."""
    m = re.fullmatch(r"(?:([\d.]+)만)?(?:(\d)천)?([\d,]*)", s)
    if not m:
        raise ValueError(s)
    return float(m[1] or 0) * 1e4 + float(m[2] or 0) * 1e3 + float((m[3] or "0").replace(",", "") or 0)


def pages_of(reports: Path, kind: str, day: str) -> list[str]:
    import pymupdf

    with pymupdf.open(reports / kind / f"{day}.pdf") as doc:
        text = [squeeze(p.get_text()) for p in doc]
    if sum(map(len, text)) < 1500:
        text = []
        for n in range(1, 13):
            f = reports / "ocr" / f"{kind}_{day}_{n}.txt"
            text.append(squeeze(f.read_text(encoding="utf-8")) if f.exists() else "")
    return text


def item_pages(pages: list[str], item: str) -> list[tuple[int, str]]:
    """그 품목 이야기가 가장 많은 쪽. '배'는 '대비', '배추'와 섞이지 않게 신고·배 가격으로 센다."""
    words = OTHERS[KIND[item]]

    def count(t: str, w: str) -> int:
        return len(re.findall(r"신고|원황|배(?:가격|출하|생산|도매|재배|월별|저장)", t)) if w == "배" else t.count(w)

    out = []
    for n, t in enumerate(pages, 1):
        mine = count(t, NAME[item])
        if mine >= 3 and mine >= max(count(t, w) for w in words):
            out.append((n, t))
    return out


def price_outlook(pages: list[tuple[int, str]], item: str, month: int, year: int) -> dict:
    """그달 도매가 전망의 낮은 값과 높은 값(원/kg)."""
    found = []
    for n, t in pages:
        for m in re.finditer(rf"(?<![\d,.])({NUMBER})(?:원)?(?:/kg)?(?:~({NUMBER}))?(원)?(?:/?(\d+)(?:kg|㎏))?", t):
            # 연도, 물량, 비율, 달러는 가격이 아니다
            if re.match(r"[년월일톤%개ha,.\d]|여?톤|달러|만톤|천톤|농가", t[m.end():]) or not re.search(r"원|/kg", t[m.start():m.end() + 6]):
                continue
            before, after = t[max(0, m.start() - 170):m.start()], t[m.end():m.end() + 45]
            if not re.search(r"내외|전망|수준|/1[05]kg|/kg|\(상품\)", t[m.start():m.end()] + after):
                continue
            here = before[-110:]
            if not re.search(rf"{VARIETY[item]}|도매가격", here) or not re.search(r"도매가격|가격은|가격\(|상자에|전망", here):
                continue
            if re.search(r"수입가능|출하가능|수입단가|산지가격|톤$|상순|재배|중국|감모", before[-45:]):
                continue
            # 비교하려고 괄호에 적은 지난 가격은 건너뛴다
            if t[m.end():m.end() + 1] == ")" and before[-14:].count("(") > before[-14:].count(")"):
                continue
            box = re.search(r"(1[05]|20)(?:kg|㎏)", t[m.start():m.end() + 8]) or None
            if box is None:
                near = re.findall(r"(?:상품)?(1[05]|20)(?:kg|㎏)", before[-90:])
                box = near[-1] if near else None
            else:
                box = box[1]
            try:
                low = won(m[1])
                high = won(m[2]) if m[2] else low
            except ValueError:
                continue
            if high < low and "만" in (m[1] or ""):
                high += float(re.match(r"[\d.]+", m[1])[0]) // 1 * 1e4
            size = float(box) if box else 1.0
            if size == 1 and low >= 12000 and item in ("apple", "pear"):
                size = 10.0 if item == "apple" and year >= 2015 else 15.0  # 문자 인식이 상자 무게를 깨뜨린 때
            low, high = low / size, high / size
            lo, hi = RANGE[item]
            if not (lo <= low <= high <= hi and high <= 1.4 * low):
                continue
            score = (3 * bool(re.search(r"전망된다|으로전망|전망", after)) + 2 * bool(re.search("내외|수준", after[:6]))
                     + 3 * bool(re.search(rf"(?<!\d){month}월[^월]{{0,60}}$", before)) + 2 * bool(m[2])
                     + 2 * bool(re.search(VARIETY[item], here)) - 4 * bool(re.search(r"이었다|였다|형성", after[:30]))
                     - 3 * bool(re.search(r"전년\($|평년\($|전월\($", before[-6:])) + 2 * ("가격전망" in t))
            found.append((score, -n, low, high, n, t[max(0, m.start() - 70):m.end() + 14]))
    if not found:
        return {}
    s, _, low, high, n, text = max(found)
    return {"price_low": round(low), "price_high": round(high), "price_score": s, "price_page": n, "price_text": text,
            "price_basis": basis(text, item)}


WAY = {"강보합": 0.5, "약보합": -0.5, "보합": 0.0, "비슷": 0.0, "소폭상승": 0.5, "소폭하락": -0.5, "상승": 1.0, "강세": 1.0,
       "높": 1.0, "하락": -1.0, "약세": -1.0, "낮": -1.0}


def price_trend(pages: list[tuple[int, str]], item: str, month: int) -> dict:
    """양념채소 월보의 '전월 대비 약보합세' 같은 말. 숫자 없이 말로만 전망한 호가 있다."""
    way = "|".join(WAY)
    for n, t in pages:
        for start in (rf"(?<!\d){month}월(?:난지형)?(?:{VARIETY[item]}|{NAME[item]})?(?:평균)?(?:도매)?가격", rf"(?<!\d){month}월[^.]{{0,40}}도매가격은"):
            for m in re.finditer(start, t):
                hit = re.search(rf"전월(?:하순)?(?:\([^)]*\))?(?:과|와|보다|대비)?[^.]{{0,6}}?({way})", t[m.end():m.end() + 110])
                if hit:
                    return {"price_trend": WAY[hit[1]], "trend_text": t[m.start():m.end() + hit.end()][-80:]}
    return {}


def basis(text: str, item: str) -> str:
    """무슨 가격의 전망인지. 마늘은 2015년 무렵까지 난지형 통마늘, 그 뒤로 깐마늘이다."""
    if item != "garlic":
        return VARIETY[item]
    last = max(("깐마늘", "난지형"), key=text.rfind)
    return last if last in text else "모름"


def signed(value: str, way: str) -> float:
    return float(value) * (1 if re.match(UP, way) else -1)


def compared(text: str, start: str, reach: int = 75, stop: str = "") -> tuple[float, str] | None:
    """start 뒤에서 처음 나오는 '전년보다 N% 많은' 꼴."""
    both = rf"{LAST}(?:동월|동기|산)?(?:과|및|,)평년(?:동월|동기)?(?:보다|대비|에비해)?각각(\d+(?:\.\d+)?)%,?(?:\d+(?:\.\d+)?)%({UP}|{DOWN})"
    one = rf"{LAST}(?:동월|동기간|동기|산|같은기간)?(?:\([^)]*\))?(?:보다|대비|에비해)?(?:다소|크게|약)?(\d+(?:\.\d+)?)%(?:내외)?(?:가량|정도)?({UP}|{DOWN})"
    each = rf"{LAST}(?:대비|보다)(\d+(?:\.\d+)?)%,평년(?:대비|보다)(?:\d+(?:\.\d+)?)%({UP}|{DOWN})"
    for s in re.finditer(start, text):
        part = text[s.start():s.end() + reach]
        cut = re.search(stop, part[s.end() - s.start():]) if stop else None
        if cut:
            part = part[:s.end() - s.start() + cut.start()]
        hits = [m for m in (re.search(p, part) for p in (both, each, one)) if m]
        if hits:
            m = min(hits, key=lambda x: x.start())
            return signed(m[1], m[2]), part[:m.end() + 2]
    return None


def stock(pages: list[tuple[int, str]]) -> dict:
    for start in (r"조정재고량(?:은|도|:)", r"(?:말|현재|기준)[^.]{0,14}재고량(?:은|도|:)", r"재고량(?:은|도|:)", r"재고량(?=전년|작년)"):
        for n, t in pages:
            hit = compared(t, start, stop=STOCK_STOP)
            if hit:
                return {"stock_yoy": hit[0], "stock_page": n, "stock_text": hit[1]}
    return {}


def shipments(pages: list[tuple[int, str]], month: int) -> dict:
    """이달 출하량(ship_now)과 그 뒤 출하량(ship_later)의 전년 대비(%)."""
    out: dict = {}
    after = month % 12 + 1
    for n, t in pages:
        pair = re.search(rf"{month}월및(?:내년|익년)?{after}월이후[^%]{{0,70}}각각(\d+(?:\.\d+)?)%,(\d+(?:\.\d+)?)%({UP}|{DOWN})", t)
        if pair:
            return {"ship_now": signed(pair[1], pair[3]), "ship_later": signed(pair[2], pair[3]), "ship_page": n,
                    "ship_text": pair[0]}
        pair = re.search(rf"(?<!\d){month}월출하량은[^%]{{0,45}}?{LAST}(?:대비|보다)(\d+(?:\.\d+)?)%({UP}|{DOWN})?[^%]{{0,8}},?"
                         rf"(?:내년|익년)?{after}월이후(?:는|출하량은)?[^%]{{0,20}}?(\d+(?:\.\d+)?)%({UP}|{DOWN})", t)
        if pair:
            return {"ship_now": signed(pair[1], pair[2] or pair[4]), "ship_later": signed(pair[3], pair[4]), "ship_page": n,
                    "ship_text": pair[0]}
    for key, start in (("ship_now", rf"(?<!\d){month}월(?:사과|배|신고|후지)?출하량(?:은|도|:|(?=전년|작년))"),
                       ("ship_later", rf"(?:(?<!\d){after}월|(?:내년|익년)1월|(?<!\d){month}월)이후(?:의)?(?:저장)?(?:사과|배)?(?:저장)?출하량?(?:은|도|:|(?=전년|작년))")):
        for n, t in pages:
            hit = compared(t, start, 60, SHIP_STOP + rf"|(?<!\d){month}월(?:사과|배)?출하량")
            if hit:
                out |= {key: hit[0], "ship_page": n, "ship_text": out.get("ship_text", "") + "|" + hit[1]}
                break
    return out


def frost(pages: list[tuple[int, str]]) -> dict:
    """봄철 저온 피해가 전년보다 '많음'이라고 답한 농가 비율(%)."""
    for n, t in pages:
        m = re.search(r"저온피해(?:발생)?정도.{0,60}?많음비슷적음(?:피해없음|없음)?(\d+\.\d)(\d+\.\d)(\d+\.\d)", t)
        if m:
            return {"frost_more": float(m[1]), "frost_less": float(m[3]), "frost_page": n, "frost_text": m[0][-80:]}
    return {}


def one(job: tuple[Path, str]) -> list[dict]:
    """월보 한 권."""
    f, kind = job
    day = pd.Timestamp(f.stem)
    ahead = day + pd.Timedelta(days=5)  # 월말에 나온 호는 다음 달 관측이다
    text, rows = pages_of(f.parent.parent, kind, f.stem), []
    for item in (i for i, k in KIND.items() if k == kind):
        pages = item_pages(text, item)
        row = {"published_at": day.date(), "item": item, "target_month": str(ahead.to_period("M")), "pages": len(pages)}
        row |= price_outlook(pages, item, ahead.month, ahead.year)
        if kind == "veg":
            row |= price_trend(pages, item, ahead.month) | stock(pages)
        else:
            row |= shipments(pages, ahead.month) | frost(pages)
        rows.append(row)
    return rows


def extract(reports: Path) -> pd.DataFrame:
    jobs = [(f, kind) for kind in ("veg", "fruit") for f in sorted((reports / kind).glob("20*.pdf"))]
    with ProcessPoolExecutor() as pool:
        rows = [r for part in pool.map(one, jobs, chunksize=8) for r in part]
    return pd.DataFrame(rows).sort_values(["item", "published_at"], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    extract(args.reports).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
