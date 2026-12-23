"""농업관측센터 월보 PDF(양념채소, 과일)를 받는다(공개 자료, 키 없음). 그림으로만 된 PDF는 글자를 인식해 둔다.

    python scripts/research/r2/fetch_krei.py --out data/raw/krei_reports --ocr

이미 받은 파일은 건너뛰므로 끊겨도 다시 돌리면 이어진다. 문자 인식에는 tesseract와 한국어 자료(tesseract-ocr-kor)가 필요하다.
월보의 상업적 이용 조건은 확인하지 못했다. 원문을 화면이나 저장소에 싣지 않는다.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://aglook.krei.re.kr/main/uObserveMonth"
KINDS = {"veg": "OVR0000000036", "fruit": "OVR0000000013"}
OCR_PAGES = {"veg": 9, "fruit": 6}
TEXT_ENOUGH = 1500


def get(url: str, tries: int = 4, session=requests) -> requests.Response:
    for attempt in range(tries):
        try:
            r = session.get(url, timeout=60)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == tries - 1:
                raise
    raise AssertionError


def issues(kind: str, years: range, session=requests) -> dict[str, str]:
    """발표일(YYYYMMDD) → 문서 번호."""
    out: dict[str, str] = {}
    for year in years:
        for x in get(f"{BASE}/{KINDS[kind]}/monthList?queryType={year}", session=session).json():
            out.setdefault(x["pub_YYYYMMDD"], x["org_ID"])
    return out


def download(kind: str, day: str, number: str, out: Path, session=requests) -> bool:
    """받았으면 True, 이미 있으면 False. 반쯤 받은 파일이 남지 않게 다 받은 뒤 이름을 바꾼다."""
    to = out / kind / f"{day}.pdf"
    if to.exists():
        return False
    data = get(f"{BASE}/{KINDS[kind]}/download/{number}/ORGTEXT_FILE", session=session).content
    if not data.startswith(b"%PDF"):
        raise ValueError(f"PDF가 아닙니다: {kind} {day}")
    to.parent.mkdir(parents=True, exist_ok=True)
    part = to.with_suffix(".part")
    part.write_bytes(data)
    part.replace(to)
    return True


def read_pictures(kind: str, pdf: Path, out: Path) -> int:
    """글자가 그림으로 든 PDF의 앞쪽을 tesseract로 읽어 ocr/{kind}_{발표일}_{쪽}.txt에 둔다."""
    import pymupdf

    with pymupdf.open(pdf) as doc:
        if sum(len("".join(p.get_text().split())) for p in doc) >= TEXT_ENOUGH:
            return 0
        done = 0
        for n in range(min(len(doc), OCR_PAGES[kind])):
            to = out / "ocr" / f"{kind}_{pdf.stem}_{n + 1}"
            if to.with_suffix(".txt").exists():
                continue
            to.parent.mkdir(parents=True, exist_ok=True)
            png = to.with_suffix(".png")
            doc[n].get_pixmap(dpi=170, colorspace="gray").save(png)
            subprocess.run(["tesseract", png, to, "-l", "kor+eng", "--psm", "4"], check=True, capture_output=True,
                           env=os.environ | {"OMP_THREAD_LIMIT": "1"})
            png.unlink()
            done += 1
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-year", type=int, default=2010)
    parser.add_argument("--last-year", type=int, default=2026)
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    for kind in KINDS:
        found = issues(kind, range(args.first_year, args.last_year + 1))
        with ThreadPoolExecutor(4) as pool:
            new = sum(pool.map(lambda x: download(kind, *x, args.out), found.items()))
            print(kind, f"{len(found)}권 중 새로 {new}권")
            if args.ocr:
                print("문자 인식", sum(pool.map(lambda f: read_pictures(kind, f, args.out), sorted((args.out / kind).glob("*.pdf")))), "쪽")


if __name__ == "__main__":
    main()
