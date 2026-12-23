"""서울 열린데이터광장의 가락시장 경매 결과(OA-2662)를 받아 네 품목만 일별 경락가로 줄인다. 열쇠가 필요 없다.

    python scripts/research/r2/fetch_garak.py --raw data/raw/seoul_auction --out data/processed/research-r2

한 줄이 경매 한 건이고 가격은 상자당이다. 거래 물량 칸이 없으므로 건수를 물량으로 부르지 않는다. 2024년 9월부터 파일의 줄 수가
약 7분의 1로 줄어 건수도 이어 쓸 수 없다. 이미 받은 파일은 건너뛴다. 파일을 다시 올린 날짜(revised_at)는 목록에 있다.
"""

from __future__ import annotations

import argparse
import io
import re
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pandas as pd

PAGE = "https://data.seoul.go.kr/dataList/OA-2662/S/1/datasetView.do"
FILE = "https://datafile.seoul.go.kr/bigfile/iot/inf/nio_download.do?&useCache=false"
COLUMNS = ["name", "unit", "grade", "price", "origin", "eco", "date"]
WANTED = "양파|마늘|사과|배|후지|신고|부사|홍로|원황"


def download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    page = urllib.request.urlopen(PAGE, timeout=60).read().decode("utf-8")
    listed = dict(re.findall(r"title=\"([^\"]+\.zip)\" onclick=\"javascript:downloadFile\('(\d+)'\)", page))

    def one(name: str) -> None:
        path = raw / name
        if path.exists() and zipfile.is_zipfile(path):
            return
        body = urllib.parse.urlencode({"infId": "OA-2662", "seqNo": "", "seq": listed[name], "infSeq": "3"}).encode()
        data = urllib.request.urlopen(FILE, body, timeout=300).read()
        if not zipfile.is_zipfile(io.BytesIO(data)):
            raise ValueError(f"{name}: 압축 파일이 아닙니다")
        part = path.with_suffix(".part")
        part.write_bytes(data)
        part.rename(path)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, listed))


def read(job: tuple[Path, str]) -> pd.DataFrame:
    """구분 기호가 해마다 다르고(; 또는 ,) 줄 끝에 빈칸이 붙기도 해, 네 품목이 든 줄만 골라 직접 나눈다."""
    path, member = job
    want = re.compile(WANTED)
    rows = []
    with zipfile.ZipFile(path) as z, z.open(member) as f:
        for line in io.TextIOWrapper(f, encoding="cp949", errors="replace"):
            if want.search(line):
                cells = [c.strip().strip('"').strip() for c in re.split(r"\";\"|\",\"|,(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)|;", line.strip())]
                if len(cells) >= 7:
                    rows.append(cells[:7])
    d = pd.DataFrame(rows, columns=COLUMNS)
    d["file"] = member
    return d


def extract(raw: Path) -> pd.DataFrame:
    jobs = [(p, m) for p in sorted(raw.glob("*.zip")) for m in zipfile.ZipFile(p).namelist()]
    with ProcessPoolExecutor(4) as pool:
        d = pd.concat(pool.map(read, jobs), ignore_index=True)
    d["date"] = pd.to_datetime(d.date, format="%Y%m%d", errors="coerce")
    d["price"] = pd.to_numeric(d.price, errors="coerce")
    d["kg"] = pd.to_numeric(d.unit.str.extract(r"^([\d.]+)\s*kg", flags=re.I)[0], errors="coerce")
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    download(args.raw)
    d = extract(args.raw)
    d.to_parquet(args.out / "garak_trades.parquet", index=False)
    print(len(d), "건")


if __name__ == "__main__":
    main()
