"""다봄(축산유통정보)의 돼지·한우 부분육 도매가(식육포장가격) 화면을 저장한 파일에서 주·월 가격을 푼다.

    python scripts/research/r10/parts10.py --out <폴더> <화면을 저장한 html ...>     # parts.csv 에 새 값과 바뀐 값만 덧붙인다

- 자동으로 받지 않는다. 2026-12-29에 이 사이트의 방화벽이 프로그램 요청을 막았다('contrary to the Web firewall security policies').
  막힌 것을 돌아가지 않고, 사람이 화면을 저장해 inbox 폴더에 넣거나 축산물품질평가원의 허락·공식 API를 받은 뒤에 자동화한다.
  화면: 가격정보 > 돼지 > 도매 > 부위별 가격(주/월), 소 > 도매 > 식육포장처리 부위별 가격(월, 등급). 한 번에 26주·11달쯤까지 나온다.

- 돼지: 주 2020년 45주~, 월 2018-10~, 10부위. 한우: 월 2019-06~, 13부위 × 등급(01 1++, 02 1+, 03 1, 04 2). 원/kg.
- 다봄 원값은 사전 승낙 없는 영리 이용과 제3자 제공이 금지돼 있다. 저장소와 묶음에 넣지 않고 다시 받는 법만 남긴다.
- 화면의 이번 달 값은 끝난 주들만의 중간 평균이다. 달이 끝난 뒤에만 월 확정값으로 쓴다(released 열).
"""

from __future__ import annotations

import argparse
import html
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

GRADES = {"01": "1++", "02": "1+", "03": "1", "04": "2"}
WEEK_LAG = 9  # 주가 끝나고 공개될 때까지의 날수. 2026-12-29에 12/20 끝난 주까지만 보였다(12/27 끝난 주는 없음)


class LayoutError(RuntimeError):
    """화면 구조가 바뀌어 표를 찾지 못함. 조용히 빈 값으로 넘기지 않는다."""


def table(text: str) -> list[list[str]]:
    """'구분'으로 시작하고 부위 이름이 있는 마지막 표."""
    found = None
    for t in re.findall(r"<table.*?</table>", text, re.DOTALL):
        rows = [[re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, re.DOTALL)] for r in re.findall(r"<tr.*?</tr>", t, re.DOTALL)]
        rows = [r for r in rows if r]
        if rows and rows[0][0] == "구분" and "안심" in rows[0]:
            found = rows
    if found is None:
        raise LayoutError("부위 가격표를 찾지 못했다(화면 구조 변경 또는 잘린 응답)")
    return found


def week_start(label: str) -> date | None:
    """'25년 01주 (12/29 ~ 1/4)' → 그 월요일. 연도 표기가 연말연시에 틀리므로 월요일이 되는 해를 고른다."""
    m = re.match(r"(\d\d)년 (\d+)주 \((\d+)/(\d+) ~ (\d+)/(\d+)\)", label)
    if not m:
        return None
    y, _, mo, d = (int(x) for x in m.groups()[:4])
    for k in (0, -1, 1):
        try:
            c = date(2000 + y + k, mo, d)
        except ValueError:
            continue
        if c.weekday() == 0:
            return c
    return None


def parse(text: str, species: str, grade: str) -> pd.DataFrame:
    rows = table(text)
    head, out = rows[0][1:], []
    for r in rows[1:]:
        m = re.match(r"(\d\d)년 (\d\d)월$", r[0])
        a = date(2000 + int(m[1]), int(m[2]), 1) if m else week_start(r[0])
        if a is None or len(r) != len(head) + 1:
            continue
        b = (pd.Period(a, "M").end_time.date() if m else a + timedelta(days=6))
        out += [{"species": species, "grade": grade, "part": p, "freq": "M" if m else "W", "start": a, "end": b, "won": float(v.replace(",", ""))} for p, v in zip(head, r[1:]) if re.fullmatch(r"[\d,]+", v)]
    return pd.DataFrame(out, columns=["species", "grade", "part", "freq", "start", "end", "won"])


def merge(out: Path, new: pd.DataFrame, seen: datetime) -> dict:
    """처음 본 값과 바뀐 값만 뒤에 덧붙인다. 옛 값은 지우지 않는다(seen_at 으로 그때 알던 값을 되살릴 수 있다)."""
    path, n = out / "parts.csv", new.assign(start=new.start.astype(str), end=new.end.astype(str), seen_at=seen.isoformat(timespec="seconds"))
    key = ["species", "grade", "part", "freq", "start"]
    old = pd.read_csv(path, dtype={"grade": str}) if path.exists() else n.iloc[:0]
    last = old.drop_duplicates(key, keep="last").set_index(key).won
    prev = last.reindex(pd.MultiIndex.from_frame(n[key])).to_numpy()
    fresh, revised = pd.isna(prev), ~pd.isna(prev) & (prev != n.won.to_numpy())
    add = n[fresh | revised]
    out.mkdir(parents=True, exist_ok=True)
    add.to_csv(path, mode="a", header=not path.exists(), index=False)
    return {"new": int(fresh.sum()), "revised": int(revised.sum()), "last_week": n[n.freq == "W"].end.max()}


def species_of(text: str) -> tuple[str, str]:
    """저장한 화면이 돼지인지 한우인지, 한우면 고른 등급."""
    head = table(text)[0]
    if "삼겹살" in head:
        return "pork", "all"
    m = re.findall(r'id="grade(\d\d)"\]\'\)\.prop\(\'checked\',\s*true', text)
    if not m or m[-1] not in GRADES:
        raise LayoutError("한우 화면에서 고른 등급을 찾지 못했다")
    return "beef", GRADES[m[-1]]


def read(files: list[Path]) -> tuple[pd.DataFrame, list[dict]]:
    got, bad = [], []
    for p in files:
        try:
            t = p.read_text(encoding="utf8", errors="ignore")
            got.append(parse(t, *species_of(t)))
        except LayoutError as e:
            bad.append({"file": p.name, "why": str(e)})
    d = pd.concat([g for g in got if len(g)], ignore_index=True) if any(len(g) for g in got) else pd.DataFrame(columns=["species", "grade", "part", "freq", "start", "end", "won"])
    return d[d.won > 0].drop_duplicates(["species", "grade", "part", "freq", "start"], keep="last"), bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d, bad = read(a.files)
    print(merge(a.out, d, datetime.now().astimezone()), "못 읽은 파일", bad)
