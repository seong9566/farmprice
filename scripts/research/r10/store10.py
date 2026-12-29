"""10차 운영 저장소: 관측값, 실전 예측, 채점 이력을 덧붙이기만 하는 방식으로 둔다.

- obs(관측값): 처음 본 값과 나중에 고쳐진 값을 모두 남긴다. seen_at(우리가 본 때)으로 어느 시점에 알던 값이든 되살린다. 고치기·지우기는 데이터베이스가 막는다.
- forecasts.jsonl(실전 예측), scores.jsonl(채점 이력): 한 줄마다 앞줄의 해시를 잇는다. 중간이 바뀌면 검사에서 드러난다. 끝이 잘린 것은 head.json의 줄 수와 끝 해시로 잡는다.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

SCHEMA = """
create table if not exists obs(id integer primary key, source text not null, series text not null, day text not null, value real not null, extra real, seen_at text not null);
create index if not exists obs_key on obs(source, series, day, id);
create trigger if not exists obs_no_update before update on obs begin select raise(abort, '관측값은 고칠 수 없다'); end;
create trigger if not exists obs_no_delete before delete on obs begin select raise(abort, '관측값은 지울 수 없다'); end;
create trigger if not exists obs_no_replace before insert on obs when exists(select 1 from obs where id=new.id) begin select raise(abort, '관측값은 덮어쓸 수 없다'); end;
create table if not exists runs(id integer primary key, run_id text not null, step text not null, status text not null, detail text, at text not null);
"""


@contextmanager
def locked(path: Path, wait: bool = True):
    """프로세스 사이 잠금(flock). 프로세스가 죽으면 운영체제가 푼다(맥·리눅스 같음)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as h:
        try:
            fcntl.flock(h, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise SystemExit("다른 실행이 돌고 있다") from None
        yield


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def add(self, source: str, d: pd.DataFrame, seen_at: str) -> dict:
        """d: series, day(YYYY-MM-DD), value, extra. 한 번에 넣고, 하나라도 잘못되면 모두 되돌린다. 같은 값은 다시 넣지 않는다."""
        n = len(d)
        d = d.drop_duplicates(["series", "day"], keep="last")
        dup = n - len(d)
        last = {(s, y): (v, x) for s, y, v, x in self.db.execute(
            "select series, day, value, extra from obs where id in (select max(id) from obs where source=? and day>=? group by series, day)", (source, d.day.min() if len(d) else "9999"))}
        rows, new, revised = [], 0, 0
        for s, y, v, x in d[["series", "day", "value", "extra"]].itertuples(index=False):
            x = None if pd.isna(x) else float(x)
            old = last.get((s, y))
            if old is None:
                new += 1
            elif abs(old[0] - v) < 1e-9 and (old[1] or 0) == (x or 0):
                continue
            else:
                revised += 1
            rows.append((source, s, y, float(v), x, seen_at))
        with self.db:
            self.db.executemany("insert into obs(source,series,day,value,extra,seen_at) values(?,?,?,?,?,?)", rows)
        return {"received": n, "duplicates": dup, "new": new, "revised": revised}

    def read(self, source: str, asof: str | None = None) -> pd.DataFrame:
        """asof를 주면 그때까지 본 값만으로 되살린다."""
        q = "select series, day, value, extra, seen_at from obs where id in (select max(id) from obs where source=? and seen_at<=? group by series, day) order by series, day"
        return pd.read_sql_query(q, self.db, params=(source, asof or "9999"))

    def last_day(self, source: str) -> str | None:
        return self.db.execute("select max(day) from obs where source=?", (source,)).fetchone()[0]

    def log(self, run: str, step: str, status: str, detail, at: str) -> None:
        with self.db:
            self.db.execute("insert into runs(run_id,step,status,detail,at) values(?,?,?,?,?)", (run, step, status, json.dumps(detail, ensure_ascii=False, default=str), at))

    def runs(self, n: int = 50) -> pd.DataFrame:
        return pd.read_sql_query("select * from runs order by id desc limit ?", self.db, params=(n,))


def digest(r: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in r.items() if k != "row_hash"}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class Ledger:
    """덧붙이기만 하는 JSONL. id_key가 같은 줄은 다시 넣지 않는다."""

    def __init__(self, path: Path, id_key: str):
        self.path, self.id_key, self.head = path, id_key, path.with_suffix(".head.json")

    def rows(self) -> list[dict]:
        if not self.path.exists():
            if self.head.exists():
                raise RuntimeError(f"{self.path.name}이 없어졌다(끝 기록은 남아 있음)")
            return []
        lines = self.path.read_text(encoding="utf8").split("\n")
        out = [json.loads(x) for x in lines[:-1] if x.strip()]  # 줄바꿈 없이 끝난 마지막 토막은 쓰다가 끊긴 줄이다(append가 따로 옮긴다)
        prev = ""
        for i, r in enumerate(out):
            if r["prev_hash"] != prev or r["row_hash"] != digest(r):
                raise RuntimeError(f"{self.path.name} {i + 1}번째 줄이 바뀌었다. 과거 기록은 고치지 않는다")
            prev = r["row_hash"]
        if self.head.exists():
            h = json.loads(self.head.read_text())
            if len(out) < h["rows"] or (h["rows"] and out[h["rows"] - 1]["row_hash"] != h["last_hash"]):
                raise RuntimeError(f"{self.path.name}의 끝이 잘렸거나 다시 쓰였다(기록 {h['rows']}줄, 지금 {len(out)}줄)")
        return out

    def append(self, new: list[dict]) -> int:
        with locked(self.path.with_suffix(".lock")):
            return self._append(new)

    def _append(self, new: list[dict]) -> int:
        old = self.rows()
        seen, prev, n = {r[self.id_key] for r in old}, old[-1]["row_hash"] if old else "", 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raw = self.path.read_bytes()
            if raw and not raw.endswith(b"\n"):  # 쓰다가 끊긴 토막은 옆 파일에 남기고 잘라 낸다. 끝난 줄은 건드리지 않는다
                keep = raw.rfind(b"\n") + 1
                with self.path.with_suffix(".partial").open("ab") as h:
                    h.write(raw[keep:] + b"\n")
                with self.path.open("r+b") as h:
                    h.truncate(keep)
        with self.path.open("a", encoding="utf8") as h:
            for r in new:
                if r[self.id_key] in seen:
                    continue
                r = json.loads(json.dumps({**r, "prev_hash": prev}, ensure_ascii=False, default=str))
                r["row_hash"] = prev = digest(r)
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
                seen.add(r[self.id_key])
                n += 1
            h.flush()
            os.fsync(h.fileno())
        tmp = self.head.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rows": len(old) + n, "last_hash": prev}))
        tmp.replace(self.head)
        return n
