"""수집 결과를 원본 그대로(JSON Lines) 저장한다.

경로: {data_dir}/raw/{source}/{item}/{start}_{end}.jsonl
정제·집계는 이후 단계(processing)에서 raw를 읽어 만든다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def raw_path(data_dir: Path, source: str, item: str, start: str, end: str) -> Path:
    return data_dir / "raw" / source / item / f"{start}_{end}.jsonl"


def save_records(path: Path, records: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    tmp.replace(path)
    return count


def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
