from __future__ import annotations

import json
from pathlib import Path

GOLDEN = Path(__file__).with_name("golden_set.jsonl")
RESULTS = Path(__file__).with_name("results")


def load_golden(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
