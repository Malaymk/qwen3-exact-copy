"""Rebuild the fixed splits in memory. No network, no model, no random global state."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .synthetic import SEEDS, generate_split, parse_prompt

ROOT = Path(__file__).resolve().parents[1]
LEGACY_SYSTEM = "你是工具调用中的精确复制器。任何不透明字符串都必须逐字保留。"


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def split(name):
    if name in ("legacy_train", "legacy_test"):
        return read(ROOT / "data" / (name + ".jsonl"))
    return generate_split(name, {**SEEDS, "blind": 64517}[name])


def selection():
    groups = defaultdict(list)
    full = split("validation")
    for row in full:
        key = tuple(row[k] for k in ("cell", "layout", "target_position", "profile"))
        groups[key].append(row["id"])
    chosen = set()
    for (_, _, pos, _), ids in groups.items():
        ids.sort(key=lambda i: hashlib.sha256(("val-selection-v1/" + i).encode()).hexdigest())
        chosen.update(ids[:4 if pos == "last" else 2])
    return [r for r in full if r["id"] in chosen]


def audit():
    families, values = set(), set()
    for name in (*SEEDS, "blind"):
        rows = split(name)
        if len(rows) != 1024 or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(name)
        for r in rows:
            blocks = parse_prompt(r["prompt"])
            if r["family_id"] in families or dict(blocks)["TARGET"] != r["target"]:
                raise ValueError(r["id"])
            families.add(r["family_id"])
            for _, value in blocks:
                if value in values:
                    raise ValueError("Repeated candidate: " + r["id"])
                values.add(value)
    old = {r[k] for name in ("legacy_train", "legacy_test") for r in split(name)
           for k in ("target", "source")}
    if values & old:
        raise ValueError("Cross-task overlap")
    return len(families), len(values)


if __name__ == "__main__":
    print("Unique families and candidate strings:", audit())
