"""Build a validation-style request folder from the train package (training-phase quickstart).

    python scripts/make_requests.py --from data/train -n 40 --out examples/train_requests
    python -m baseline.agent run --input examples/train_requests --output runs/train_demo

The output folder looks like ``val_inputs``: ``requests.jsonl`` with only ``request_id``,
``instruction`` and ``input`` (the routing labels ``gold_task_id``, ``category`` and ``case_id``
are removed), ``tasks.json`` and a copy of every input file the requests point to, under the same
relative paths. ``gold_routes.jsonl`` with the removed labels is written NEXT TO the folder
(``<out>.gold_routes.jsonl``) so you can score your routing locally; it never goes into the folder.

The sample is deterministic (``--seed``). Every input modality of the package (image, video,
volume_3d) gets at least ``max(1, n // 8)`` requests when available, so the cine-loop and 3D
paths are exercised even in a small sample. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

KEEP = ("request_id", "instruction", "input")
GOLD = ("request_id", "case_id", "gold_task_id", "category")


def load(path: Path) -> list[dict]:
    # split on "\n" only: str.splitlines() also splits on U+2028 / U+0085 inside an instruction
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def sample(records: list[dict], n: int, seed: int = 2026) -> list[dict]:
    """``n`` requests, each modality at least ``max(1, n // 8)`` when available, in file order."""
    rng = random.Random(seed)
    by_mod: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        by_mod.setdefault((r.get("input") or {}).get("modality", "image"), []).append(i)
    n = min(n, len(records))
    floor = max(1, n // 8)
    chosen: set[int] = set()
    for mod in sorted(by_mod):
        idx = by_mod[mod]
        chosen.update(rng.sample(idx, min(len(idx), floor, n - len(chosen))))
    rest = [i for i in range(len(records)) if i not in chosen]
    chosen.update(rng.sample(rest, n - len(chosen)))
    return [records[i] for i in sorted(chosen)]


def build(src: Path, out: Path, n: int, seed: int = 2026) -> dict:
    src, out = Path(src), Path(out)
    picked = sample(load(src / "instructions.jsonl"), n, seed)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(src / "tasks.json", out / "tasks.json")
    counts: dict[str, int] = {}
    with open(out / "requests.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in picked:
            rel = r["input"]["path"]
            dst = out / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / rel, dst)
            f.write(json.dumps({k: r[k] for k in KEEP if k in r}, ensure_ascii=False) + "\n")
            mod = r["input"].get("modality", "image")
            counts[mod] = counts.get(mod, 0) + 1
    gold = out.parent / f"{out.name}.gold_routes.jsonl"
    with open(gold, "w", encoding="utf-8", newline="\n") as f:
        for r in picked:
            f.write(json.dumps({k: r.get(k) for k in GOLD}, ensure_ascii=False) + "\n")
    return {"requests": len(picked), "modalities": counts, "out": str(out), "gold": str(gold)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", type=Path, default=Path("data/train"), help="train package folder")
    ap.add_argument("-n", type=int, default=40, help="number of requests (default 40)")
    ap.add_argument("--out", type=Path, default=Path("examples/train_requests"))
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    if not (a.src / "instructions.jsonl").is_file():
        print(f"ERROR: {a.src}/instructions.jsonl not found (install the train package first)", file=sys.stderr)
        return 2
    print(json.dumps(build(a.src, a.out, a.n, a.seed)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
