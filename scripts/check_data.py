"""Assert that a participant data folder holds only what participants may hold.

    python scripts/check_data.py                   # checks ./data
    python scripts/check_data.py --data D --checksums
    python scripts/check_data.py --packages train  # require only the train package

By default every participant package that is installed is checked, and at least one must be
installed (``val_inputs`` is shared on 5 January 2027, when the Validation phase opens).

Fails (exit 1) if it finds test data, labelled validation data, organiser reference files
(``reference_*``, ``hidden``, ``private``, gold files), hidden / dot files, label material or routing
labels in the validation inputs, or a train/val overlap. ``--checksums`` also verifies every
package's ``CHECKSUMS.sha256``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from datapolicy import (FORBIDDEN_PART, PACKAGES, REQUIRED_TOP, ROOT_EXTRA, VAL_INPUT_KEYS, VAL_META_COLUMNS,  # noqa: E402
                        VAL_NOT_YET, VAL_REQUEST_KEYS, forbidden_reason, is_hidden_name)

PROGRESS_FILES = 2000
PROGRESS_SECONDS = 5.0


class FileProgress:
    def __init__(self, verb: str, total: int):
        self.verb, self.total = verb, total
        self.started = self.last = time.monotonic()

    def update(self, done: int) -> None:
        now = time.monotonic()
        if done < self.total and done % PROGRESS_FILES and now - self.last < PROGRESS_SECONDS:
            return
        elapsed = max(now - self.started, 1e-6)
        rate = done / elapsed
        eta = (self.total - done) / rate if rate else 0.0
        eta_text = f"{eta / 60:.1f} min" if eta >= 60 else f"{eta:.0f} s"
        print(f"  {self.verb} {done:,} / {self.total:,} files ({rate:,.0f}/s, ETA {eta_text})", flush=True)
        self.last = now


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _jsonl(path: Path):
    # split on "\n" only: str.splitlines() also splits on U+2028 / U+0085 inside an instruction
    for i, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if line.strip():
            yield i, json.loads(line)


def installed(data: Path) -> tuple[str, ...]:
    """Participant packages present in ``data``."""
    return tuple(p for p in PACKAGES if (Path(data) / p).is_dir())


def check(data: Path, require=None, checksums: bool = False) -> list[str]:
    """``require``: packages that must be present (default: those installed, at least one)."""
    data = Path(data)
    problems = []
    if not data.is_dir():
        return [f"{data} does not exist"]
    if require is None:
        require = installed(data)
        if not require:
            problems.append(f"no participant package installed ({', '.join(PACKAGES)})")
    for entry in sorted(data.iterdir()):
        if entry.name in PACKAGES and entry.is_dir():
            continue
        if entry.name in ROOT_EXTRA and entry.is_file():
            continue
        problems.append(f"{entry.name}: not part of the participant data (only {', '.join(PACKAGES)})")
    for name in require:
        if not (data / name).is_dir():
            note = " (it is shared on 5 January 2027)" if name == "val_inputs" else ""
            problems.append(f"{name}: package missing{note}")
    for name in PACKAGES:
        pkg = data / name
        if not pkg.is_dir():
            continue
        for req in REQUIRED_TOP[name]:
            target = pkg / req.rstrip("/")
            if not (target.is_dir() if req.endswith("/") else target.is_file()):
                problems.append(f"{name}/{req}: missing")
        entries = sorted(pkg.rglob("*"))
        progress = FileProgress(f"checked {name}", len(entries))
        for done, p in enumerate(entries, 1):
            rel = p.relative_to(pkg).parts
            if p.is_dir():
                if any(is_hidden_name(x) or FORBIDDEN_PART.match(x) for x in rel):
                    problems.append(f"{name}/{'/'.join(rel)}: hidden or held-out folder")
                progress.update(done)
                continue
            why = forbidden_reason(name, rel)
            if why:
                problems.append(f"{name}/{'/'.join(rel)}: {why}")
            progress.update(done)
        if checksums:
            problems += _check_sums(pkg, name)
    if (data / "val_inputs").is_dir():
        problems += _check_val_inputs(data / "val_inputs")
    if (data / "train").is_dir() and (data / "val_inputs").is_dir():
        problems += _check_disjoint(data)
    return problems


def _check_val_inputs(pkg: Path) -> list[str]:
    problems = []
    req = pkg / "requests.jsonl"
    if req.is_file():
        for i, rec in _jsonl(req):
            extra = set(rec) - set(VAL_REQUEST_KEYS)
            extra |= {f"input.{k}" for k in set(rec.get("input") or {}) - set(VAL_INPUT_KEYS)}
            if extra:
                problems.append(f"val_inputs/requests.jsonl line {i}: label / routing fields {sorted(extra)}")
                break
    meta = pkg / "inputs_meta.csv"
    if meta.is_file():
        with open(meta, newline="", encoding="utf-8") as f:
            cols = csv.DictReader(f).fieldnames or []
        extra = [c for c in cols if c not in VAL_META_COLUMNS]
        if extra:
            problems.append(f"val_inputs/inputs_meta.csv: unexpected columns {extra}")
    return problems


def _check_disjoint(data: Path) -> list[str]:
    train = {p.name for d in ("images", "volumes", "videos") for p in (data / "train" / d).glob("*")}
    val = {p.name for d in ("images", "volumes", "videos") for p in (data / "val_inputs" / d).glob("*")}
    both = train & val
    return [f"{len(both)} input file(s) present in both train and val_inputs, e.g. {sorted(both)[:3]}"] if both else []


def _check_sums(pkg: Path, name: str) -> list[str]:
    ck = pkg / "CHECKSUMS.sha256"
    if not ck.is_file():
        return [f"{name}: CHECKSUMS.sha256 missing"]
    listed, bad = set(), []
    lines = [line for line in ck.read_text(encoding="utf-8").split("\n") if line.strip()]
    progress = FileProgress("verified", len(lines))
    for done, line in enumerate(lines, 1):
        digest, rel = line.split(None, 1)
        rel = rel.strip().lstrip("*")
        listed.add(rel)
        f = pkg / rel
        if not f.is_file() or _sha256(f) != digest:
            bad.append(rel)
        progress.update(done)
    unlisted = [p.relative_to(pkg).as_posix() for p in pkg.rglob("*")
                if p.is_file() and p != ck and p.relative_to(pkg).as_posix() not in listed]
    out = [f"{name}: checksum mismatch or missing file {r}" for r in bad[:10]]
    out += [f"{name}: file not in CHECKSUMS.sha256 {r}" for r in unlisted[:10]]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--checksums", action="store_true", help="also verify CHECKSUMS.sha256 (slow)")
    ap.add_argument("--packages", help="comma-separated packages that must be present "
                                       "(default: those installed, e.g. only train before the validation phase)")
    a = ap.parse_args(argv)
    require = None
    if a.packages:
        require = tuple(p.strip() for p in a.packages.split(",") if p.strip())
        unknown = [p for p in require if p not in PACKAGES]
        if unknown:
            ap.error(f"unknown package(s) {unknown}; participants receive only {', '.join(PACKAGES)}")
    problems = check(a.data, require=require, checksums=a.checksums)
    for p in problems:
        print(f"FAIL: {p}")
    if problems:
        print(f"{len(problems)} problem(s). Delete the offending files (or re-run scripts/download_data.py).")
        return 1
    have = installed(a.data)
    print(f"OK: {a.data} holds only participant data (installed: {', '.join(have)}).")
    if "val_inputs" not in have:
        print(f"Note: {VAL_NOT_YET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
