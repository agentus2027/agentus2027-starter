"""Download and install the AgentUS 2027 participant data.

    python scripts/download_data.py --archive-dir ~/Downloads --sha256 train=<hex>   # main route
    python scripts/download_data.py --archive-dir ~/Downloads --packages train       # only the train package
    python scripts/download_data.py --url train=<direct link> --sha256 train=<hex>   # direct links only

The packages are hosted on Google Drive: download them in a browser, then use ``--archive-dir``. For
large files Drive answers a script with an HTML confirmation page, which is refused here.

By default every package that is released (a link in ``packages.json`` / ``--url``, or with
``--archive-dir`` an archive in that folder) is installed. During the training phase only ``train``
is released; ``val_inputs`` follows at the start of the validation phase.

Steps, for each package (``train``, ``val_inputs``):

1. download the archive (resumable, ``<downloads>/<file>.part``) or take it from ``--archive-dir``;
2. verify its SHA-256 against ``packages.json`` / ``--sha256`` (refused on mismatch);
3. extract it into a staging folder (members escaping the folder are refused);
4. verify the package's own ``CHECKSUMS.sha256``;
5. keep only what participants may hold (``scripts/datapolicy.py``): the ``train`` package and the
   validation INPUTS. Test data, labelled validation data and any ``reference_*`` / ``hidden`` /
   ``private`` / gold folder found in an archive are deleted; validation requests are reduced to
   ``request_id, instruction, input``;
6. install into ``<data>/train`` and ``<data>/val_inputs``, write ``<data>/official_splits.json``,
   then run ``check_data.py`` on the result.

Downloaded archives are deleted after a successful install unless ``--keep-archives`` (never kept
when they contained files that are not part of the participant release). Archives passed with
``--archive-dir`` are yours and are not deleted.

Use of the data is governed by the signed Data Usage Agreement. The official splits are mandatory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_data  # noqa: E402
from datapolicy import (PACKAGES, VAL_INPUT_KEYS, VAL_META_COLUMNS, VAL_REQUEST_KEYS,  # noqa: E402
                        forbidden_reason)

PLACEHOLDER_PREFIX = "TODO"
CHUNK = 1 << 20
PROGRESS_FILES = 2000
PROGRESS_SECONDS = 5.0
# Text files are split on "\n" only: str.splitlines() also splits on U+2028 / U+0085 inside an instruction.


class DataError(RuntimeError):
    pass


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


# ----------------------------------------------------------------------------- helpers

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def is_placeholder(value: str | None) -> bool:
    return not value or value.startswith(PLACEHOLDER_PREFIX)


def load_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for name in PACKAGES:
        if name not in cfg.get("packages", {}):
            raise DataError(f"{path}: package {name!r} missing")
    return cfg


def download(url: str, out: Path, tries: int = 5, wait: float = 10.0) -> Path:
    """Resumable GET into ``out`` (via ``out.part``). Works with http(s):// and file:// URLs."""
    if out.exists():
        print(f"  [skip] {out.name} already downloaded")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "agentus2027-starter"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                status = getattr(r, "status", None)
                ctype = r.headers.get("Content-Type", "") or ""
                if "text/html" in ctype:
                    raise DataError(f"{url} answered with an HTML page, not the archive (Google Drive "
                                    "confirmation page, or an expired or login-protected link). Download it in a "
                                    "browser and use --archive-dir.")
                resume = have and status == 206
                with open(part, "ab" if resume else "wb") as f:
                    for block in iter(lambda: r.read(CHUNK), b""):
                        f.write(block)
            part.replace(out)
            print(f"  [ok] {out.name}")
            return out
        except DataError:
            raise
        except OSError as e:  # URLError, HTTPError, timeouts
            print(f"  [{out.name}] {e}; retry {attempt}/{tries}", flush=True)
            if attempt < tries:
                time.sleep(wait)
    raise DataError(f"{out.name}: download failed; re-run to resume")


def verify_archive(path: Path, expected: str | None, allow_unpinned: bool) -> str:
    print(f"  computing the SHA-256 of {path.name} ({path.stat().st_size / 1e9:.1f} GB) ...", flush=True)
    got = sha256_file(path)
    if is_placeholder(expected):
        if not allow_unpinned:
            raise DataError(f"{path.name}: no SHA-256 configured (packages.json or --sha256). The organisers "
                            f"publish it with the link. Computed: {got}. Use --allow-unpinned to accept it.")
        print(f"  WARNING: {path.name} not verified (no pinned SHA-256); computed {got}")
        return got
    if got.lower() != expected.lower():
        raise DataError(f"{path.name}: SHA-256 mismatch (expected {expected}, got {got}); "
                        "delete the file and download it again")
    print(f"  [sha256 ok] {path.name}")
    return got


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract a zip, refusing absolute paths, drive letters and '..' components."""
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        for info in infos:
            name = info.filename.replace("\\", "/")
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
                raise DataError(f"{archive.name}: unsafe member path {info.filename!r}; archive refused")
            target = (dest / Path(*p.parts)).resolve() if p.parts else root
            if target != root and root not in target.parents:
                raise DataError(f"{archive.name}: member {info.filename!r} escapes the folder; archive refused")
        files = [info for info in infos if not info.is_dir()]
        print(f"  extracting {len(files)} files of {archive.name} into {dest} ...", flush=True)
        progress = FileProgress("extracted", len(files))
        done = 0
        for info in infos:
            z.extract(info, dest)
            if not info.is_dir():
                done += 1
                progress.update(done)


def find_package_roots(staging: Path, expected: str) -> dict[str, Path]:
    """Folders holding a package (they contain tasks.json), keyed by folder name. A flat archive
    (tasks.json at its root) is the expected package."""
    roots = {}
    for tj in sorted(staging.rglob("tasks.json")):
        d = tj.parent
        name = expected if d == staging else d.name
        roots.setdefault(name, d)
    return roots


def read_checksums(pkg: Path) -> dict[str, str]:
    ck = pkg / "CHECKSUMS.sha256"
    out = {}
    if not ck.is_file():
        return out
    for line in ck.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            digest, rel = line.split(None, 1)
            out[rel.strip().lstrip("*")] = digest
    return out


def verify_package_checksums(pkg: Path, name: str) -> int:
    sums = read_checksums(pkg)
    if not sums:
        print(f"  WARNING: {name}: no CHECKSUMS.sha256 in the package")
        return 0
    print(f"  verifying the SHA-256 of {len(sums)} files of {name} ...", flush=True)
    bad = []
    progress = FileProgress("verified", len(sums))
    for done, (rel, digest) in enumerate(sums.items(), 1):
        f = pkg / rel
        if not f.is_file():
            bad.append(f"missing {rel}")
        elif sha256_file(f) != digest:
            bad.append(f"corrupt {rel}")
        progress.update(done)
    if bad:
        raise DataError(f"{name}: CHECKSUMS.sha256 failed for {len(bad)} file(s), e.g. {bad[:5]}")
    print(f"  [checksums ok] {name}: {len(sums)} files")
    return len(sums)


def strip_package(pkg: Path, name: str) -> list[str]:
    """Delete every file the participant release must not contain; return what was removed."""
    removed = []
    for f in sorted(p for p in pkg.rglob("*") if p.is_file() or p.is_symlink()):
        rel = f.relative_to(pkg).parts
        why = forbidden_reason(name, rel)
        if why:
            removed.append(f"{name}/{'/'.join(rel)} ({why})")
            f.unlink()
    for d in sorted((p for p in pkg.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()
    if name == "val_inputs":
        removed += _strip_val_requests(pkg)
        removed += _strip_val_meta(pkg)
    return removed


def _strip_val_requests(pkg: Path) -> list[str]:
    path = pkg / "requests.jsonl"
    if not path.is_file():
        return []
    dropped = set()
    lines = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        rec = json.loads(line)
        dropped |= set(rec) - set(VAL_REQUEST_KEYS)
        inp = rec.get("input") or {}
        dropped |= {f"input.{k}" for k in set(inp) - set(VAL_INPUT_KEYS)}
        clean = {k: rec[k] for k in VAL_REQUEST_KEYS if k in rec}
        clean["input"] = {k: inp[k] for k in VAL_INPUT_KEYS if k in inp}
        lines.append(json.dumps(clean, ensure_ascii=False))
    if dropped:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        return [f"val_inputs/requests.jsonl: field {k!r} removed" for k in sorted(dropped)]
    return []


def _strip_val_meta(pkg: Path) -> list[str]:
    path = pkg / "inputs_meta.csv"
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)
    extra = [c for c in cols if c not in VAL_META_COLUMNS]
    if not extra:
        return []
    keep = [c for c in cols if c in VAL_META_COLUMNS]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keep, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return [f"val_inputs/inputs_meta.csv: column {c!r} removed" for c in extra]


def rewrite_checksums(pkg: Path) -> None:
    """CHECKSUMS.sha256 listing exactly the files kept (rewritten files re-hashed)."""
    ck = pkg / "CHECKSUMS.sha256"
    old = read_checksums(pkg)
    lines = []
    for f in sorted(p for p in pkg.rglob("*") if p.is_file() and p != ck):
        rel = f.relative_to(pkg).as_posix()
        digest = sha256_file(f) if rel not in old or rel in ("requests.jsonl", "inputs_meta.csv") else old[rel]
        lines.append(f"{digest}  {rel}")
    ck.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_official_splits(data: Path) -> Path:
    splits = {"_note": "Official AgentUS 2027 splits. Mandatory: train only on 'train'; 'val' is for "
                       "validation and the validation leaderboard. No other split may be used."}
    tr = data / "train"
    case_ids, inputs = set(), set()
    for line in (tr / "instructions.jsonl").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            rec = json.loads(line)
            if rec.get("case_id"):
                case_ids.add(rec["case_id"])
            inputs.add(rec["input"]["path"])
    splits["train"] = {"case_ids": sorted(case_ids), "inputs": sorted(inputs)}
    val_file = data / "val_inputs" / "requests.jsonl"
    if val_file.is_file():
        val_req, val_inputs = [], set()
        for line in val_file.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                rec = json.loads(line)
                val_req.append(rec["request_id"])
                val_inputs.add(rec["input"]["path"])
        splits["val"] = {"request_ids": val_req, "inputs": sorted(val_inputs)}
    out = data / "official_splits.json"
    out.write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8")
    return out


def released(cfg: dict, urls: dict, archive_dir: Path | None) -> list[str]:
    """Packages that can be installed now: archive present (``--archive-dir``) or a real link."""
    out = []
    for name in PACKAGES:
        spec = cfg["packages"][name]
        if archive_dir:
            if (archive_dir / spec["file"]).is_file():
                out.append(name)
        elif not is_placeholder(urls.get(name, spec.get("url"))):
            out.append(name)
    return out


# ----------------------------------------------------------------------------- install

def install_archive(archive: Path, name: str, data: Path, staging_root: Path) -> dict:
    """Extract ``archive``, keep only the participant part, move package ``name`` into ``data/name``."""
    staging = staging_root / f"_staging_{name}"
    if staging.exists():
        shutil.rmtree(staging)
    log = {"archive": archive.name, "removed": [], "discarded_packages": []}
    try:
        safe_extract(archive, staging)
        roots = find_package_roots(staging, name)
        if name not in roots:
            raise DataError(f"{archive.name}: no {name!r} package inside (found {sorted(roots) or 'none'})")
        pkg = roots[name]
        verify_package_checksums(pkg, name)
        log["removed"] = strip_package(pkg, name)
        for r in log["removed"][:20]:
            print(f"  deleted {r}")
        if len(log["removed"]) > 20:
            print(f"  ... {len(log['removed']) - 20} more deleted")
        rewrite_checksums(pkg)
        dest = data / name
        if dest.exists():
            shutil.rmtree(dest)
        data.mkdir(parents=True, exist_ok=True)
        shutil.move(str(pkg), str(dest))
        # whatever is left in staging (labelled val, test, reference_*, ...) is never installed
        if staging.exists():
            left = sorted({"/".join(p.relative_to(staging).parts[:2]) for p in staging.rglob("*") if p.is_file()})
            for other in left:
                log["discarded_packages"].append(other)
                print(f"  deleted {other!r} found in {archive.name} (not part of the participant release)")
    finally:
        if staging.exists():
            shutil.rmtree(staging)  # everything not moved (test, reference, labelled val) goes here
    log["clean"] = not log["removed"] and not log["discarded_packages"]
    return log


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=HERE / "packages.json")
    ap.add_argument("--data", type=Path, default=Path("data"), help="install folder (default: data)")
    ap.add_argument("--downloads", type=Path, default=Path("downloads"), help="archive cache (default: downloads)")
    ap.add_argument("--archive-dir", type=Path, help="use archives already downloaded into this folder")
    ap.add_argument("--packages", help="subset of train,val_inputs (default: every released package)")
    ap.add_argument("--url", action="append", default=[], metavar="PKG=URL")
    ap.add_argument("--sha256", action="append", default=[], metavar="PKG=HEX")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="accept an archive without a configured SHA-256 (prints the computed one)")
    ap.add_argument("--keep-archives", action="store_true")
    a = ap.parse_args(argv)

    try:
        cfg = load_config(a.config)
        urls = dict(kv.split("=", 1) for kv in a.url)
        shas = dict(kv.split("=", 1) for kv in a.sha256)
        if a.packages:
            wanted = [p.strip() for p in a.packages.split(",") if p.strip()]
        else:
            wanted = released(cfg, urls, a.archive_dir)
            if not wanted:
                raise DataError("no archive found: download agentus2027_train.zip / agentus2027_val_inputs.zip from "
                                "the shared Google Drive folder and pass that folder with --archive-dir")
            print(f"packages: {', '.join(wanted)}")
        for p in wanted:
            if p not in PACKAGES:
                raise DataError(f"unknown package {p!r}; participants receive only {', '.join(PACKAGES)}")
        logs = {}
        for name in wanted:
            spec = cfg["packages"][name]
            print(f"{name}:", flush=True)
            if a.archive_dir:
                archive = a.archive_dir / spec["file"]
                if not archive.is_file():
                    raise DataError(f"{archive} not found")
                ours = False
            else:
                url = urls.get(name, spec.get("url"))
                if is_placeholder(url):
                    raise DataError(f"no download link for {name!r} yet: fill scripts/packages.json, pass "
                                    f"--url {name}=<link>, or download {spec['file']} and use --archive-dir")
                archive = download(url, a.downloads / spec["file"])
                ours = True
            verify_archive(archive, shas.get(name, spec.get("sha256")), a.allow_unpinned)
            log = install_archive(archive, name, a.data, a.downloads)
            logs[name] = log
            if ours and (not a.keep_archives or not log["clean"]):
                archive.unlink()
                print(f"  deleted archive {archive}")
            elif not log["clean"]:
                print(f"  WARNING: {archive} contains files that are not part of the participant release; "
                      "delete it")
        if (a.data / "train" / "instructions.jsonl").is_file():
            write_official_splits(a.data)
        prev = {}
        log_path = a.data / "DOWNLOAD_LOG.json"
        if log_path.is_file():
            prev = json.loads(log_path.read_text(encoding="utf-8"))
        prev.update(logs)
        log_path.write_text(json.dumps(prev, indent=1) + "\n", encoding="utf-8")
    except DataError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    problems = check_data.check(a.data, require=tuple(p for p in PACKAGES if (a.data / p).is_dir()))
    if problems:
        for p in problems:
            print(f"CHECK FAILED: {p}", file=sys.stderr)
        return 1
    print(f"Data ready in {a.data} (check_data: OK)")
    if not (a.data / "val_inputs").is_dir():
        print("val_inputs not installed yet: it is released at the start of the validation phase; "
              "re-run with --packages val_inputs then.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
