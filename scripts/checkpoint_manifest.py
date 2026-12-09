#!/usr/bin/env python3
"""List, hash and verify every file under the checkpoint store.

Write mode (default) walks the checkpoint root, following the top-level
``checkpoints`` symlink, and records for every regular file its POSIX relative
path, size and SHA-256. Entries are sorted by path. The manifest carries totals
and ``listing_sha256``, the SHA-256 of the canonical listing text
``"<sha256>  <size>  <path>\\n"`` per file, so a single digest pins the whole tree.

Check mode (``--check``) re-hashes the tree against the manifest and reports
modified, missing and extra files. The exit status is nonzero on any problem.

The checkpoint tree is only ever opened for reading. This script never writes,
renames or deletes anything under the root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "checkpoints"
DEFAULT_OUT = ROOT / "campaign" / "CHECKPOINT_MANIFEST.json"
SCHEMA = "bhna-checkpoint-manifest-v1"
GENERATOR = "scripts/checkpoint_manifest.py"
_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in binary chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def list_files(root: Path) -> dict[str, Path]:
    """Map POSIX relative path to absolute path for every regular file under ``root``.

    ``root`` may itself be a symlink; os.walk follows it, and nested symlinked
    directories are followed too. A dangling file symlink is an error.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"checkpoint root is not a directory: {root}")
    found: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if not full.is_file():
                raise FileNotFoundError(f"not a regular file (dangling link?): {full}")
            rel = full.relative_to(root).as_posix()
            found[rel] = full
    return dict(sorted(found.items()))


def listing_text(files: Sequence[Mapping[str, Any]]) -> str:
    """Canonical listing text whose SHA-256 is the manifest's ``listing_sha256``."""
    return "".join(f"{f['sha256']}  {f['size']}  {f['path']}\n"
                   for f in sorted(files, key=lambda f: f["path"]))


def listing_sha256(files: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(listing_text(files).encode("utf-8")).hexdigest()


def build_manifest(root: Path) -> dict[str, Any]:
    """Hash every file under ``root`` and return the manifest mapping (no file writes)."""
    files: list[dict[str, Any]] = []
    for rel, full in list_files(root).items():
        files.append({"path": rel, "size": full.stat().st_size, "sha256": sha256_file(full)})
    return {
        "schema": SCHEMA,
        "generator": GENERATOR,
        "root": Path(root).name,
        "file_count": len(files),
        "total_bytes": sum(f["size"] for f in files),
        "listing_sha256": listing_sha256(files),
        "files": files,
    }


def write_manifest(manifest: Mapping[str, Any], out: Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_manifest(root: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Re-hash ``root`` against ``manifest``. Read-only on the tree."""
    expected = {f["path"]: f for f in manifest["files"]}
    actual = list_files(root)
    modified: list[dict[str, Any]] = []
    missing: list[str] = []
    for rel, entry in expected.items():
        full = actual.get(rel)
        if full is None:
            missing.append(rel)
            continue
        size = full.stat().st_size
        digest = sha256_file(full)
        if size != entry["size"] or digest != entry["sha256"]:
            modified.append({"path": rel, "expected_sha256": entry["sha256"], "actual_sha256": digest,
                             "expected_size": entry["size"], "actual_size": size})
    extra = [rel for rel in actual if rel not in expected]
    integrity_ok = listing_sha256(manifest["files"]) == manifest.get("listing_sha256")
    return {
        "checked": len(expected),
        "modified": modified,
        "missing": missing,
        "extra": extra,
        "manifest_listing_ok": integrity_ok,
        "ok": integrity_ok and not (modified or missing or extra),
    }


def _print_report(report: Mapping[str, Any]) -> None:
    print(f"checked {report['checked']} manifest entries")
    if not report["manifest_listing_ok"]:
        print("PROBLEM manifest listing_sha256 does not match its file entries (manifest edited?)")
    for item in report["modified"]:
        print(f"MODIFIED {item['path']} expected sha256={item['expected_sha256']} "
              f"size={item['expected_size']} actual sha256={item['actual_sha256']} size={item['actual_size']}")
    for rel in report["missing"]:
        print(f"MISSING {rel}")
    for rel in report["extra"]:
        print(f"EXTRA {rel}")
    print("OK: checkpoint tree matches the manifest" if report["ok"] else "FAIL: checkpoint tree differs from the manifest")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Write or check the checkpoint manifest (read-only on checkpoints/).")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="checkpoint root (default: checkpoints/)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="manifest path (default: campaign/CHECKPOINT_MANIFEST.json)")
    p.add_argument("--check", action="store_true", help="re-hash the tree and compare with the manifest; write nothing")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.check:
            if not args.out.is_file():
                print(f"no manifest at {args.out}; run scripts/checkpoint_manifest.py first", file=sys.stderr)
                return 2
            report = check_manifest(args.root, load_manifest(args.out))
            _print_report(report)
            return 0 if report["ok"] else 1
        manifest = build_manifest(args.root)
        write_manifest(manifest, args.out)
        print(f"wrote {args.out}: {manifest['file_count']} files, {manifest['total_bytes']} bytes, "
              f"listing_sha256={manifest['listing_sha256']}")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
