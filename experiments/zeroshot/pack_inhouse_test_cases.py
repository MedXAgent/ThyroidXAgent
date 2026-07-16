"""Pack the SMU-HMC test cases into a compact relocatable image tree."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Iterable
from pathlib import Path


def load_rel_paths(test_set: Path) -> list[str]:
    data = json.loads(test_set.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError(f"expected a list in {test_set}")
    paths: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"item {index} is not an object")
        rel_path = str(item.get("rel_path", "")).strip().replace("\\", "/")
        if not rel_path:
            raise ValueError(f"item {index} has no rel_path")
        if rel_path not in seen:
            seen.add(rel_path)
            paths.append(rel_path)
    return paths


def safe_case_paths(source_root: Path, pack_dir: Path, rel_paths: Iterable[str]):
    source_root = source_root.resolve()
    pack_dir = pack_dir.resolve()
    for rel_path in rel_paths:
        source = (source_root / rel_path).resolve()
        destination = (pack_dir / rel_path).resolve()
        try:
            source.relative_to(source_root)
            destination.relative_to(pack_dir)
        except ValueError as exc:
            raise ValueError(f"unsafe rel_path {rel_path!r}") from exc
        yield rel_path, source, destination


def copy_cases(source_root: Path, test_set: Path, pack_dir: Path, overwrite: bool) -> tuple[int, list[str]]:
    pack_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(test_set, pack_dir / test_set.name)
    copied = 0
    missing: list[str] = []
    for rel_path, source, destination in safe_case_paths(source_root, pack_dir, load_rel_paths(test_set)):
        if not source.is_dir():
            missing.append(rel_path)
            continue
        if destination.exists() and overwrite:
            shutil.rmtree(destination)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, destination)
        copied += 1
    (pack_dir / "missing_cases.txt").write_text("\n".join(missing), encoding="utf-8")
    return copied, missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--test-set", type=Path, required=True)
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    copied, missing = copy_cases(args.source_root, args.test_set, args.pack_dir, args.overwrite)
    print(f"packed={copied} missing={len(missing)} output={args.pack_dir}")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
