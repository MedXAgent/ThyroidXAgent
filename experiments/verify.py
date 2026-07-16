"""Verify public experiment assets and an optional private reproduction bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from experiments.common.config import load_reproduction_config
from experiments.common.io import read_csv, read_json, sha256_file, write_json
from experiments.zeroshot.matrix import validate_matrix
from thyrgagent.report_profiles import ReportProfileRegistry


def verify_public(config) -> list[dict[str, Any]]:
    manifest = read_json(config.public_path("manifests/reproduction_artifacts.json"))
    checks: list[dict[str, Any]] = []
    for item in manifest["public_authority"]:
        path = config.public_path(item["path"])
        actual = sha256_file(path) if path.is_file() else ""
        checks.append(
            {
                "name": item["path"],
                "scope": "public",
                "ok": path.is_file() and actual == item["sha256"],
                "expected": item["sha256"],
                "actual": actual,
            }
        )

    selected_ids = config.public_path("manifests/zjh_ts_150_report_ids.txt")
    ids = [line.strip() for line in selected_ids.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    checks.append(
        {
            "name": "ZJH-TS fixed report IDs",
            "scope": "public",
            "ok": len(ids) == 150 and len(set(ids)) == 150,
            "expected": 150,
            "actual": len(ids),
        }
    )
    final_rows = read_csv(config.public_path("tables/authority/final_results.csv"))
    checks.append(
        {
            "name": "final authority rows",
            "scope": "public",
            "ok": len(final_rows) == 39,
            "expected": 39,
            "actual": len(final_rows),
        }
    )
    profiles = ReportProfileRegistry().list_profiles()
    checks.append(
        {
            "name": "report template profiles",
            "scope": "public",
            "ok": all(item["installed"] for item in profiles),
            "expected": [item["name"] for item in profiles],
            "actual": [item["name"] for item in profiles if item["installed"]],
        }
    )
    matrix_errors = validate_matrix()
    checks.append(
        {
            "name": "final zero-shot model matrix",
            "scope": "public",
            "ok": not matrix_errors,
            "expected": "SMU-HMC=8, KMVE=7, ZJH-TS=8",
            "actual": "valid" if not matrix_errors else "; ".join(matrix_errors),
        }
    )
    return checks


def verify_private(config) -> list[dict[str, Any]]:
    manifest = read_json(config.public_path("manifests/reproduction_artifacts.json"))
    checks: list[dict[str, Any]] = []
    for item in manifest["private_required"]:
        path = config.private_path(item["path"])
        kind = item["kind"]
        expected = item.get("count")
        if kind == "file":
            actual = int(path.is_file())
            ok = path.is_file()
        elif kind == "json_dir":
            actual = len(list(path.glob("*.json"))) if path.is_dir() else 0
            ok = path.is_dir() and actual == expected
        elif kind == "csv_dir":
            actual = len(list(path.glob("*.csv"))) if path.is_dir() else 0
            ok = path.is_dir() and (expected is None or actual == expected)
        else:
            actual = 0
            ok = False
        checks.append(
            {
                "name": item["path"],
                "scope": "private",
                "ok": ok,
                "expected": expected if expected is not None else 1,
                "actual": actual,
            }
        )
    return checks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--scope", choices=["public", "private", "all"], default="all")
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_reproduction_config(args.config)
    checks: list[dict[str, Any]] = []
    if args.scope in {"public", "all"}:
        checks.extend(verify_public(config))
    if args.scope in {"private", "all"}:
        checks.extend(verify_private(config))
    for check in checks:
        status = "OK" if check["ok"] else "FAIL"
        print(f"[{status}] {check['scope']}: {check['name']} ({check['actual']}/{check['expected']})")
    payload = {
        "ok": all(check["ok"] for check in checks),
        "data_root": str(config.data_root),
        "output_root": str(config.output_root),
        "checks": checks,
    }
    if args.output:
        write_json(args.output.resolve(), payload)
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
