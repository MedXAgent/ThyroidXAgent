"""Verify public experiment code assets and report profiles."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from experiments.common.config import load_reproduction_config
from experiments.common.io import write_json
from experiments.zeroshot.matrix import validate_matrix
from thyrgagent.report_profiles import ReportProfileRegistry


def verify_public(config) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_reproduction_config(args.config)
    checks = verify_public(config)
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
