"""Export replay fixtures from completed ThyRG workflow cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPLAY_FILES = {
    "preprocess": ("image_infos", "preprocess.json"),
    "plan": ("diagnostic_plan", "plan.json"),
    "execute_plan": ("tool_results", "execute_plan.json"),
    "generate_report": ("report_final", "generate_report.json"),
}


def export_replay_fixture(case_dir: str | Path, output_dir: str | Path, overwrite: bool = True) -> dict[str, Any]:
    case_dir = Path(case_dir)
    output_dir = Path(output_dir)
    state_path = case_dir / "state.json"
    if not state_path.exists():
        raise FileNotFoundError(str(state_path))

    state = _read_json(state_path)
    case_id = str(state.get("case_id") or case_dir.name)
    output_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    for name, (state_key, filename) in REPLAY_FILES.items():
        target = output_dir / filename
        if target.exists() and not overwrite:
            raise FileExistsError(str(target))
        _write_json(target, state.get(state_key))
        files[name] = filename

    manifest = {
        "format": "thyrg-replay-fixture-v1",
        "source_case_id": case_id,
        "source_case_dir": str(case_dir),
        "input_images": list(state.get("input_images") or []),
        "files": files,
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export ThyRG replay fixture from a completed case directory")
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = export_replay_fixture(
        case_dir=args.case_dir,
        output_dir=args.output_dir,
        overwrite=not args.no_overwrite,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return data


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(data), f, ensure_ascii=False, indent=2)
    temp_path.replace(path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


if __name__ == "__main__":
    raise SystemExit(main())
