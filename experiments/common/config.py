"""Portable path and dataset configuration for the experiment release."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    label: str
    expected_count: int
    phase1_contexts: str
    report_profile: str
    selected_ids: str | None = None


DATASET_SPECS: dict[str, DatasetSpec] = {
    "inhouse": DatasetSpec(
        key="inhouse",
        label="SMU-HMC",
        expected_count=400,
        phase1_contexts="inputs/phase1_contexts/inhouse",
        report_profile="default",
    ),
    "kmve": DatasetSpec(
        key="kmve",
        label="KMVE",
        expected_count=492,
        phase1_contexts="inputs/phase1_contexts/kmve",
        report_profile="KMVE",
    ),
    "center353": DatasetSpec(
        key="center353",
        label="ZJH-TS-159",
        expected_count=159,
        phase1_contexts="inputs/phase1_contexts/center353",
        report_profile="default",
    ),
    "zjh_ts": DatasetSpec(
        key="zjh_ts",
        label="ZJH-TS",
        expected_count=150,
        phase1_contexts="inputs/phase1_contexts/center353",
        report_profile="default",
        selected_ids="manifests/zjh_ts_150_report_ids.txt",
    ),
}

DATASET_ALIASES = {
    "smu-hmc": "inhouse",
    "smu_hmc": "inhouse",
    "in-house": "inhouse",
    "center353_159": "center353",
    "center353-159": "center353",
    "center353_150": "zjh_ts",
    "center353-150": "zjh_ts",
    "zjh-ts": "zjh_ts",
}


@dataclass(frozen=True)
class ReproductionConfig:
    project_root: Path
    experiments_root: Path
    data_root: Path
    output_root: Path
    config_path: Path | None = None

    def dataset(self, key: str) -> DatasetSpec:
        normalized = DATASET_ALIASES.get(key.strip().lower(), key.strip().lower())
        try:
            return DATASET_SPECS[normalized]
        except KeyError as exc:
            choices = ", ".join(DATASET_SPECS)
            raise ValueError(f"unknown dataset {key!r}; choices: {choices}") from exc

    def private_path(self, relative: str | Path) -> Path:
        return _resolve_relative(self.data_root, relative)

    def public_path(self, relative: str | Path) -> Path:
        return _resolve_relative(self.experiments_root, relative)

    def output_path(self, relative: str | Path) -> Path:
        return _resolve_relative(self.output_root, relative)

    def phase1_dir(self, key: str) -> Path:
        return self.private_path(self.dataset(key).phase1_contexts)

    def selected_ids_path(self, key: str) -> Path | None:
        relative = self.dataset(key).selected_ids
        return self.public_path(relative) if relative else None


def load_reproduction_config(path: str | Path | None = None) -> ReproductionConfig:
    config_path = Path(path).expanduser().resolve() if path else None
    payload: dict[str, Any] = {}
    if config_path is not None:
        with config_path.open("r", encoding="utf-8-sig") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"experiment config must be a JSON object: {config_path}")
        payload = loaded

    data_value = payload.get("data_root") or os.environ.get("THYRG_EXPERIMENT_DATA_ROOT")
    output_value = payload.get("output_root") or os.environ.get("THYRG_EXPERIMENT_OUTPUT_ROOT")

    data_root = _resolve_config_path(
        data_value or PROJECT_ROOT / "private_repro",
        base=config_path.parent if config_path else PROJECT_ROOT,
    )
    output_root = _resolve_config_path(
        output_value or EXPERIMENTS_ROOT / "outputs",
        base=config_path.parent if config_path else PROJECT_ROOT,
    )
    return ReproductionConfig(
        project_root=PROJECT_ROOT,
        experiments_root=EXPERIMENTS_ROOT,
        data_root=data_root,
        output_root=output_root,
        config_path=config_path,
    )


def load_selected_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def _resolve_config_path(value: str | Path, *, base: Path) -> Path:
    expanded = os.path.expandvars(str(value))
    path = Path(expanded).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _resolve_relative(root: Path, relative: str | Path) -> Path:
    path = Path(relative)
    return path.resolve() if path.is_absolute() else (root / path).resolve()
