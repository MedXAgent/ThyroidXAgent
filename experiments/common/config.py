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
    structured_evidence: str
    report_profile: str


DATASET_SPECS: dict[str, DatasetSpec] = {
    "smu_hmc": DatasetSpec(
        key="smu_hmc",
        label="SMU-HMC",
        expected_count=400,
        structured_evidence="inputs/structured_diagnostic_evidence/smu_hmc",
        report_profile="default",
    ),
    "kmve": DatasetSpec(
        key="kmve",
        label="KMVE",
        expected_count=492,
        structured_evidence="inputs/structured_diagnostic_evidence/kmve",
        report_profile="KMVE",
    ),
    "zjh_ts": DatasetSpec(
        key="zjh_ts",
        label="ZJH-TS",
        expected_count=150,
        structured_evidence="inputs/structured_diagnostic_evidence/zjh_ts",
        report_profile="default",
    ),
}

DATASET_ALIASES = {
    "smu-hmc": "smu_hmc",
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

    def data_path(self, relative: str | Path) -> Path:
        return _resolve_relative(self.data_root, relative)

    def output_path(self, relative: str | Path) -> Path:
        return _resolve_relative(self.output_root, relative)

    def structured_evidence_dir(self, key: str) -> Path:
        return self.data_path(self.dataset(key).structured_evidence)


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
        data_value or EXPERIMENTS_ROOT / "inputs",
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
