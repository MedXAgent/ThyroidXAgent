"""Pluggable adapters for structured-evidence-to-report template profiles."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol


DEFAULT_REPORT_TEMPLATE_PROFILE = "default"


class ReportProfileError(ValueError):
    """Raised when a report template profile is unknown or incomplete."""


@dataclass(frozen=True)
class ReportTemplateProfile:
    name: str
    label: str
    center_scope: str
    description: str
    output_style: str
    exact_profile: bool = True


PROFILE_DEFINITIONS = {
    "default": ReportTemplateProfile(
        name="default",
        label="Default",
        center_scope="SMU-HMC / ZJH-TS",
        description="Default findings and impression generation with clause-level impression retrieval.",
        output_style="Structured findings plus ultrasound impression",
    ),
    "KMVE": ReportTemplateProfile(
        name="KMVE",
        label="KMVE",
        center_scope="KMVE",
        description="KMVE findings style: slot templates built from KMVE training reports and filled from tool evidence.",
        output_style="KMVE-style findings text",
    ),
}


class _ProfileAdapter(Protocol):
    def generate(self, context: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Generate one report and observable retrieval debug data."""


class ReportProfileRegistry:
    """Load independent finalized generators behind one stable profile name."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else default_report_profile_root()
        self._adapters: dict[str, _ProfileAdapter] = {}

    def generate(
        self,
        context: dict[str, Any],
        profile: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        name = normalize_report_template_profile(profile)
        adapter = self._adapters.get(name)
        if adapter is None:
            adapter = self._build_adapter(name)
            self._adapters[name] = adapter
        report, debug = adapter.generate(_normalize_context(context))
        return report, {"profile": name, **(debug or {})}

    def list_profiles(self) -> list[dict[str, Any]]:
        return list_report_template_profiles(self.root)

    def _build_adapter(self, name: str) -> _ProfileAdapter:
        if name == "default":
            return _DefaultReportAdapter(self.root / name)
        if name == "KMVE":
            return _KMVEReportAdapter(self.root / name)
        raise ReportProfileError(f"unsupported report template profile: {name}")


def normalize_report_template_profile(profile: str | None) -> str:
    name = (profile or DEFAULT_REPORT_TEMPLATE_PROFILE).strip()
    if name not in PROFILE_DEFINITIONS:
        supported = ", ".join(PROFILE_DEFINITIONS)
        raise ReportProfileError(f"unsupported report template profile: {name}; supported: {supported}")
    return name


def list_report_template_profiles(root: str | Path | None = None) -> list[dict[str, Any]]:
    profile_root = Path(root) if root else default_report_profile_root()
    rows = []
    for name, definition in PROFILE_DEFINITIONS.items():
        required = _required_files(profile_root, name)
        rows.append(
            {
                **asdict(definition),
                "default": name == DEFAULT_REPORT_TEMPLATE_PROFILE,
                "installed": all(path.is_file() for path in required),
                "required_files": [str(path.relative_to(profile_root)) for path in required],
            }
        )
    return rows


def default_report_profile_root() -> Path:
    return Path(__file__).resolve().parents[1] / "report_profiles"


class _DefaultReportAdapter:
    def __init__(self, root: Path):
        required = _required_files(root.parent, "default")
        _require_files("default", required)
        self.module = _load_module("thyrg_default", root / "code" / "generate_report.py")
        import jieba

        jieba.load_userdict(str(root / "assets" / "key_technical_words.txt"))
        if hasattr(self.module, "_JIEBA_INITIALIZED"):
            self.module._JIEBA_INITIALIZED = True
        banks = root / "banks"
        self.template_bank = _read_json(banks / "template_bank_v5.json")
        self.nodule_bank = _read_json(banks / "nodule_template_bank_v6.json")
        self.impression_bank = _read_json(banks / "impression_template_bank.json")
        self.impression_clause_bank = _read_json(banks / "impression_clause_bank.json")
        ranges = root / "assets" / "gland_plausible_ranges.json"
        self.plausible_ranges = _read_json(ranges).get("ranges_mm") if ranges.is_file() else None

    def generate(self, context: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        # The report itself is always generated with the legacy policy, which reproduces the published
        # reports exactly. The safety review is attached alongside it for the Review Dashboard.
        report, debug = self.module.build_report(
            copy.deepcopy(context),
            self.template_bank,
            self.nodule_bank,
            self.impression_bank,
            self.impression_clause_bank,
            use_template_imp=True,
        )
        debug = debug if isinstance(debug, dict) else {}
        if _safety_review_enabled():
            debug = {**debug, "safety": self._safety_review(context)}
        return report, debug

    def _safety_review(self, context: dict[str, Any]) -> dict[str, Any]:
        """Safety-policy draft with sentence-level review marks (see thyrgagent.safety_review)."""
        if not self.plausible_ranges:
            return {"error": "safety review unavailable: assets/gland_plausible_ranges.json is missing"}
        try:
            from thyrgagent.safety_review import annotate

            ctx = copy.deepcopy(context)
            text, debug = self.module.build_report(
                ctx,
                self.template_bank,
                self.nodule_bank,
                self.impression_bank,
                self.impression_clause_bank,
                use_template_imp=True,
                policy="safety",
                plausible=self.plausible_ranges,
            )
            return annotate(ctx, text, debug, self.module)
        except Exception as exc:  # the safety view must never block the report itself
            return {"error": f"safety review failed: {type(exc).__name__}: {exc}"}


_KMVE_IMPORT_LOCK = threading.Lock()


class _KMVEReportAdapter:
    def __init__(self, root: Path):
        required = _required_files(root.parent, "KMVE")
        _require_files("KMVE", required)
        code_root = root / "code"
        with _KMVE_IMPORT_LOCK:
            previous = sys.modules.get("build_template_bank")
            builder = _load_module("build_template_bank", code_root / "build_template_bank.py")
            sys.modules["build_template_bank"] = builder
            try:
                self.module = _load_module("thyrg_KMVE", code_root / "generate_report.py")
            finally:
                if previous is None:
                    sys.modules.pop("build_template_bank", None)
                else:
                    sys.modules["build_template_bank"] = previous
        self.template_bank = _read_json(root / "banks" / "template_bank.json")

    def generate(self, context: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        report, debug = self.module.build_report_kmve(context, self.template_bank)
        return report, debug if isinstance(debug, dict) else {}


def _required_files(profile_root: Path, name: str) -> list[Path]:
    root = profile_root / name
    if name == "default":
        return [
            root / "code" / "generate_report.py",
            root / "banks" / "template_bank_v5.json",
            root / "banks" / "nodule_template_bank_v6.json",
            root / "banks" / "impression_template_bank.json",
            root / "banks" / "impression_clause_bank.json",
            root / "assets" / "key_technical_words.txt",
        ]
    if name == "KMVE":
        return [
            root / "code" / "build_template_bank.py",
            root / "code" / "generate_report.py",
            root / "banks" / "template_bank.json",
        ]
    return []


def _safety_review_enabled() -> bool:
    """The safety review is computed by default; set THYRG_SAFETY_REVIEW=0 to skip it."""
    return os.environ.get("THYRG_SAFETY_REVIEW", "1").strip().lower() not in ("0", "false", "no", "off")


def _require_files(profile: str, paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ReportProfileError(f"report template profile {profile} is incomplete: {', '.join(missing)}")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to load report profile module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ReportProfileError(f"report template bank must be a JSON object: {path}")
    return value


def _normalize_context(context: dict[str, Any]) -> dict[str, Any]:
    normalized = _to_plain(dict(context or {}))
    fusion = normalized.get("fusion_result")
    if isinstance(fusion, str):
        try:
            fusion = json.loads(fusion)
        except Exception:
            try:
                fusion = ast.literal_eval(fusion)
            except Exception:
                fusion = {}
        normalized["fusion_result"] = fusion if isinstance(fusion, dict) else {}
    return normalized


def _to_plain(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return _to_plain(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value
