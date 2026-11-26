"""Pluggable adapters for structured-evidence-to-report template profiles."""

from __future__ import annotations

import ast
import copy
import importlib.util
import itertools
import json
import os
import re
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
        center_scope="SMU-HMC",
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
        corpus = discover_corpus_profiles().get(name)
        if corpus is not None:
            return load_corpus_profile_adapter(corpus["_root"], self.root / "default")
        raise ReportProfileError(f"unsupported report template profile: {name}")


def normalize_report_template_profile(profile: str | None) -> str:
    name = (profile or DEFAULT_REPORT_TEMPLATE_PROFILE).strip()
    if name not in PROFILE_DEFINITIONS:
        if name in discover_corpus_profiles():
            return name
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
    user_root = user_report_profile_root()
    for name, meta in discover_corpus_profiles(user_root).items():
        required = _corpus_required_files(meta["_root"])
        rows.append(
            {
                "name": name,
                "label": str(meta.get("label") or name),
                "center_scope": str(meta.get("center_scope") or "Imported corpus"),
                "description": str(meta.get("description") or ""),
                "output_style": str(meta.get("output_style") or ""),
                "exact_profile": False,
                "experimental": True,
                "default": False,
                "installed": all(path.is_file() for path in required),
                "required_files": [str(path.relative_to(user_root)) for path in required],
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


# ---------------------------------------------------------------------------------------------------------
# Experimental corpus profiles (thyrgagent.template_builder). A corpus profile is a directory in the user
# profile directory with profile.json (engine "default"), banks/ in the default bank format, assets/ and
# lexicon.json. It is generated by a private copy of the default generator module, so the built-in profiles
# and their module instances are not touched. No safety review is attached.
# ---------------------------------------------------------------------------------------------------------
_CORPUS_BANK_FILES = ("template_bank_v5.json", "nodule_template_bank_v6.json", "impression_template_bank.json",
                      "impression_clause_bank.json")
_CORPUS_SEQ = itertools.count()
_PLACEHOLDER_SPLIT = re.compile(r"(<[A-Z_0-9]+>)")


def user_report_profile_root() -> Path:
    """THYRG_USER_REPORT_PROFILE_DIR, else <THYRG_DATA_DIR>/report_profiles, else ./.thyrgagent/report_profiles."""
    explicit = os.environ.get("THYRG_USER_REPORT_PROFILE_DIR", "").strip()
    if explicit:
        return Path(explicit)
    data_dir = os.environ.get("THYRG_DATA_DIR", "").strip()
    return (Path(data_dir) if data_dir else Path.cwd() / ".thyrgagent") / "report_profiles"


def discover_corpus_profiles(root: str | Path | None = None) -> dict[str, dict[str, Any]]:
    profile_root = Path(root) if root else user_report_profile_root()
    found: dict[str, dict[str, Any]] = {}
    if not profile_root.is_dir():
        return found
    for path in sorted(profile_root.iterdir()):
        meta_path = path / "profile.json"
        if path.name.startswith(".") or not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        name = str(meta.get("name") or "")
        if name != path.name or name in PROFILE_DEFINITIONS or meta.get("engine") != "default":
            continue
        found[name] = {**meta, "_root": path}
    return found


def _corpus_required_files(root: Path) -> list[Path]:
    return [root / "profile.json", root / "assets" / "key_technical_words.txt"] + [root / "banks" / f for f in _CORPUS_BANK_FILES]


def load_corpus_profile_adapter(root: str | Path, default_root: str | Path | None = None) -> "_CorpusProfileAdapter":
    return _CorpusProfileAdapter(Path(root), Path(default_root) if default_root else default_report_profile_root() / "default")


class _CorpusProfileAdapter:
    def __init__(self, root: Path, default_root: Path):
        import jieba

        from thyrgagent.template_builder.lexicon import apply_lexicon

        _require_files(root.name, _corpus_required_files(root) + [default_root / "code" / "generate_report.py"])
        self.meta = _read_json(root / "profile.json")
        self.module = _load_module(f"thyrg_corpus_{root.name}_{next(_CORPUS_SEQ)}", default_root / "code" / "generate_report.py")
        tokenizer = jieba.Tokenizer()  # own tokenizer: the global jieba dictionary of the default profile is not changed
        tokenizer.load_userdict(str(root / "assets" / "key_technical_words.txt"))
        self.module._JIEBA_INITIALIZED = True
        self.module.tokenize_for_bank = _instance_tokenize_for_bank(self.module, tokenizer)
        lexicon_path = root / "lexicon.json"
        self.lexicon = _read_json(lexicon_path) if lexicon_path.is_file() else {}
        apply_lexicon(self.module, self.lexicon)
        if (self.meta.get("selection") or {}).get("count_aware"):  # set by template builder 0.4+; absent in older profiles
            from thyrgagent.template_builder.selection import apply_count_aware_selection

            apply_count_aware_selection(self.module)
        banks = root / "banks"
        self.template_bank = _read_json(banks / "template_bank_v5.json")
        types = self.template_bank.get("types") or {}
        # a corpus without e.g. measurement sentences: drop the empty type so the generator skips that sentence
        self.template_bank["types"] = {name: data for name, data in types.items() if (data or {}).get("entries")}
        self.nodule_bank = _read_json(banks / "nodule_template_bank_v6.json")
        self.impression_bank = _read_json(banks / "impression_template_bank.json")
        self.impression_clause_bank = _read_json(banks / "impression_clause_bank.json")
        self.sections = dict(self.meta.get("sections") or {})

    def generate(self, context: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        from thyrgagent.template_builder.lexicon import render

        report, debug = self.module.build_report(
            copy.deepcopy(context),
            self.template_bank,
            self.nodule_bank,
            self.impression_bank,
            self.impression_clause_bank,
            use_template_imp=True,
        )
        report = render(report, self.lexicon)
        if not self.sections.get("impression", True):
            report = report.split("\n\n超声提示：", 1)[0].strip()
        if not (self.meta.get("format") or {}).get("headings", True):
            # corpora whose reports have no headings: one paragraph of findings sentences
            lines = [line.strip() for line in report.split("\n") if line.strip() and line.strip() not in ("超声所见：", "超声提示：")]
            report = "".join(lines)
        debug = debug if isinstance(debug, dict) else {}
        return report, {**debug, "corpus_profile": {"experimental": True, "builder_version": self.meta.get("builder_version")}}


def _instance_tokenize_for_bank(module: Any, tokenizer: Any):
    """tokenize_for_bank of the default generator with a private jieba tokenizer (same steps otherwise)."""

    def tokenize_for_bank(text: str) -> list[str]:
        if not text:
            return []
        text = module.delex_text(text)
        tokens: list[str] = []
        for part in _PLACEHOLDER_SPLIT.split(text):
            if not part:
                continue
            if _PLACEHOLDER_SPLIT.fullmatch(part):
                tokens.append(part)
            else:
                tokens.extend(list(tokenizer.cut(part)))
        return [t.strip() for t in tokens if t.strip() and t.strip() not in module.PUNCS]

    return tokenize_for_bank
