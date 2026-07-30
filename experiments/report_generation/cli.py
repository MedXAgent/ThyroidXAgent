"""Command-line wiring for report-generation experiments."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from thyrgagent.config import load_settings
from thyrgagent.report_profiles import PROFILE_DEFINITIONS
from thyrgagent.runtime import build_tool_client
from thyrgagent.tool_clients.tage_config import build_tage_tool_config

from .datasets import (
    DEFAULT_ZJH_TS_LOCAL_ROOT,
    load_kmve_cases,
    load_smu_hmc_cases,
    load_zjh_ts_cases,
)
from .runner import BatchExperimentRunner, ExperimentRunConfig
from .static_controller import StaticControllerToolClient
from .transformers_client import TransformersExperimentToolClient


DATASETS = ("smu_hmc", "kmve", "zjh_ts")
DATASET_ALIASES = {
    "smu_hmc": "smu_hmc",
    "kmve": "kmve",
    "zjh_ts": "zjh_ts",
}
LLM_RUNTIMES = ("openai_compatible", "transformers")


def main_for_dataset(dataset: str, argv: list[str] | None = None) -> int:
    dataset = _normalize_dataset(dataset)
    parser = _dataset_parser(dataset, static=False)
    args = parser.parse_args(argv)
    return _run(args, dataset=dataset, static=False)


def main_for_transformers_dataset(dataset: str, argv: list[str] | None = None) -> int:
    supplied = list(sys.argv[1:] if argv is None else argv)
    if "--llm-runtime" not in supplied:
        supplied = ["--llm-runtime", "transformers", *supplied]
    return main_for_dataset(dataset, supplied)


def main_static(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static rule-controller report-generation baseline")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    _add_common_arguments(parser, static=True)
    _add_all_dataset_arguments(parser)
    args = parser.parse_args(argv)
    return _run(args, dataset=args.dataset, static=True)


def _dataset_parser(dataset: str, *, static: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Run released ThyRG report generation on {dataset}")
    _add_common_arguments(parser, static=static)
    _add_dataset_arguments(parser, dataset, required=True)
    return parser


def _add_common_arguments(parser: argparse.ArgumentParser, *, static: bool) -> None:
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--structured-evidence-dir",
        dest="structured_evidence_dir",
        type=Path,
        default=None,
        help="Optional structured diagnostic evidence cache used by resume or report-only mode.",
    )
    parser.add_argument("--report-template-profile", choices=sorted(PROFILE_DEFINITIONS), default="default")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip-evidence-generation",
        dest="skip_evidence_generation",
        action="store_true",
        help="Generate reports from cached structured diagnostic evidence without rerunning tools.",
    )
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--session-id", default="report-generation-experiment")
    if not static:
        parser.add_argument(
            "--tool-backend",
            choices=["local", "http", "replay", "mock"],
            default=os.getenv("THYRG_TOOL_BACKEND", "local"),
        )
        parser.add_argument("--http-tool-base-url", default=os.getenv("THYRG_HTTP_TOOL_BASE_URL"))
        parser.add_argument("--replay-dir", type=Path, default=None)
        parser.add_argument(
            "--llm-runtime",
            choices=LLM_RUNTIMES,
            default=os.getenv("THYRG_EXPERIMENT_LLM_RUNTIME", "openai_compatible"),
            help="Use an OpenAI-compatible endpoint or load GPT-OSS with Transformers in this process.",
        )
        parser.add_argument(
            "--transformers-model-path",
            default=os.getenv("THYRG_TRANSFORMERS_MODEL_PATH"),
            help="Local path or Hugging Face model id used by --llm-runtime transformers.",
        )


def _add_all_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--smu-hmc-test-set", dest="smu_hmc_test_set", type=Path)
    parser.add_argument("--smu-hmc-data-root", dest="smu_hmc_data_root", type=Path)
    parser.add_argument("--kmve-test-set", dest="kmve_test_set", type=Path)
    parser.add_argument("--kmve-data-root", dest="kmve_data_root", type=Path)
    parser.add_argument("--kmve-split", dest="kmve_split", default="test")
    parser.add_argument(
        "--kmve-label-filter",
        dest="kmve_label_filter",
        type=int,
        nargs="+",
    )
    parser.add_argument("--zjh-ts-manifest", dest="zjh_ts_manifest", type=Path)
    parser.add_argument(
        "--zjh-ts-local-raw-root",
        dest="zjh_ts_local_raw_root",
        default=DEFAULT_ZJH_TS_LOCAL_ROOT,
    )
    parser.add_argument(
        "--zjh-ts-server-raw-root",
        dest="zjh_ts_server_raw_root",
    )


def _add_dataset_arguments(parser: argparse.ArgumentParser, dataset: str, *, required: bool) -> None:
    if dataset == "smu_hmc":
        parser.add_argument("--test-set", type=Path, required=required)
        parser.add_argument("--data-root", type=Path, required=required)
    elif dataset == "kmve":
        parser.add_argument("--test-set", type=Path, required=required)
        parser.add_argument("--data-root", type=Path, required=required)
        parser.add_argument("--split", default="test")
        parser.add_argument("--label-filter", type=int, nargs="+")
    elif dataset == "zjh_ts":
        parser.add_argument("--manifest", type=Path, required=required)
        parser.add_argument("--local-raw-root", default=DEFAULT_ZJH_TS_LOCAL_ROOT)
        parser.add_argument("--server-raw-root")
    else:
        raise ValueError(f"unsupported dataset: {dataset}")


def _run(args: argparse.Namespace, *, dataset: str, static: bool) -> int:
    cases = _load_cases(args, dataset, static=static)
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    if not cases:
        raise SystemExit("no usable cases were loaded")

    base = load_settings()
    update = {
        "data_dir": args.output_dir / "runtime_state",
        "artifact_dir": args.output_dir / "runtime_artifacts",
        "log_dir": args.output_dir / "runtime_logs",
    }
    if not static:
        update.update(
            {
                "tool_backend": args.tool_backend,
                "http_tool_base_url": args.http_tool_base_url or base.http_tool_base_url,
                "replay_dir": args.replay_dir or base.replay_dir,
            }
        )
    settings = base.model_copy(update=update)

    if static:
        tools = StaticControllerToolClient(settings)
        controller_mode = "rule_planner_static_executor"
        model_name = "StaticRuleController"
        llm_model = ""
    else:
        if settings.tool_backend == "http" and not settings.http_tool_base_url:
            raise SystemExit("--http-tool-base-url or THYRG_HTTP_TOOL_BASE_URL is required for HTTP mode")
        tools, llm_runtime, llm_model = _build_agent_tools(settings, args)
        controller_mode = "llm_planner_react_executor"
        model_name = "ThyroidXAgent"

    config = ExperimentRunConfig(
        dataset=dataset,
        output_dir=args.output_dir,
        structured_evidence_dir=args.structured_evidence_dir,
        report_template_profile=args.report_template_profile,
        session_id=args.session_id,
        controller_mode=controller_mode,
        model_name=model_name,
        llm_model=llm_model,
        llm_runtime="none" if static else llm_runtime,
        resume=args.resume,
        skip_evidence_generation=args.skip_evidence_generation,
        fail_fast=args.fail_fast,
    )
    result = BatchExperimentRunner(tools, config).run(cases)
    print(f"Success: {result['successful_cases']}/{result['total_cases']}")
    print(f"Output: {Path(args.output_dir).resolve()}")
    return 0 if result["failed_cases"] == 0 else 1


def _build_agent_tools(settings, args):
    runtime = args.llm_runtime
    if runtime == "transformers":
        if settings.tool_backend != "local":
            raise SystemExit("--llm-runtime transformers requires --tool-backend local")
        model_path = str(args.transformers_model_path or "").strip()
        if not model_path:
            raise SystemExit(
                "--transformers-model-path or THYRG_TRANSFORMERS_MODEL_PATH is required "
                "for Transformers mode"
            )
        _set_llm_backend("transformers")
        config = replace(build_tage_tool_config(settings), LLM_MODEL_NAME=model_path)
        return TransformersExperimentToolClient(config), "transformers", model_path

    if settings.tool_backend == "local":
        _set_llm_backend("openai_compatible")
    return build_tool_client(settings), "openai_compatible", settings.llm_model


def _set_llm_backend(value: str) -> None:
    os.environ["TAGE_LLM_BACKEND"] = value
    os.environ["THYROID_LLM_BACKEND"] = value


def _load_cases(args: argparse.Namespace, dataset: str, *, static: bool):
    if static:
        if dataset == "smu_hmc":
            _require(args.smu_hmc_test_set, "--smu-hmc-test-set")
            _require(args.smu_hmc_data_root, "--smu-hmc-data-root")
            return load_smu_hmc_cases(args.smu_hmc_test_set, args.smu_hmc_data_root)
        if dataset == "kmve":
            _require(args.kmve_test_set, "--kmve-test-set")
            _require(args.kmve_data_root, "--kmve-data-root")
            return load_kmve_cases(
                args.kmve_test_set,
                args.kmve_data_root,
                split=args.kmve_split,
                label_filter=args.kmve_label_filter,
            )
        _require(args.zjh_ts_manifest, "--zjh-ts-manifest")
        return load_zjh_ts_cases(
            args.zjh_ts_manifest,
            local_raw_root=args.zjh_ts_local_raw_root,
            server_raw_root=args.zjh_ts_server_raw_root,
        )

    if dataset == "smu_hmc":
        return load_smu_hmc_cases(args.test_set, args.data_root)
    if dataset == "kmve":
        return load_kmve_cases(
            args.test_set,
            args.data_root,
            split=args.split,
            label_filter=args.label_filter,
        )
    return load_zjh_ts_cases(
        args.manifest,
        local_raw_root=args.local_raw_root,
        server_raw_root=args.server_raw_root,
    )


def _require(value, option: str) -> None:
    if value is None:
        raise SystemExit(f"{option} is required for the selected dataset")


def _normalize_dataset(dataset: str) -> str:
    normalized = DATASET_ALIASES.get(str(dataset).strip().lower())
    if normalized is None:
        raise ValueError(f"unsupported dataset: {dataset}")
    return normalized
