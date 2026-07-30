"""Shared runner for agent evidence extraction and final report generation."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from thyrgagent.state import new_state

from .datasets import ExperimentCase


@dataclass(frozen=True)
class ExperimentRunConfig:
    dataset: str
    output_dir: Path
    structured_evidence_dir: Path | None = None
    report_template_profile: str = "default"
    session_id: str = "report-generation-experiment"
    controller_mode: str = "llm_planner_react_executor"
    model_name: str = "ThyroidXAgent"
    llm_model: str = ""
    llm_runtime: str = "openai_compatible"
    resume: bool = False
    skip_evidence_generation: bool = False
    fail_fast: bool = False


class BatchExperimentRunner:
    """Run medical tools once, cache structured evidence, then generate reports."""

    def __init__(self, tool_client: Any, config: ExperimentRunConfig):
        self.tools = tool_client
        self.config = config
        self.output_dir = Path(config.output_dir).resolve()
        self.contexts_dir = self.output_dir / "structured_diagnostic_evidence"
        self.contexts_source_dir = (
            Path(config.structured_evidence_dir).resolve()
            if config.structured_evidence_dir is not None
            else self.contexts_dir
        )
        self.progress_path = self.output_dir / "progress.log"

    def run(self, cases: Iterable[ExperimentCase]) -> dict[str, Any]:
        selected = list(cases)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.contexts_dir.mkdir(parents=True, exist_ok=True)
        self._log(f"start dataset={self.config.dataset} cases={len(selected)}")

        needs_evidence = self._needs_evidence(selected)
        prepare_structured_evidence = getattr(self.tools, "prepare_structured_evidence", None)
        finish_structured_evidence = getattr(self.tools, "finish_structured_evidence", None)
        if needs_evidence and callable(prepare_structured_evidence):
            self._log("preparing shared LLM runtime for structured evidence generation")
            prepare_structured_evidence()
        try:
            contexts, evidence_failures = self._run_evidence(selected)
        finally:
            if needs_evidence and callable(finish_structured_evidence):
                self._log("releasing shared structured-evidence LLM runtime")
                finish_structured_evidence()
        results = self._generate_reports(selected, contexts)
        payload = self._write_outputs(selected, contexts, evidence_failures, results)
        self._log(
            "finished "
            f"success={payload['successful_cases']} failed={payload['failed_cases']} "
            f"evidence_failed={len(evidence_failures)}"
        )
        return payload

    def _needs_evidence(self, cases: list[ExperimentCase]) -> bool:
        if self.config.skip_evidence_generation:
            return False
        return any(
            not (
                self.config.resume
                and self._context_path(case.case_id, source=True).is_file()
            )
            for case in cases
        )

    def _run_evidence(
        self,
        cases: list[ExperimentCase],
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
        contexts: dict[str, dict[str, Any]] = {}
        failures: list[dict[str, str]] = []

        for index, case in enumerate(cases, start=1):
            source_path = self._context_path(case.case_id, source=True)
            output_path = self._context_path(case.case_id)
            if (self.config.resume or self.config.skip_evidence_generation) and source_path.is_file():
                contexts[case.case_id] = _read_json(source_path)
                self._log(f"evidence {index}/{len(cases)} {case.case_id} cached")
                continue
            if self.config.skip_evidence_generation:
                message = f"cached context not found: {source_path}"
                failures.append({"case_id": case.case_id, "phase": "structured_evidence", "error": message})
                self._log(f"evidence {index}/{len(cases)} {case.case_id} missing-cache")
                if self.config.fail_fast:
                    raise FileNotFoundError(message)
                continue

            try:
                self._reset_case_temp()
                state = new_state(self.config.session_id, case.case_id)
                state["input_images"] = list(case.image_paths)
                state["report_template_profile"] = self.config.report_template_profile

                image_infos = self.tools.preprocess(state)
                if not image_infos:
                    raise RuntimeError("preprocessing returned no image information")
                state["image_infos"] = image_infos

                plan = self.tools.plan(state)
                state["diagnostic_plan"] = plan
                tool_results = self.tools.execute_plan(state)
                context = _to_jsonable(dict(tool_results or {}))
                context.setdefault("image_infos", _to_jsonable(image_infos))
                context.update(
                    {
                        "case_id": case.case_id,
                        "report_id": case.report_id,
                        "gt_report": case.ground_truth,
                        "ground_truth": case.ground_truth,
                        "input_image_paths": list(case.image_paths),
                        "execution_plan": _to_jsonable(plan),
                        "controller_mode": self.config.controller_mode,
                        "llm_runtime": self.config.llm_runtime,
                        "llm_model": self.config.llm_model,
                        "report_template_profile": self.config.report_template_profile,
                    }
                )
                for key, value in case.metadata.items():
                    context.setdefault(key, _to_jsonable(value))
                output_path.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
                contexts[case.case_id] = context
                self._log(f"evidence {index}/{len(cases)} {case.case_id} ok")
            except Exception as exc:
                failures.append({"case_id": case.case_id, "phase": "structured_evidence", "error": str(exc)})
                self._log(f"evidence {index}/{len(cases)} {case.case_id} error={exc}")
                traceback.print_exc()
                if self.config.fail_fast:
                    raise

        (self.output_dir / "structured_evidence_failures.json").write_text(
            json.dumps(failures, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return contexts, failures

    def _generate_reports(
        self,
        cases: list[ExperimentCase],
        contexts: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        by_id = {case.case_id: case for case in cases}
        results: list[dict[str, Any]] = []
        for index, (case_id, context) in enumerate(contexts.items(), start=1):
            case = by_id[case_id]
            try:
                report_state = new_state(self.config.session_id, case_id)
                report_context = copy.deepcopy(context)
                report_state["tool_results"] = report_context
                report_state["report_template_profile"] = self.config.report_template_profile
                report = self.tools.generate_report(report_state)
                debug = _report_debug(self.tools, report_state)
                results.append(
                    {
                        "case_id": case_id,
                        "report_id": case.report_id,
                        "model": self.config.model_name,
                        "model_mode": self.config.controller_mode,
                        "llm_model": self.config.llm_model,
                        "llm_runtime": self.config.llm_runtime,
                        "report_template_profile": self.config.report_template_profile,
                        "full_prompt": json.dumps(debug, ensure_ascii=False),
                        "report_generation_debug": debug,
                        "generated_report": report,
                        "ground_truth": case.ground_truth,
                        "success": True,
                        "imp_source": _find_debug_value(debug, "imp_source", "impression_source"),
                        "tool_status": collect_tool_status(context),
                        **_result_metadata(case.metadata),
                    }
                )
                self._log(f"report {index}/{len(contexts)} {case_id} ok")
            except Exception as exc:
                results.append(
                    {
                        "case_id": case_id,
                        "report_id": case.report_id,
                        "model": self.config.model_name,
                        "model_mode": self.config.controller_mode,
                        "llm_model": self.config.llm_model,
                        "llm_runtime": self.config.llm_runtime,
                        "report_template_profile": self.config.report_template_profile,
                        "full_prompt": "",
                        "report_generation_debug": {},
                        "generated_report": "",
                        "ground_truth": case.ground_truth,
                        "success": False,
                        "error": str(exc),
                        "tool_status": collect_tool_status(context),
                        **_result_metadata(case.metadata),
                    }
                )
                self._log(f"report {index}/{len(contexts)} {case_id} error={exc}")
                traceback.print_exc()
                if self.config.fail_fast:
                    raise
        return results

    def _write_outputs(
        self,
        cases: list[ExperimentCase],
        contexts: dict[str, dict[str, Any]],
        evidence_failures: list[dict[str, str]],
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        successful = sum(1 for item in results if item.get("success"))
        batch_payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset": self.config.dataset,
            "model": self.config.model_name,
            "model_mode": self.config.controller_mode,
            "controller_mode": self.config.controller_mode,
            "llm_model": self.config.llm_model,
            "llm_runtime": self.config.llm_runtime,
            "report_template_profile": self.config.report_template_profile,
            "total_cases": len(cases),
            "structured_evidence_successful_cases": len(contexts),
            "structured_evidence_failed_cases": len(evidence_failures),
            "successful_cases": successful,
            "failed_cases": len(results) - successful + len(evidence_failures),
            "failure_summary": summarize_failures(results, contexts, evidence_failures),
            "results": results,
        }
        static = self.config.controller_mode == "rule_planner_static_executor"
        batch_name = (
            f"batch_results_static_rule_controller_{self.config.dataset}.json"
            if static
            else f"batch_results_{self.config.dataset}.json"
        )
        batch_path = self.output_dir / batch_name
        batch_path.write_text(json.dumps(batch_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        generated = [
            {
                "id": item["report_id"],
                "report_id": item["report_id"],
                "case_id": item["case_id"],
                "generated_report": item.get("generated_report", ""),
                "ground_truth": item.get("ground_truth", ""),
                "model": item.get("model", self.config.model_name),
                "success": item.get("success", False),
            }
            for item in results
        ]
        generated_name = (
            f"generated_reports_static_rule_controller_{self.config.dataset}.json"
            if static
            else f"generated_reports_thyrgagent_{self.config.dataset}.json"
        )
        generated_path = self.output_dir / generated_name
        generated_path.write_text(json.dumps(generated, ensure_ascii=False, indent=2), encoding="utf-8")

        summary = {key: value for key, value in batch_payload.items() if key != "results"}
        summary["batch_results"] = str(batch_path)
        summary["generated_reports"] = str(generated_path)
        summary["structured_diagnostic_evidence"] = str(self.contexts_dir)
        summary["structured_diagnostic_evidence_source"] = str(self.contexts_source_dir)
        (self.output_dir / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return batch_payload

    def _context_path(self, case_id: str, *, source: bool = False) -> Path:
        root = self.contexts_source_dir if source else self.contexts_dir
        return root / f"{_case_filename(case_id)}.json"

    def _reset_case_temp(self) -> None:
        config = getattr(self.tools, "config", None)
        temp_text = getattr(config, "TEMP_DIR", "") if config is not None else ""
        if not temp_text:
            return
        temp_dir = Path(temp_text).resolve()
        if not temp_dir.is_relative_to(self.output_dir):
            return
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)

    def _log(self, message: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line)
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        with self.progress_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def collect_tool_status(context: dict[str, Any]) -> dict[str, Any]:
    plan = context.get("execution_plan") or {}
    planned_tools = [
        str(task.get("tool"))
        for stage in plan.get("stages", [])
        for task in stage.get("tasks", [])
        if task.get("tool")
    ]
    success_items = list(_iter_success_dicts(context))
    failed = [item for item in success_items if item.get("success") is False]
    errors = [str(item["error"]) for item in failed if item.get("error")]
    return {
        "planned_task_count": len(planned_tools),
        "planned_tools": planned_tools,
        "planned_tool_counts": dict(Counter(planned_tools)),
        "success_field_count": len(success_items),
        "failed_success_field_count": len(failed),
        "error_count": len(errors),
        "errors": errors[:20],
    }


def summarize_failures(
    results: list[dict[str, Any]],
    contexts: dict[str, dict[str, Any]],
    evidence_failures: list[dict[str, str]],
) -> dict[str, Any]:
    tool_failed_cases = []
    error_counts: Counter[str] = Counter()
    planned_counts: Counter[str] = Counter()
    for case_id, context in contexts.items():
        status = collect_tool_status(context)
        planned_counts.update(status["planned_tool_counts"])
        if status["failed_success_field_count"] or status["error_count"]:
            tool_failed_cases.append(case_id)
            error_counts.update(status["errors"])
    return {
        "evidence_failures": evidence_failures,
        "report_failed_case_ids": [item["case_id"] for item in results if not item.get("success")],
        "tool_failed_case_ids": tool_failed_cases,
        "planned_tool_counts": dict(planned_counts),
        "tool_error_counts": dict(error_counts),
    }


def _iter_success_dicts(value: Any):
    if isinstance(value, dict):
        if "success" in value:
            yield value
        for child in value.values():
            yield from _iter_success_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_success_dicts(child)


def _report_debug(tools: Any, state: dict[str, Any]) -> dict[str, Any]:
    context = state.get("tool_results") or {}
    debug = context.pop("report_generation_debug", None)
    if not debug:
        debug = getattr(tools, "last_report_generation_debug", None)
    return _to_jsonable(debug or {})


def _find_debug_value(value: Any, *keys: str) -> str:
    if isinstance(value, dict):
        for key in keys:
            if value.get(key) not in (None, ""):
                return str(value[key])
        for child in value.values():
            found = _find_debug_value(child, *keys)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_debug_value(child, *keys)
            if found:
                return found
    return ""


def _result_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        key: _to_jsonable(metadata[key])
        for key in ("finding", "label", "split", "rel_path")
        if key in metadata
    }


def _case_filename(case_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id).strip("._") or "case"
    if cleaned == case_id and len(cleaned) <= 120:
        return cleaned
    digest = hashlib.sha1(case_id.encode("utf-8")).hexdigest()[:10]
    return f"{cleaned[:100]}-{digest}"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"cached context must be a JSON object: {path}")
    return value


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return _to_jsonable(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _to_jsonable(value.tolist())
    if hasattr(value, "item"):
        return _to_jsonable(value.item())
    return value
