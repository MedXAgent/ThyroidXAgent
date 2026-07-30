"""Experiment-only LocalToolClient for process-local Transformers inference."""

from __future__ import annotations

from thyrgagent.tool_clients.local import LocalToolClient


class TransformersExperimentToolClient(LocalToolClient):
    """Load GPT-OSS for structured-evidence generation, then release it before report assembly."""

    def prepare_structured_evidence(self) -> None:
        runtime = self._get_runtime()
        runtime._ensure_components()
        runtime._llm_manager.load()

    def finish_structured_evidence(self) -> None:
        runtime = self._runtime
        manager = getattr(runtime, "_llm_manager", None) if runtime is not None else None
        if manager is not None and manager.is_loaded():
            manager.unload()
