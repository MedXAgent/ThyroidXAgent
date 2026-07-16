"""Experiment-only LocalToolClient with the historical Transformers lifecycle."""

from __future__ import annotations

from thyrgagent.tool_clients.local import LocalToolClient


class TransformersExperimentToolClient(LocalToolClient):
    """Eagerly load GPT-OSS before Phase 1 and unload it before Phase 2."""

    def prepare_phase1(self) -> None:
        runtime = self._get_runtime()
        runtime._ensure_components()
        runtime._llm_manager.load()

    def finish_phase1(self) -> None:
        runtime = self._runtime
        manager = getattr(runtime, "_llm_manager", None) if runtime is not None else None
        if manager is not None and manager.is_loaded():
            manager.unload()
