# Frozen TAge Runtime

This directory contains the minimal TAge execution source required by the
ReconstructionAgent local GPU backend:

- `preprocessing/`: ROI, CDFI, region, and nodule-candidate preprocessing.
- `agents/`: Planner, ReAct Executor, shared LLM manager, and legacy report adapter.
- `tools/`: medical model wrappers used by the Executor.
- `config.py`: legacy `ImageInfo` and `ExecutionPlan` compatibility types.

Model implementations and weights remain under the project-level
`model_weights/` directory and are supplied through `TAgeToolConfig`.

The default runtime must load this internal copy. `THYRG_TAGE_LEGACY_ROOT` is
an optional development override only and must not be required for deployment.
