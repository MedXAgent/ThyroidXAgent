# CLI Run Example

```bash
cd /path/to/ThyroidXAgent
CUDA_VISIBLE_DEVICES=<GPU_ID> python -m thyrgagent.cli \
  --tool-backend local \
  --data-dir .thyrgagent/state \
  run-case \
  --case-id case-001 \
  --image-dir /path/to/case \
  --auto-approve
```

Expected artifacts:

```text
.thyrgagent/state/cases/case-001/state.json
.thyrgagent/state/cases/case-001/report.txt
.thyrgagent/state/cases/case-001/tool_calls.jsonl
.thyrgagent/state/cases/case-001/evidence_trace.jsonl
```
