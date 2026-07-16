# CLI Run Example

```bash
cd /path/to/ThyroidXAgent
CUDA_VISIBLE_DEVICES=6 python -m thyrgagent.cli \
  --tool-backend local \
  --data-dir .thyrgagent/state \
  run-case \
  --case-id case-039-report-01 \
  --image-dir /path/to/case \
  --auto-approve
```

Expected artifacts:

```text
.thyrgagent/state/cases/case-039-report-01/state.json
.thyrgagent/state/cases/case-039-report-01/report.txt
.thyrgagent/state/cases/case-039-report-01/tool_calls.jsonl
.thyrgagent/state/cases/case-039-report-01/evidence_trace.jsonl
```
