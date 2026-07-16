# API Run Example

Start API:

```bash
cd /path/to/ThyroidXAgent
uvicorn thyrgagent.api:app --host 0.0.0.0 --port 8000
```

Create case:

```bash
curl -X POST http://127.0.0.1:8000/cases \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"api-session","case_id":"case-039-report-01","image_paths":["/path/to/case/image.png"]}'
```

Approve plan:

```bash
curl -X POST http://127.0.0.1:8000/cases/case-039-report-01/resume \
  -H 'Content-Type: application/json' \
  -d '{"action":"approve","node":"confirm_plan"}'
```

Fetch report and evidence:

```bash
curl http://127.0.0.1:8000/cases/case-039-report-01/report
curl http://127.0.0.1:8000/cases/case-039-report-01/evidence
```
