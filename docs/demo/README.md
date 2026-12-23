# Demo Deployment

[简体中文](README_zh.md)

[![ThyroidXAgent demo](../../assets/demo_fast.gif)](../../assets/demo.mp4)

[Watch the full demo video](../../assets/demo.mp4)

Replace the path below with the actual project location. Each terminal is an
independent shell, so `PROJECT_ROOT` must be set separately in every terminal.

```bash
export PROJECT_ROOT=/absolute/path/to/ThyroidXAgent
cd "$PROJECT_ROOT"
```

## Recommended: GPT-OSS-20B with vLLM

Use separate GPUs for the LLM and medical tools when possible. This setup uses four terminals.

Create the vLLM environment once:

```bash
conda create -n thyrg_vllm python=3.11 -y
conda activate thyrg_vllm
python -m pip install -U uv
uv pip install --python "$CONDA_PREFIX/bin/python" \
  -r "$PROJECT_ROOT/requirements-vllm.txt" \
  --torch-backend=cu128
```

### Terminal 0: GPT-OSS vLLM Service

```bash
conda activate thyrg_vllm
export GPT_OSS_MODEL=/absolute/path/to/gpt-oss-20b

CUDA_VISIBLE_DEVICES=<LLM_GPU_ID> \
vllm serve "$GPT_OSS_MODEL" \
  --host 127.0.0.1 \
  --port 8001 \
  --served-model-name gpt-oss-20b \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --enable-auto-tool-choice \
  --tool-call-parser openai \
  --reasoning-parser openai_gptoss
```

```bash
curl http://127.0.0.1:8001/v1/models | python -m json.tool
```

### Terminal 1: GPU Tool Service

```bash
export PROJECT_ROOT=/absolute/path/to/ThyroidXAgent
cd "$PROJECT_ROOT"
conda activate thyroid_agent

export THYRG_TOOL_BACKEND=local
export THYRG_MODEL_ROOT="$PROJECT_ROOT/model_weights"
export THYRG_TAGE_CONFIG_JSON="$PROJECT_ROOT/agent_config.json"
export THYRG_DATA_DIR="$PROJECT_ROOT/.thyrgagent/gpu-gpt-oss"
export THYRG_LLM_PROVIDER=openai_compatible
export THYRG_LLM_BASE_URL=http://127.0.0.1:8001/v1
export THYRG_LLM_MODEL=gpt-oss-20b
export THYRG_LLM_API_KEY=local-vllm
export THYRG_LLM_REQUEST_TIMEOUT_SECONDS=300
export TAGE_LLM_BACKEND=openai_compatible
export TAGE_LLM_BASE_URL=http://127.0.0.1:8001/v1
export TAGE_LLM_MODEL=gpt-oss-20b
export TAGE_LLM_API_KEY=local-vllm

# model_root, tage_config_json, tage_runtime_root and dinov3_backbone must report "exists"
python -m thyrgagent.gpu_service --check-config

CUDA_VISIBLE_DEVICES=<TOOL_GPU_ID> \
python -m thyrgagent.gpu_service --host 127.0.0.1 --port 8766
```

### Terminal 2: Online Agent Backend

```bash
export PROJECT_ROOT=/absolute/path/to/ThyroidXAgent
cd "$PROJECT_ROOT"
conda activate thyroid_agent

export THYRG_TOOL_BACKEND=http
export THYRG_HTTP_TOOL_BASE_URL=http://127.0.0.1:8766
export THYRG_DATA_DIR="$PROJECT_ROOT/.thyrgagent/online-gpt-oss"
export THYRG_LLM_PROVIDER=openai_compatible
export THYRG_LLM_BASE_URL=http://127.0.0.1:8001/v1
export THYRG_LLM_MODEL=gpt-oss-20b
export THYRG_LLM_API_KEY=local-vllm
export THYRG_LLM_REQUEST_TIMEOUT_SECONDS=300

uvicorn thyrgagent.online_adapter:app --host 127.0.0.1 --port 8788
```

### Terminal 3: Frontend

On first deployment, or whenever `node_modules/.bin/vite` is missing, install
the frontend dependencies once:

```bash
cd /absolute/path/to/ThyroidXAgent/online_frontend
export npm_config_cache="$PWD/.npm-cache"
npm ci --no-audit --no-fund
```

Normal frontend startup only requires:

```bash
cd /absolute/path/to/ThyroidXAgent/online_frontend
export npm_config_cache="$PWD/.npm-cache"
npm run dev -- --host 0.0.0.0 --port 5174
```

Open `http://<SERVER_IP>:5174`. The frontend uses same-origin `/api` requests,
which Vite automatically proxies to `http://127.0.0.1:8788`. No additional API
address is required.

## Alternative: DeepSeek API

DeepSeek does not require Terminal 0. Use these three terminals.

### Terminal 1: GPU Tool Service

```bash
export PROJECT_ROOT=/absolute/path/to/ThyroidXAgent
cd "$PROJECT_ROOT"
conda activate thyroid_agent

export DEEPSEEK_API_KEY='<YOUR_DEEPSEEK_API_KEY>'
export THYRG_TOOL_BACKEND=local
export THYRG_MODEL_ROOT="$PROJECT_ROOT/model_weights"
export THYRG_TAGE_CONFIG_JSON="$PROJECT_ROOT/agent_config.json"
export THYRG_DATA_DIR="$PROJECT_ROOT/.thyrgagent/gpu-deepseek"
export THYRG_LLM_PROVIDER=deepseek
export THYRG_LLM_BASE_URL=https://api.deepseek.com
export THYRG_LLM_MODEL=deepseek-chat
export THYRG_LLM_API_KEY="$DEEPSEEK_API_KEY"
export THYRG_LLM_REQUEST_TIMEOUT_SECONDS=300
export TAGE_LLM_BACKEND=openai_compatible
export TAGE_LLM_BASE_URL=https://api.deepseek.com
export TAGE_LLM_MODEL=deepseek-chat
export TAGE_LLM_API_KEY="$DEEPSEEK_API_KEY"

# model_root, tage_config_json, tage_runtime_root and dinov3_backbone must report "exists"
python -m thyrgagent.gpu_service --check-config

CUDA_VISIBLE_DEVICES=<TOOL_GPU_ID> \
python -m thyrgagent.gpu_service --host 127.0.0.1 --port 8766
```

### Terminal 2: Online Agent Backend

```bash
export PROJECT_ROOT=/absolute/path/to/ThyroidXAgent
cd "$PROJECT_ROOT"
conda activate thyroid_agent

export DEEPSEEK_API_KEY='<YOUR_DEEPSEEK_API_KEY>'
export THYRG_TOOL_BACKEND=http
export THYRG_HTTP_TOOL_BASE_URL=http://127.0.0.1:8766
export THYRG_DATA_DIR="$PROJECT_ROOT/.thyrgagent/online-deepseek"
export THYRG_LLM_PROVIDER=deepseek
export THYRG_LLM_BASE_URL=https://api.deepseek.com
export THYRG_LLM_MODEL=deepseek-chat
export THYRG_LLM_API_KEY="$DEEPSEEK_API_KEY"
export THYRG_LLM_REQUEST_TIMEOUT_SECONDS=300

uvicorn thyrgagent.online_adapter:app --host 127.0.0.1 --port 8788
```

### Terminal 3: Frontend

Use the three frontend startup commands above. Health checks:

```bash
curl http://127.0.0.1:8766/runtime/health | python -m json.tool
curl http://127.0.0.1:8788/api/health | python -m json.tool
```

## Importing a Report Corpus

The Template Banks page can build a report profile from your own reports (**Import report corpus**). The reports are
processed with the procedure used for the SMU-HMC template library; the new profile appears on the page and can
be chosen when a case is started.

**Input.** A `.jsonl`, `.json` or `.csv` file with one de-identified Simplified Chinese thyroid ultrasound report per
record: `report_id`, `findings`, optional `impression` and optional `split` (`train`, `val` or `test`). Only `train`
reports are used to build the profile; `test` reports are used to exclude near-duplicate training reports. Several
hundred complete training reports are needed. Reports in Traditional Chinese or in other languages are rejected, and a
build stops with the reason when the rules recognise too little of the corpus (check a corpus first with
`python -m thyrgagent.template_builder inspect --corpus reports.jsonl --dry-run`).

**Completeness model.** Report completeness (the completeness subscore of ThyClinScore) is computed after an LLM
structures each training report, so every training report is sent to this endpoint. The same endpoint also assigns
wording that the slot lists do not contain (for example 边界光整) to the values the generator writes; it receives those
phrases with up to two nodule sentence fragments each. Set on the online agent backend
(Terminal 2):

| Variable | Default | Meaning |
|---|---|---|
| `THYRG_TEMPLATE_BUILDER_LLM_BASE_URL` | `https://api.poe.com/v1` | OpenAI-compatible endpoint |
| `THYRG_TEMPLATE_BUILDER_LLM_MODEL` | `GPT-4o-mini` | Model that structures the reports |
| `THYRG_TEMPLATE_BUILDER_LLM_API_KEY_ENV` | `POE_API_KEY` | Name of the variable that holds the API key |
| `POE_API_KEY` (or the variable named above) | | API key |

To keep the reports on site, use a local model, for example the vLLM service of Terminal 0:

```bash
export THYRG_TEMPLATE_BUILDER_LLM_BASE_URL=http://127.0.0.1:8001/v1
export THYRG_TEMPLATE_BUILDER_LLM_MODEL=gpt-oss-20b
export THYRG_TEMPLATE_BUILDER_LLM_API_KEY_ENV=THYRG_LLM_API_KEY
```

The page shows the model, the endpoint and whether the key is configured; without a key a build cannot start. The key
itself is never shown or sent to the browser.

**Where profiles are stored.** `THYRG_USER_REPORT_PROFILE_DIR`, by default `$THYRG_DATA_DIR/report_profiles`. Reports
are generated by the GPU tool service, whose `THYRG_DATA_DIR` differs from the backend's, so set the same directory in
Terminal 1 and Terminal 2:

```bash
export THYRG_USER_REPORT_PROFILE_DIR="$PROJECT_ROOT/.thyrgagent/report_profiles"
```

**What is kept.** The uploaded file and the intermediate files, which contain report text, are deleted when the build
ends. The profile directory keeps the template banks, the slot wording (`lexicon.json`) and `build/` (build report,
the templates excluded automatically, and `validation.json`: reports generated for synthetic tool results, with the
problems found and the template of each).

Imported profiles are marked Experimental and have no safety review; review the generated reports before any actual
use. The same build can be run from the command line or by an agent with the
[template-bank-builder skill](../../skills/template-bank-builder/SKILL.md).
