# Demo Deployment

[简体中文](README_zh.md)

Replace the path below with the actual project location. Each terminal is an
independent shell, so `PROJECT_ROOT` must be set separately in every terminal.

```bash
export PROJECT_ROOT=/absolute/path/to/ReconstructionAgent_Release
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
export PROJECT_ROOT=/absolute/path/to/ReconstructionAgent_Release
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

CUDA_VISIBLE_DEVICES=<TOOL_GPU_ID> \
python -m thyrgagent.gpu_service --host 127.0.0.1 --port 8766
```

### Terminal 2: Online Agent Backend

```bash
export PROJECT_ROOT=/absolute/path/to/ReconstructionAgent_Release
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

```bash
export PROJECT_ROOT=/absolute/path/to/ReconstructionAgent_Release
cd "$PROJECT_ROOT/online_frontend"
export npm_config_cache="$PROJECT_ROOT/.npm-cache"

# Run on first use, or whenever node_modules/.bin/vite is missing.
npm ci --no-audit --no-fund

unset VITE_THYRG_API_BASE_URL
export VITE_THYRG_PROXY_TARGET=http://127.0.0.1:8788
npm run dev -- --port 5174
```

Open `http://<SERVER_IP>:5174`. The frontend uses same-origin `/api` requests,
which Vite proxies to the Online Agent Backend on the server. Do not set
`VITE_THYRG_API_BASE_URL` to `127.0.0.1` when opening the page from another
computer, because browser-side localhost refers to the client computer.

## Alternative: DeepSeek API

DeepSeek does not require Terminal 0. Use these three terminals.

### Terminal 1: GPU Tool Service

```bash
export PROJECT_ROOT=/absolute/path/to/ReconstructionAgent_Release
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

CUDA_VISIBLE_DEVICES=<TOOL_GPU_ID> \
python -m thyrgagent.gpu_service --host 127.0.0.1 --port 8766
```

### Terminal 2: Online Agent Backend

```bash
export PROJECT_ROOT=/absolute/path/to/ReconstructionAgent_Release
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

Use the frontend command above. Run `npm ci` on first use. Health checks:

```bash
curl http://127.0.0.1:8766/runtime/health | python -m json.tool
curl http://127.0.0.1:8788/api/health | python -m json.tool
```
