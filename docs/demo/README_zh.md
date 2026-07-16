# Demo 部署

[English](README.md)

将下面的路径替换为项目实际位置。每个终端都是独立 Shell，必须分别设置
`PROJECT_ROOT`，不能复用其他终端中的 `export`。

```bash
export PROJECT_ROOT=/absolute/path/to/ReconstructionAgent_Release
cd "$PROJECT_ROOT"
```

## 推荐：GPT-OSS-20B + vLLM

LLM 与医学工具建议使用不同 GPU，共需四个终端。

首次创建 vLLM 环境：

```bash
conda create -n thyrg_vllm python=3.11 -y
conda activate thyrg_vllm
python -m pip install -U uv
uv pip install --python "$CONDA_PREFIX/bin/python" \
  -r "$PROJECT_ROOT/requirements-vllm.txt" \
  --torch-backend=cu128
```

### 终端 0：GPT-OSS vLLM Service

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

检查：

```bash
curl http://127.0.0.1:8001/v1/models | python -m json.tool
```

### 终端 1：GPU Tool Service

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

### 终端 2：Online Agent Backend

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

### 终端 3：前端

```bash
export PROJECT_ROOT=/absolute/path/to/ReconstructionAgent_Release
cd "$PROJECT_ROOT/online_frontend"
export npm_config_cache="$PROJECT_ROOT/.npm-cache"

# 首次运行，或 node_modules/.bin/vite 不存在时执行
npm ci --no-audit --no-fund

unset VITE_THYRG_API_BASE_URL
export VITE_THYRG_PROXY_TARGET=http://127.0.0.1:8788
npm run dev -- --port 5174
```

浏览器访问 `http://<SERVER_IP>:5174`。前端使用同源 `/api` 请求，由 Vite 在服务器侧
转发到 Online Agent Backend。通过其他电脑访问服务器页面时，不要将
`VITE_THYRG_API_BASE_URL` 设置为 `127.0.0.1`，因为浏览器会把它解释为访问者电脑本机。

## 附属：DeepSeek API

DeepSeek 模式不需要终端 0，其余三个终端如下。

### 终端 1：GPU Tool Service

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

### 终端 2：Online Agent Backend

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

### 终端 3：前端

使用上面的前端命令；首次运行同样需要执行 `npm ci`。健康检查：

```bash
curl http://127.0.0.1:8766/runtime/health | python -m json.tool
curl http://127.0.0.1:8788/api/health | python -m json.tool
```
