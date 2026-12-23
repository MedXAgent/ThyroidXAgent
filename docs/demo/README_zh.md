# Demo 部署

[English](README.md)

[![ThyroidXAgent 演示](../../assets/demo_fast.gif)](../../assets/demo.mp4)

[查看完整 Demo 视频](../../assets/demo.mp4)

将下面的路径替换为项目实际位置。每个终端都是独立 Shell，必须分别设置
`PROJECT_ROOT`，不能复用其他终端中的 `export`。

```bash
export PROJECT_ROOT=/absolute/path/to/ThyroidXAgent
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

# model_root、tage_config_json、tage_runtime_root 和 dinov3_backbone 均应为 exists
python -m thyrgagent.gpu_service --check-config

CUDA_VISIBLE_DEVICES=<TOOL_GPU_ID> \
python -m thyrgagent.gpu_service --host 127.0.0.1 --port 8766
```

### 终端 2：Online Agent Backend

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

### 终端 3：前端

首次部署，或 `node_modules/.bin/vite` 不存在时，先安装一次前端依赖：

```bash
cd /absolute/path/to/ThyroidXAgent/online_frontend
export npm_config_cache="$PWD/.npm-cache"
npm ci --no-audit --no-fund
```

正常启动前端只需要：

```bash
cd /absolute/path/to/ThyroidXAgent/online_frontend
export npm_config_cache="$PWD/.npm-cache"
npm run dev -- --host 0.0.0.0 --port 5174
```

浏览器访问 `http://<SERVER_IP>:5174`。前端使用同源 `/api` 请求，由 Vite 在服务器侧
自动转发到 `http://127.0.0.1:8788`，不需要额外配置 API 地址。

## 备选：DeepSeek API

DeepSeek 模式不需要终端 0，其余三个终端如下。

### 终端 1：GPU Tool Service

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

# model_root、tage_config_json、tage_runtime_root 和 dinov3_backbone 均应为 exists
python -m thyrgagent.gpu_service --check-config

CUDA_VISIBLE_DEVICES=<TOOL_GPU_ID> \
python -m thyrgagent.gpu_service --host 127.0.0.1 --port 8766
```

### 终端 2：Online Agent Backend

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

### 终端 3：前端

使用上面的三句前端启动命令。健康检查：

```bash
curl http://127.0.0.1:8766/runtime/health | python -m json.tool
curl http://127.0.0.1:8788/api/health | python -m json.tool
```

## 网页导入语料

Template Banks 页面可以用自己的报告建立报告模板（**Import report corpus**）。报告按 SMU-HMC 模板库的构建流程处理；新模板出现在页面上，在开始病例时选用。

**输入**：`.jsonl`、`.json` 或 `.csv` 文件，每条记录一份去标识化的简体中文甲状腺超声报告：`report_id`、`findings`，可选 `impression` 与 `split`（`train`、`val` 或 `test`）。只用 `train` 报告建模板；`test` 报告用于剔除与之近重复的训练报告。需要几百份完整的训练报告。繁体中文或其他语言的报告会被拒绝；规则能识别的内容太少时，建库会停止并说明原因（可先用 `python -m thyrgagent.template_builder inspect --corpus reports.jsonl --dry-run` 检查语料）。

**完整度模型**：报告完整度（ThyClinScore 的完整度分项）在 LLM 把每份训练报告结构化之后计算，因此每份训练报告都会发送到这个接口。同一接口还会把槽位词表里没有的说法（例如“边界光整”）归到生成器使用的取值上，它收到这些说法以及每个说法最多两段结节描述的片段。在在线 Agent 后端（终端 2）设置：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `THYRG_TEMPLATE_BUILDER_LLM_BASE_URL` | `https://api.poe.com/v1` | OpenAI 兼容接口 |
| `THYRG_TEMPLATE_BUILDER_LLM_MODEL` | `GPT-4o-mini` | 结构化报告的模型 |
| `THYRG_TEMPLATE_BUILDER_LLM_API_KEY_ENV` | `POE_API_KEY` | 保存 API key 的环境变量名 |
| `POE_API_KEY`（或上一行指定的变量） | | API key |

报告不能外发时，改用本地模型，例如终端 0 的 vLLM 服务：

```bash
export THYRG_TEMPLATE_BUILDER_LLM_BASE_URL=http://127.0.0.1:8001/v1
export THYRG_TEMPLATE_BUILDER_LLM_MODEL=gpt-oss-20b
export THYRG_TEMPLATE_BUILDER_LLM_API_KEY_ENV=THYRG_LLM_API_KEY
```

页面显示将使用的模型、接口以及 key 是否已配置；未配置时不能开始构建。key 本身不会显示，也不会发送到浏览器。

**模板存放位置**：`THYRG_USER_REPORT_PROFILE_DIR`，默认 `$THYRG_DATA_DIR/report_profiles`。报告由 GPU Tool Service 生成，它的 `THYRG_DATA_DIR` 与后端不同，所以在终端 1 和终端 2 设置同一个目录：

```bash
export THYRG_USER_REPORT_PROFILE_DIR="$PROJECT_ROOT/.thyrgagent/report_profiles"
```

**保留哪些文件**：上传的文件和含报告原文的中间文件在构建结束后删除。模板目录保留模板库、用词表（`lexicon.json`）和 `build/`（构建报告、自动剔除的模板，以及 `validation.json`：用合成的工具结果生成的报告、发现的问题及其模板）。

导入的模板标为 Experimental，不带安全审阅；实际使用前请审阅生成的报告。同样的构建也可以在命令行运行，或由 agent 按 [template-bank-builder skill](../../skills/template-bank-builder/SKILL.md) 执行。
