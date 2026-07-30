# 实验脚本

所有脚本默认运行完整数据集。先创建本地配置：

```bash
cd /path/to/ThyroidXAgent
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

## 配置

编辑 `config.local.sh`：

- `DATASET_ROOT`：下载后的 ThyroidOpenDB 仓库目录。
- `INHOUSE_DATA_ROOT`、`KMVE_DATA_ROOT`、`CENTER353_IMAGE_ROOT`：三个解压后的数据目录。
- `MODEL_ROOT`：项目根目录下的 `model_weights`。
- `OUTPUT_ROOT`：新实验输出目录。
- `PYTHON_BIN`：`thyroid_agent` 环境 Python。
- `LLAVAMED_PYTHON`：`llava_med` 环境 Python。
- `GPT_OSS_TRANSFORMERS_MODEL`、`LLAVAMED_MODEL`、`MEDGEMMA_MODEL`：对应模型路径。
- `KMVE_CODE_ROOT`：KMVE_RG 源码路径。
- `POE_API_KEY`：Poe 相关实验所需密钥。
- `PHASE1_GPU`、`LLAVAMED_GPU`、`MEDGEMMA_GPU`、`KMVE_GPU`：各实验 GPU。

检查模型路径和公开发布文件：

```bash
bash experiments/scripts/00_verify_release.sh
```

## 报告生成

推荐使用 Transformers GPT-OSS：

```bash
bash experiments/scripts/02_report_generation_transformers.sh
```

使用 vLLM GPT-OSS：

```bash
bash experiments/scripts/01_report_generation_vllm.sh
```

两个脚本均保存 Phase 1 contexts、工具执行结果和最终报告。

## 脚本列表

| 脚本 | 实验 |
|---|---|
| `00_verify_release.sh` | 模型路径、模板、模型矩阵和最终表格检查 |
| `01_report_generation_vllm.sh` | vLLM GPT-OSS 报告生成 |
| `02_report_generation_transformers.sh` | Transformers GPT-OSS 报告生成 |
| `03_static_rule_controller.sh` | Static Rule Controller |
| `04_zeroshot_poe.sh` | Poe zero-shot |
| `05_zeroshot_llavamed.sh` | LLaVA-Med zero-shot |
| `06_zeroshot_medgemma.sh` | MedGemma zero-shot |
| `07_zeroshot_kmve.sh` | KMVE 外部中心实验 |
| `08_nlg_evaluation.sh` | NLG 指标与 Bootstrap 95% CI |
| `09_thyclin_evaluation.sh` | ThyClin 与 Bootstrap 95% CI |
| `10_tool_ablation.sh` | 工具消融 |
| `11_verify_tables.sh` | 最终表格校验 |

只显示命令而不执行：

```bash
EXPERIMENT_CONFIG=experiments/scripts/config.example.sh \
DRY_RUN=1 bash experiments/scripts/02_report_generation_transformers.sh
```

只有在获得用于精确核验历史结果的文章补充材料时才需要设置 `EXPERIMENT_DATA_ROOT`。从原始
数据运行报告生成、评价和工具消融时，后续脚本直接使用 `OUTPUT_ROOT` 下新生成的结果。

`NLG_INHOUSE_GT_POLICY=embedded` 使用新生成结果 JSON 中保存的 SMU-HMC 参考报告。仅在获得
历史参考文件补充材料时，才将其设置为 `inhouse_csv`。
