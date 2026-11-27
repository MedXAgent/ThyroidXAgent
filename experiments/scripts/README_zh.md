# 实验脚本

分类脚本是复现完整实验的推荐入口。

## 配置

```bash
cd /path/to/ThyroidXAgent
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

编辑 `config.local.sh`，配置以下内容：

- `DATASET_ROOT`：下载后的 ThyroidOpenDB 仓库目录。
- `SMU_HMC_DATA_ROOT`、`KMVE_DATA_ROOT`、`ZJH_TS_IMAGE_ROOT`：三个解压后的数据目录。
- `MODEL_ROOT`：下载后的 ThyroidXAgent `model_weights` 目录。
- `OUTPUT_ROOT`：新实验结果的输出目录。
- `PYTHON_BIN`：`thyroid_agent` 环境中的 Python。
- `LLAVAMED_PYTHON`：LLaVA-Med 专用环境中的 Python。
- `GPT_OSS_TRANSFORMERS_MODEL`、`LLAVAMED_MODEL`、`MEDGEMMA_MODEL`：本地模型路径。
- `KMVE_CODE_ROOT`：KMVE_RG 源码目录。
- `POE_API_KEY`：API 实验使用的 Poe key。
- `TRANSLATE_LLAVAMED`：`1`（默认）经 Poe 把 LLaVA-Med 报告译成中文；论文中 LLaVA-Med 的结果按这些 `*_cn.json` 评分。
- `REPORT_GENERATION_GPU`、`LLAVAMED_GPU`、`MEDGEMMA_GPU`、`KMVE_GPU`、`THYCLIN_GPU`：GPU 编号。
- `REPORT_GENERATION_RUNTIME`：`transformers`（默认）或 `vllm`；评价 vLLM 结果前设为 `vllm`。
- `THYCLIN_STRUCTURING_BACKEND`：`poe`（默认，GPT-4o-mini）或 `local_transformers`，后者需设置 `THYCLIN_LOCAL_MODEL`（如 Qwen2.5-3B-Instruct）。
- `PAPER_DATA_ROOT`：论文数据包（补充表所用的归档报告与参考报告）。
- `CLINICIAN_RATINGS`：脚本 14 所需的医生评分（人类受试者数据，按申请提供）。
- `NLG_REFERENCE_SMU_HMC`：可选；数据包中事先分词的 SMU-HMC 参考报告（`nlg/references/smu_hmc_reference_tokenized.csv`）。论文中 SMU-HMC 的所有方法都与它比较。

`MAX_CASES` 留空时运行完整数据集；设置为正整数时限制每个数据集的病例数。

## 配置检查

```bash
bash experiments/scripts/00_verify_release.sh
```

## 报告生成

推荐使用进程内 Transformers GPT-OSS：

```bash
bash experiments/scripts/02_report_generation_transformers.sh
```

使用 vLLM 部署的 GPT-OSS：

```bash
bash experiments/scripts/01_report_generation_vllm.sh
```

两个脚本都会针对 SMU-HMC、KMVE 和 ZJH-TS 保存结构化诊断证据、医学工具输出和最终报告。

## 脚本列表

| 脚本 | 实验 |
|---|---|
| `00_verify_release.sh` | 运行环境、报告模板和模型矩阵检查 |
| `01_report_generation_vllm.sh` | vLLM GPT-OSS 端到端报告生成 |
| `02_report_generation_transformers.sh` | Transformers GPT-OSS 端到端报告生成 |
| `03_static_rule_controller.sh` | Static Rule Controller 基线 |
| `04_zeroshot_poe.sh` | Poe API zero-shot 基线 |
| `05_zeroshot_llavamed.sh` | LLaVA-Med zero-shot 基线 |
| `06_zeroshot_medgemma.sh` | MedGemma zero-shot 基线 |
| `07_zeroshot_kmve.sh` | KMVE 方法在 SMU-HMC 和 ZJH-TS 上的实验 |
| `08_nlg_evaluation.sh` | NLG 指标与 Bootstrap 95% CI |
| `09_thyclin_evaluation.sh` | ThyClin 指标与 Bootstrap 95% CI |
| `10_tool_ablation.sh` | 医学工具累积消融 |
| `11_paper_nlg_tables.sh` | 用论文的报告复现补充表 S14、S16（词汇指标）与 S17，并与发表的数值逐格比较 |
| `12_paper_clinical_tables.sh` | 用论文的结构化报告复现补充表 S15 与 S16（临床语义指标），并与发表的数值逐格比较 |
| `13_paper_template_exchange.sh` | 用论文的报告复现模板交换表（补充表 S19），并与发表的数值逐格比较 |
| `14_paper_clinician_validation.sh` | 复现 ThyClinScore 与医生评分的验证表（补充表 S18），并与发表的数值逐格比较；需要 `CLINICIAN_RATINGS`（医生评分，按申请提供） |

只打印命令而不执行：

```bash
EXPERIMENT_CONFIG=experiments/scripts/config.example.sh \
DRY_RUN=1 bash experiments/scripts/02_report_generation_transformers.sh
```
