# 公开版本端到端验收记录

验收日期：2026-07-30

验收目录：`Github_release/ThyroidXAgent`

验收输入：GitHub 公开代码、Hugging Face 公开权重、ThyroidOpenDB 原始数据和 DeepSeek API。

## 结论

公开版本可以完成安装、前端构建、智能体对话、SSE 事件流、图像/视频输入、医学工具执行、
三中心 Phase 1 与报告生成、NLG 评价和工具消融。验收中发现的公开数据适配与实验脚本问题
已在当前工作区修复。

## 已完成

| 验收项 | 结果 | 内容 |
|---|---|---|
| 公开克隆检查 | 通过 | 运行代码不依赖 `ReconstructionAgent_Release`、`TAge_development`、`/XYFS` 或外部 TAge 源码目录。 |
| Hugging Face 权重 | 通过 | 下载 97 个运行文件，约 8.0 GB；与发布清单一致，无残留未完成文件。 |
| 主环境创建 | 通过 | 从最终 `environments/thyroid_agent.yml` 新建空环境，完成全部 Conda/pip 依赖安装。 |
| 安装命令 | 通过 | 按 README 执行 `timm==1.0.24` 覆盖和 `pip install -e .`。 |
| Python 导入 | 通过 | Torch、Transformers、AutoGluon、Albumentations、PyRadiomics、SimpleITK、FastAPI、LangGraph、`thyrgagent`、`experiments` 均可导入。 |
| 模型配置检查 | 通过 | `model_root`、`tage_config_json`、`tage_runtime_root`、`dinov3_backbone` 均为 `exists`。 |
| 前端环境 | 通过 | Node 20.20.2、npm 10.8.2；Vite 生产构建完成，1586 个模块转换成功。 |
| 发布资产检查 | 通过 | 5 个权威文件哈希、150 个固定 ZJH-TS ID、39 行结果表、两套报告模板和 8/7/8 zero-shot 矩阵一致。 |
| DeepSeek 普通对话 | 通过 | Agent 动作选择、中文回复、历史事件和 SSE 完整返回。 |
| 前端 API 代理 | 通过 | 页面可访问，同源 `/api` 正常代理 Online Adapter。 |
| 完整报告工作流 | 通过 | 原始图像经过计划、批准、GPU 工具、证据和最终报告；18 个 SSE 事件连续，无 warnings。 |
| 视频输入 | 通过 | 超声视频完成关键帧提取并进入正常图像工作流。 |
| 结节详细分析 | 通过 | 候选结节分析动作能够调用医学工具并返回结构化证据。 |
| SMU-HMC 报告实验 | 通过 | 1 例阳性病例完成 DINOv3 分割、TI-RADS、腺体/淋巴结工具、Phase 1 和 `default` 报告。 |
| KMVE 报告实验 | 通过 | 1 例完成 Planner、6 个医学工具、Phase 1 和 `KMVE` 报告，`success=1/1`。 |
| ZJH-TS 报告实验 | 通过 | 1 例公开 manifest 完成 8 张图像、canonical ID、参考报告、Phase 1 和 `default` 报告。 |
| NLG 与 CI | 通过 | SMU-HMC、KMVE、ZJH-TS 各 1 例实际运行 BLEU、METEOR、ROUGE-L 和 10,000 次 Bootstrap。 |
| 工具消融 | 通过 | 三中心各 4 档配置，共 12/12 生成成功，12/12 NLG 评价成功。 |
| 实验脚本 | 通过 | `00` 至 `11` 全部通过 Shell 语法和 dry-run；`00`、`08`、`10` 已真实运行。 |
| 全新环境 GPU 验收 | 通过 | 新建环境中 1 例静态控制器完成 ROI、区域分类、结节分割、TI-RADS、spacing、融合和淋巴结检测。 |

## 已修复

| 问题 | 修复位置 |
|---|---|
| 主环境缺少 Albumentations、PyRadiomics 和 SimpleITK；PyRadiomics 需要兼容 pip 版本 | `environments/thyroid_agent.yml` |
| AutoGluon 安装的旧 timm 不含医学 DINOv3 backbone | README、环境文档、`thyrgagent/gpu_service.py` |
| 报告意图回复可能误称预处理已经开始 | `thyrgagent/llm.py` |
| README 将未发布的 `experiment_reproduction` 写成公开复现必需输入 | 根 README、实验 README、实验脚本配置 |
| 公开 ZJH-TS manifest 的 `data_dir/findings/impression` 字段无法直接加载 | `experiments/report_generation/datasets.py` |
| 公开 ZJH-TS ID 与固定 150 病例历史 ID 不一致 | 数据加载器和 `rebase_center353_manifest.py` |
| NLG 配置中的生成文件名与实际 runner 输出不一致 | `experiments/scripts/config.example.sh` |
| SMU-HMC NLG、静态基线和消融评价默认依赖未公开历史 CSV | `08_nlg_evaluation.sh`、`03_static_rule_controller.sh`、消融评价代码 |
| 工具消融只能读取冻结 Phase 1，不能使用新生成 contexts | `experiments/ablation/generate.py`、`10_tool_ablation.sh` |
| ThyClin 默认重复把公开 ZJH-TS 150 例按 159/150 两套口径执行 | `experiments/scripts/config.example.sh` |
| `00_verify_release.sh` 在 mock backend 下返回空模型检查 | `experiments/scripts/00_verify_release.sh` |

## 已知限制

- AutoGluon 1.5.0 声明 `timm<1.0.7`，医学 DINOv3 需要 `timm==1.0.24`。因此 `pip check`
  会报告这一条元数据冲突；AutoGluon 区域分类、TI-RADS 和 DINOv3 分割已在该组合下实际通过。
- 当前服务器为 V100，本轮未加载 GPT-OSS-20B。GPT-OSS 的 vLLM/Transformers 入口做了代码和命令检查，
  完整 Agent/报告流程使用 DeepSeek API 验收。
- Poe 真实请求因当前网络条件未执行；Poe CLI、数据加载、Prompt、图像选择和 dry-run 已通过。
- LLaVA-Med、MedGemma、KMVE 外部模型和 ThyClin 本地结构化需要各自外部 checkpoint，本轮公开克隆
  验收未重复加载这些模型。
- 本轮按三中心各 1 例进行功能验收，没有重跑 400/492/150 全量队列。
- 冻结历史 contexts、归档模型输出和逐病例历史分数不在 ThyroidOpenDB 中。它们只用于文章补充材料的
  历史数值核验，不是从公开原始数据重新运行实验的必要输入。

## 验收输出

- 报告生成：`experiments/outputs/acceptance/report_generation/`
- NLG：`experiments/outputs/acceptance/evaluation/nlg/`
- 工具消融：`experiments/outputs/acceptance/ablation/`
- 全新环境医学工具链：`experiments/outputs/acceptance/fresh_environment/`

## 发布前操作

1. 审阅当前 `git diff`。
2. 提交代码和本验收记录。
3. 在 Ampere 或更新架构 GPU 上加载 GPT-OSS-20B，重复 vLLM/Transformers 两个入口。
4. 网络可用时各执行一次 Poe protocol 和 OpenAI-compatible Poe 请求。
