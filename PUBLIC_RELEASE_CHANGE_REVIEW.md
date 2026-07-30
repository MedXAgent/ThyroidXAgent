# 公开版本修改审阅单

审阅日期：2026-07-30

审阅范围：当前工作区相对于 GitHub `main` 的全部未提交修改

审阅目的：在提交前逐项确认公开版本端到端验收中产生的修正

## 一、审阅结论摘要

本次修改主要解决以下问题：

1. 公开环境文件缺少医学工具实际需要的 Python 依赖。
2. AutoGluon 安装的旧版 `timm` 不包含项目使用的 DINOv3 backbone。
3. README 错误地将未公开的冻结实验数据写成公开复现的必需输入。
4. 报告生成代码不能直接读取 ThyroidOpenDB 公开 ZJH-TS manifest。
5. NLG 和工具消融默认依赖未公开的历史上下文或参考文件。
6. 部分实验脚本的默认输入文件名、数据集口径和实际输出不一致。
7. 普通对话可能让用户误以为报告工作流已经开始执行。

本次没有修改 Planner/ReAct 医学推理逻辑、医学模型算法、报告模板、MCP/REST 接口、前端实现或 skill 架构。

## 二、需要优先确认的口径

请在提交前确认以下项目：

- [ ] **接受 `timm==1.0.24` 作为运行版本。** AutoGluon 1.5.0 的依赖元数据要求 `timm<1.0.7`，因此 `pip check` 会报告一条冲突；但区域分类、TI-RADS 和 DINOv3 分割已在 `timm==1.0.24` 下实际运行通过。
- [ ] **接受公开 ZJH-TS 病例统一使用历史 canonical ID。** 公开 `Case_*` 会转换为 `Center353_Case_*`，用于匹配固定 150 病例名单和既有实验结果。
- [ ] **接受公开复现以原始数据重新运行为主。** README 不再要求 ThyroidOpenDB 必须包含未公开的 `experiment_reproduction` 目录。
- [ ] **接受 ZJH-TS 默认使用公开固定 150 病例 manifest。** 不再默认使用历史 159 病例 manifest，也不再同时重复运行 `center353` 和 `zjh_ts` 两套等价口径。
- [ ] **接受新生成 SMU-HMC 结果默认使用 `embedded` 参考报告。** 历史 `inhouse_csv` 仍保留为可选口径，但仅在获得文章补充材料时使用。
- [ ] **接受冻结 Phase 1 contexts、历史模型输出和逐病例历史分数仅作为可选文章补充材料。** 它们不再是从公开原始数据运行报告生成、NLG 和工具消融的必要输入。
- [ ] **接受报告意图回复明确说明工作流尚未启动。** 用户必须点击 `Start Report Workflow` 后才会创建任务并开始预处理。
- [ ] **接受将本次公开版本验收记录一并提交。** 新增 `PUBLIC_RELEASE_ACCEPTANCE.md`，记录实际通过项、限制和验收输出位置。

## 三、逐文件修改说明

### A. 环境与安装

#### 1. `environments/thyroid_agent.yml`

**原始信息**

- Conda 依赖写为未固定版本的 `pip`。
- 未声明 `albumentations`、`pyradiomics` 和 `simpleitk`。
- 从空环境安装后，医学工具相关模块不能完整导入或执行。

**修改后信息**

- `pip` 改为 `pip=25.2`。
- 新增 `albumentations==2.0.8`。
- 新增 `pyradiomics==3.0.1`。
- 新增 `simpleitk==2.5.3`。

**原因与影响**

- `pyradiomics==3.0.1` 在更新的 pip 构建流程下安装失败，固定 `pip=25.2` 后可以从 YAML 新建环境。
- 三个新增包分别对应图像增强、影像组学和医学图像处理运行依赖。
- 已从空环境创建并完成医学工具链实际运行。

#### 2. `environments/README.md`

**原始信息**

```bash
conda env create -f environments/thyroid_agent.yml
conda activate thyroid_agent
python -m pip install -e .
```

**修改后信息**

```bash
conda env create -f environments/thyroid_agent.yml
conda activate thyroid_agent
python -m pip install --no-deps --upgrade "timm==1.0.24"
python -m pip install -e .
```

**原因与影响**

- AutoGluon 会安装不含 `vit_small_patch16_dinov3.lvd1689m` 的旧版 `timm`。
- 显式覆盖后，DINOv3 医学分割 backbone 可以被找到。

#### 3. `environments/README_zh.md`

与英文环境文档进行同样修改，保证中英文安装命令一致。

### B. 根 README 与实验说明

#### 4. `README.md`

**原始信息**

- 主环境安装后直接执行 `pip install -e .`，没有处理 DINOv3 所需的 `timm` 版本。
- 配置检查只要求 `model_root`、`tage_config_json`、`tage_runtime_root` 存在。
- 实验复现要求数据集中存在 `experiment_reproduction`，并将其中的冻结 contexts、归档输出和评价输入写成必需文件。
- ZJH-TS、SMU-HMC 和 KMVE 的公开原始数据目录说明不够明确。
- SMU-HMC NLG 示例默认使用 `inhouse_csv`。

**修改后信息**

- 安装步骤新增 `timm==1.0.24` 覆盖命令。
- Hugging Face 说明明确模型仓库和数据集仓库均需先获得访问权限。
- 配置检查前显式设置 `THYRG_TOOL_BACKEND=local`。
- 配置检查新增必需项 `dinov3_backbone`。
- 实验复现改为从 ThyroidOpenDB 下载并解压 SMU-HMC、KMVE、ZJH-TS 原始数据。
- 配置表改为说明三个真实数据目录及其应包含的文件结构。
- 删除将 `experiment_reproduction` 写成公开数据必需目录的说明。
- SMU-HMC 新生成结果的 NLG 示例改为 `--gt-policy embedded`。
- 历史 `inhouse_csv` 说明为可选文章补充材料口径。

**原因与影响**

- README 与公开 Hugging Face 数据实际内容一致。
- 用户可以从公开原始图像重新生成 Phase 1、报告和评价结果。
- 不再声称公开数据链接包含实际上未发布的历史实验缓存。

#### 5. `README_zh.md`

与英文根 README 一对一同步上述修改，中文用户看到的安装、下载、配置和实验口径保持一致。

#### 6. `experiments/README.md`

**原始信息**

- 要求设置 `THYRG_EXPERIMENT_DATA_ROOT` 指向 `experiment_reproduction`。
- `verify --scope all` 会检查未公开的冻结数据。
- ZJH-TS zero-shot 示例依赖历史 Windows 路径 manifest。
- SMU-HMC NLG 示例默认使用历史 CSV。

**修改后信息**

- 改为配置公开原始数据目录，并由报告生成脚本新建 Phase 1 contexts。
- 冻结 contexts、归档输出和逐病例历史指标明确为可选文章补充材料。
- 公开验证命令改为：

```bash
THYRG_TOOL_BACKEND=local python -m thyrgagent.gpu_service --check-config
python -m experiments.cli verify --scope public
python -m experiments.cli verify-tables
```

- ZJH-TS zero-shot 示例改用 ThyroidOpenDB 的 `test_150cases_manifest.csv`。
- 新生成 SMU-HMC 结果默认使用 `embedded` ground truth。

#### 7. `experiments/scripts/README.md`

**原始信息**

- 将 `EXPERIMENT_DATA_ROOT` 写成必填配置。
- `00_verify_release.sh` 描述为检查下载数据和全部实验历史文件。

**修改后信息**

- 主要配置改为 `INHOUSE_DATA_ROOT`、`KMVE_DATA_ROOT` 和 `CENTER353_IMAGE_ROOT`。
- `EXPERIMENT_DATA_ROOT` 仅在拥有历史文章补充材料时设置。
- 说明报告生成、评价和消融默认读取 `OUTPUT_ROOT` 下的新输出。
- 说明 `NLG_INHOUSE_GT_POLICY=embedded` 与可选 `inhouse_csv` 的用途。

#### 8. `experiments/scripts/README_zh.md`

与英文脚本说明进行同样修改，保持公开复现口径一致。

#### 9. `experiments/zeroshot/README.md`

**原始信息**

- ZJH-TS Poe 示例直接使用历史 159 病例 manifest。
- 依赖 Windows 本地路径到服务器路径的人工映射。

**修改后信息**

- 先运行 `rebase_center353_manifest`，将公开 150 病例 manifest 转换为带实际图像路径的本地 manifest。
- Poe zero-shot 直接读取转换后的 manifest。

**影响**

- Zero-shot 脚本可以面向公开 ThyroidOpenDB 目录运行，不再要求历史 Windows 数据路径。
- 本轮未执行 Poe 真实网络请求，但 CLI、数据加载、Prompt、图像选择和 dry-run 已通过。

#### 10. `experiments/reproduction.example.json`

**原始信息**

```json
"data_root": "/path/to/private_repro"
```

**修改后信息**

```json
"data_root": "/path/to/article_supplement"
```

**原因与影响**

- 避免将该可选目录描述为来源不明的 private 数据包。
- 明确其用途是精确核验历史结果的文章补充材料。

### C. 运行时行为

#### 11. `thyrgagent/gpu_service.py`

**原始行为**

- `python -m thyrgagent.gpu_service --check-config` 只检查权重根目录、配置 JSON 和内迁 TAge runtime。
- 即使安装的 `timm` 不包含 DINOv3 模型，检查仍可能显示全部通过，问题要到实际分割时才暴露。

**修改后行为**

- local backend 配置检查新增 `_dinov3_check()`。
- 检查 `timm.is_model("vit_small_patch16_dinov3.lvd1689m")`。
- 输出当前 `timm_version`。
- DINOv3 backbone 不存在或 `timm` 导入失败时，将必需项标记为 `missing`，并返回错误信息。

**影响**

- 用户可在启动服务前发现错误环境。
- 不改变实际模型推理算法，仅增强启动前检查。

#### 12. `thyrgagent/llm.py`

**原始行为**

- 当 Agent 选择 `offer_report_workflow` 时，回复可能使用“先预处理并设计诊断计划”等表述。
- 用户可能误解为聊天回复已经创建、排队或启动了报告工作流。

**修改后行为**

- System prompt 明确要求：工作流尚未启动，预处理和 GPU 工具均未执行。
- 要求用户点击 `Start Report Workflow` 才创建任务。
- fallback 中文回复同步改为明确的未启动状态。

**影响**

- 只调整可观察状态的说明，不改变动作选择、报告流程或审批逻辑。

### D. 公开 ZJH-TS 数据兼容

#### 13. `experiments/report_generation/datasets.py`

**原始行为**

- 只支持历史 Center353 manifest 字段：`report_id`、`raw_image_paths`、`ground_truth`、`case_id`、`report_no`。
- 需要 manifest 已包含可用的绝对图像路径。
- 不能直接读取公开 manifest 的 `data_dir`、`findings` 和 `impression`。

**修改后行为**

- 新增 `canonical_center353_report_id()`：
  - `Case_001_Report_1` → `Center353_Case_001_Report_1`
  - 已是历史 ID 的值保持不变。
- 若有 `raw_image_paths`，继续兼容历史 manifest。
- 若没有 `raw_image_paths`，根据 `data_dir` 在 `<root>/<data_dir>/Images` 中发现图像；没有 `Images` 子目录时回退到病例目录。
- 若没有 `ground_truth`，由以下字段构建：
  - `findings` → `超声所见：...`
  - `impression` → `超声提示：...`
- 可从 `data_dir` 自动解析 `case_id` 和 `report_no`。

**影响**

- 历史 Center353 manifest 仍可使用。
- 公开 ZJH-TS manifest 可直接用于图像到 Phase 1、报告生成和 NLG。
- 病例 ID 会统一到历史 150 病例名单使用的格式。

#### 14. `experiments/zeroshot/rebase_center353_manifest.py`

**原始行为**

- 只会替换历史 `raw_image_paths` 和 `raw_report_dir` 中的路径前缀。
- 公开 manifest 没有这些路径字段时无法生成可运行的 zero-shot manifest。

**修改后行为**

- 同步执行 canonical report ID 转换。
- 支持从 `data_dir/Images` 自动发现公开图像。
- 排除文件名含 `mask` 或 `roi_` 的派生图像。
- 从 `findings` 和 `impression` 构建 `ground_truth`。
- 从 `data_dir` 补齐 `case_id`、`report_no` 和 `raw_report_dir`。
- 输出 CSV 时自动补充缺失字段列。

**影响**

- 同一工具同时兼容历史 Center353 manifest 和公开 ZJH-TS manifest。

### E. 实验配置与脚本默认值

#### 15. `experiments/scripts/config.example.sh`

**原始信息 → 修改后信息**

| 配置项 | 原始值 | 修改后值 |
|---|---|---|
| `EXPERIMENT_DATA_ROOT` | `${DATASET_ROOT}/experiment_reproduction` | 空字符串，可选文章补充材料 |
| `INHOUSE_DATA_ROOT` | 假定数据已位于下载仓库特定目录 | 明确指向解压后的 SMU-HMC `Batch*` 目录 |
| `INHOUSE_TEST_SET` | 位于 `INHOUSE_DATA_ROOT` | 位于公开仓库 `MedXAgentDatasets/SMU-HMC/test_set_single.json` |
| `KMVE_DATA_ROOT` | `${DATASET_ROOT}/KMVE` | 明确指向解压后的 KMVE 目录 |
| `CENTER353_MANIFEST_SOURCE` | 历史 159 病例 manifest | 公开 `test_150cases_manifest.csv` |
| `CENTER353_IMAGE_ROOT` | 历史 `[353]ReportData` 路径 | 解压后的公开 ZJH-TS 目录 |
| `CENTER353_MANIFEST_REBASED` | `center353_159_rebased.csv` | `zjh_ts_150_rebased.csv` |
| `PHASE1_COMPARE` | `1` | `0`；仅有冻结 contexts 时手动设为 `1` |
| `NLG_INPUT_INHOUSE` | `generated_reports_inhouse.json` | `generated_reports_thyrgagent_inhouse.json` |
| `NLG_INPUT_KMVE` | `generated_reports_kmve.json` | `generated_reports_thyrgagent_usdata.json` |
| `NLG_INPUT_CENTER353` | `generated_reports_center353.json` | `generated_reports_thyrgagent_center353.json` |
| `NLG_DATASETS` | `inhouse kmve center353 zjh_ts` | `inhouse kmve zjh_ts` |
| `NLG_INHOUSE_GT_POLICY` | 无；脚本硬编码 `inhouse_csv` | 默认 `embedded`，可改为 `inhouse_csv` |
| `THYCLIN_DATASETS` | `inhouse kmve center353 zjh_ts` | `inhouse kmve zjh_ts` |
| `ABLATION_DATASETS` | `inhouse kmve center353 zjh_ts` | `inhouse kmve zjh_ts` |

**原因与影响**

- 修正实际报告生成器输出文件名，避免评价脚本找不到结果。
- `center353` 和 `zjh_ts` 在这里指向同一公开数据，删除重复评价入口。
- 报告生成内部仍保留 `center353` 数据集 key，以兼容既有代码和输出目录。

#### 16. `experiments/scripts/_common.sh`

**原始行为**

- 无论是否配置历史数据目录，都会导出 `THYRG_EXPERIMENT_DATA_ROOT=""`。

**修改后行为**

- 非空时才导出该环境变量。
- 为空时执行 `unset THYRG_EXPERIMENT_DATA_ROOT`。

**影响**

- 让 Python 配置加载器使用自身默认行为，避免空路径被误解析成当前目录或必需目录。

#### 17. `experiments/scripts/00_verify_release.sh`

**原始行为**

- 强制要求 `EXPERIMENT_DATA_ROOT` 存在。
- 使用 `verify --scope all` 检查未公开历史数据。
- GPU 配置检查可能继承 mock backend，从而没有真正检查医学模型路径。

**修改后行为**

- 删除历史数据目录的强制检查。
- 强制使用 `THYRG_TOOL_BACKEND=local` 运行模型配置检查。
- 改为 `verify --scope public`，只检查公开 release 资产。

**影响**

- 用户只下载公开代码、公开权重和公开原始数据即可通过发布检查。

#### 18. `experiments/scripts/03_static_rule_controller.sh`

**原始行为**

- SMU-HMC 静态基线 NLG 固定使用 `inhouse_csv`。
- ZJH-TS 展示标签为 `ZJH-TS-159`。

**修改后行为**

- SMU-HMC 使用可配置的 `NLG_INHOUSE_GT_POLICY`，默认 `embedded`。
- 标签改为 `ZJH-TS`，与公开固定 150 病例口径一致。

#### 19. `experiments/scripts/08_nlg_evaluation.sh`

**原始行为**

- SMU-HMC NLG 固定传入 `inhouse_csv`。

**修改后行为**

- 改为 `${NLG_INHOUSE_GT_POLICY:-embedded}`。

**影响**

- 新生成结果不再依赖未公开 CSV；历史精确核验仍可显式选择 `inhouse_csv`。

#### 20. `experiments/scripts/10_tool_ablation.sh`

**原始行为**

- 要求 `EXPERIMENT_DATA_ROOT` 存在。
- 工具消融只能从冻结历史 Phase 1 contexts 生成报告。
- SMU-HMC 评价口径由 Python 代码固定决定。

**修改后行为**

- 改为要求本次报告生成输出目录 `REPORT_GENERATION_RESULT_ROOT` 存在。
- 生成阶段传入 `--phase1-root`，读取新生成的 Phase 1 contexts。
- 评价阶段传入 `--inhouse-gt-policy`。

**影响**

- 工具消融可完整接在公开原始数据报告生成之后运行。

### F. 工具消融 Python 实现

#### 21. `experiments/ablation/generate.py`

**原始行为**

- `run_ablation()` 只通过 `list_contexts()` 读取 reproduction data 中的冻结 contexts。

**修改后行为**

- 新增 `--phase1-root` 参数。
- 指定后读取：
  - `inhouse/phase1_contexts`
  - `kmve/phase1_contexts`
  - `center353/phase1_contexts`（公开 `zjh_ts` 的内部目录）
- 继续应用固定病例 ID 筛选和 `--max-cases`。
- 未指定 `--phase1-root` 时保留历史冻结 contexts 路径，兼容文章补充材料。

**影响**

- 新旧两种复现入口均保留，没有删除历史精确核验能力。

#### 22. `experiments/ablation/evaluate.py`

**原始行为**

- SMU-HMC 强制使用 `inhouse_csv`，其他中心使用 `embedded`。

**修改后行为**

- 新增 `--inhouse-gt-policy {embedded,inhouse_csv}`。
- 默认值为 `embedded`。
- 调用 NLG 评价时按该参数选择 SMU-HMC ground truth。

**影响**

- 与 NLG 主脚本、静态基线和公开原始数据复现保持一致。

### G. 新增验收记录

#### 23. `PUBLIC_RELEASE_ACCEPTANCE.md`

**原始状态**

- 仓库没有一份针对公开 clone、公开权重和公开数据的端到端验收记录。

**新增内容**

- 记录环境安装、前端构建、DeepSeek Agent、SSE、图像/视频、报告工作流、三中心实验、NLG 和工具消融的实际结果。
- 记录本轮发现并修复的问题。
- 记录已知限制：`timm` 元数据冲突、V100 未加载 GPT-OSS、Poe 网络请求及外部 checkpoint 模型未复测。
- 记录本轮只做三中心各 1 例功能验收，没有重跑论文全量队列。

**是否提交**

- 该文件属于发布工程验收记录，不参与运行。
- 请确认是否希望将它保留在公开 GitHub 仓库；如果只希望内部留档，可在提交前移出仓库。

## 四、明确未修改的部分

以下部分本次没有改变：

- Planner 的医学任务规划逻辑。
- ReAct Executor 的工具选择与恢复逻辑。
- 各医学模型的预处理、推理算法和后处理算法。
- `default` 与 `KMVE` 两套报告模板及检索生成逻辑。
- LangGraph 状态图和人工审批节点。
- MCP Server 暴露的高层 workflow API。
- Online Adapter 的 REST/SSE 接口契约。
- 前端页面、组件、样式和交互。
- 视频关键帧提取与区域分类逻辑。
- Skill 定义和 Agent skill 调用架构。

## 五、验收覆盖与未复测项

本次已经实际通过：

- 全新 Conda 环境创建与依赖导入。
- 前端生产构建。
- DeepSeek 普通对话、SSE、图像、视频和完整报告工作流。
- SMU-HMC、KMVE、ZJH-TS 各 1 例图像到 Phase 1 和最终报告。
- 三中心 NLG 实际计算。
- 三中心四档工具消融，共 12 组生成和评价。
- 全新环境下医学 GPU 工具链。
- `00` 至 `11` 实验脚本语法和 dry-run。

根据当前决定，本轮不再重复测试以下外部运行项：

- GPT-OSS-20B vLLM/Transformers 实际加载。
- Poe 真实网络请求。
- 需要外部 checkpoint 的 LLaVA-Med、MedGemma、KMVE 原方法。
- ThyClin 本地模型结构化。

这些入口本次没有新增核心推理算法，主要沿用已整理的模型/API 调用路径；其未复测状态已在验收记录中明确说明。

## 六、最终提交确认

- [ ] 已审阅并接受环境依赖修改。
- [ ] 已审阅并接受 README 的公开数据复现说明。
- [ ] 已审阅并接受 ZJH-TS 150 病例与 canonical ID 口径。
- [ ] 已审阅并接受 SMU-HMC `embedded` ground-truth 默认值。
- [ ] 已审阅并接受工具消融读取新 Phase 1 contexts。
- [ ] 已审阅并接受报告工作流未启动提示语。
- [ ] 决定将 `PUBLIC_RELEASE_ACCEPTANCE.md` 提交到公开仓库。
- [ ] 当前修改可以提交；或在下方列出需要继续调整的项目。

待调整项目：

```text

```
