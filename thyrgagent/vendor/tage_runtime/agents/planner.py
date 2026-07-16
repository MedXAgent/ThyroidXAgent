"""
Planner Agent
接收预处理后的结构化图像信息，生成分阶段执行计划
支持规则生成和LLM生成两种模式
"""
import os
import sys
import json
import re
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ImageInfo, ExecutionPlan, get_region_lobe


# 可用工具的详细描述（供LLM理解和规划使用）
TOOL_CAPABILITIES = {
    'gland_caption': {
        'name': '腺体描述生成',
        'description': '选取最能凸显甲状腺腺体整体的两张图像作为输入，生成腺体整体描述',
        'input': {
            'target': 'auto_select',
            'description': '自动选择两张最佳图像（优先选择original模态的双侧视图）'
        },
        'output': '腺体整体描述文本',
        'dependencies': [],
        'can_parallel': True
    },
    'nodule_segment': {
        'name': '结节分割+分类',
        'description': '对输入图像进行结节分割，同时输出良恶性诊断和TIRADS分级',
        'input': {
            'target': 'all | original_modal | specific_ids',
            'description': '支持批量处理多张图像'
        },
        'output': '分割掩码、结节检测状态、良恶性诊断(benign/malignant)、TIRADS分级(1-5)',
        'dependencies': [],
        'can_parallel': True
    },
    'tirads_classifier': {
        'name': 'TIRADS特征分类',
        'description': '分析结节的TIRADS特征，包括成分(COMPOSITION)、回声(ECHOGENICITY)、强回声灶(ECHOGENIC_FOCI)、边缘(MARGIN)、形态(SHAPE)',
        'input': {
            'target': 'nodule_detected',
            'description': '需要图像和对应的分割掩码，只能处理检测到结节的图像'
        },
        'output': '5个TIRADS分类任务的预测结果',
        'dependencies': ['nodule_segment'],
        'can_parallel': True
    },
    'spacing_predict': {
        'name': 'Spacing预测',
        'description': '预测图像的像素间距(mm/pixel)，用于计算物理尺寸',
        'input': {
            'target': 'all | specific_ids',
            'description': '支持批量处理多张图像'
        },
        'output': '每张图像的水平和垂直像素间距(mm)',
        'dependencies': [],
        'can_parallel': True
    },
    'nodule_fusion': {
        'name': '结节融合',
        'description': '根据区域和尺寸匹配，将多张图像中的结节融合为统一实例',
        'input': {
            'target': 'nodule_detected',
            'description': '需要分割结果（掩码路径）和图像信息（区域代码）'
        },
        'output': '融合后的结节实例列表，每个包含区域、尺寸、来源图像',
        'dependencies': ['nodule_segment'],
        'optional_dependencies': ['tirads_classifier', 'spacing_predict'],
        'can_parallel': False,
        'note': '通常放在最后执行，以便附加分类和尺寸信息'
    },
    'nkl_detector': {
        'name': '颈部淋巴结检测',
        'description': '检测颈部区域(region=NK)图像中是否存在淋巴结',
        'input': {
            'target': 'neck_region',
            'description': '仅处理region=NK的颈部图像'
        },
        'output': '是否包含淋巴结(has_lymph_node)及置信度',
        'dependencies': [],
        'can_parallel': True,
        'note': '仅在存在颈部区域图像时执行'
    },
    'gland_measure': {
        'name': '腺体测量',
        'description': '测量甲状腺各叶和峡部的尺寸',
        'input': {
            'target': 'gland_region',
            'description': '需要LL(侧切左叶)/ML(正切左叶)/LR(侧切右叶)/MR(正切右叶)/M(峡部)区域的图像，不要求完整5张'
        },
        'output': '格式化的测量报告句式，如"甲状腺左叶大小约47×15×17mm，右叶大小约49×16×17mm，峡部厚约3.9mm"',
        'dependencies': ['spacing_predict'],
        'can_parallel': True,
        'note': '根据已有区域图片选择性输入，缺少某项则不输出对应测量值'
    }
}


class PlannerAgent:
    """
    Planner Agent - 生成分阶段执行计划

    根据预处理后的图像信息，规划工具调用顺序和并行策略
    """

    def __init__(self, config, use_llm: bool = False, llm_manager=None):
        """
        初始化Planner

        Args:
            config: ToolConfig配置对象
            use_llm: 是否使用LLM生成计划(False则使用规则)
            llm_manager: 共享的LLM管理器实例
        """
        self.config = config
        self.use_llm = use_llm
        self._llm_manager = llm_manager

    def create_plan(self, image_infos: Dict[str, ImageInfo]) -> ExecutionPlan:
        """
        创建执行计划

        Args:
            image_infos: 预处理后的图像信息字典

        Returns:
            ExecutionPlan对象
        """
        if self.use_llm:
            return self._create_plan_with_llm(image_infos)
        else:
            return self._create_plan_rule_based(image_infos)

    def _create_plan_rule_based(self, image_infos: Dict[str, ImageInfo]) -> ExecutionPlan:
        """
        基于规则的计划生成

        使用语义化target，Executor负责解析为实际图像列表

        [2026-01-31 修改] 完全信任结节存在性分类器：
        - 当所有图像都无结节时，跳过所有结节相关工具，防止结节诊断幻觉
        - 移除了CDFI二次验证逻辑
        """
        plan = ExecutionPlan()

        # 分析图像
        all_image_ids = list(image_infos.keys())
        original_images = [iid for iid, info in image_infos.items()
                          if (info.modal if hasattr(info, 'modal') else info.get('modal')) == 'original']
        cdfi_images = [iid for iid, info in image_infos.items()
                      if (info.modal if hasattr(info, 'modal') else info.get('modal')) == 'cdfi']

        # 分析预处理结节检测结果
        has_nodule_images = [iid for iid, info in image_infos.items()
                            if (info.has_nodule if hasattr(info, 'has_nodule') else info.get('has_nodule')) is True]
        no_nodule_images = [iid for iid, info in image_infos.items()
                           if (info.has_nodule if hasattr(info, 'has_nodule') else info.get('has_nodule')) is False]

        # 检测是否所有图像都无结节
        all_no_nodule = len(has_nodule_images) == 0 and len(no_nodule_images) > 0

        # 按叶别分组
        left_lobe_images = []
        right_lobe_images = []
        bilateral_images = []

        for iid, info in image_infos.items():
            region = info.region if hasattr(info, 'region') else info.get('region', '')
            lobe = get_region_lobe(region)
            if lobe == 'left':
                left_lobe_images.append(iid)
            elif lobe == 'right':
                right_lobe_images.append(iid)
            elif lobe in ['bilateral', 'neck']:
                bilateral_images.append(iid)

        print(f"\n[Planner] 分析图像:")
        print(f"  总图像数: {len(all_image_ids)}")
        print(f"  Original模态: {len(original_images)}")
        print(f"  CDFI模态: {len(cdfi_images)}")
        print(f"  预处理检测有结节: {len(has_nodule_images)}")
        print(f"  预处理检测无结节: {len(no_nodule_images)}")
        print(f"  左叶: {len(left_lobe_images)}, 右叶: {len(right_lobe_images)}, 双侧/颈部: {len(bilateral_images)}")

        # 检测颈部区域图像（用于淋巴结检测）
        neck_images = [iid for iid, info in image_infos.items()
                      if (info.region if hasattr(info, 'region') else info.get('region', '')) == 'NK']

        # ==================== [2026-01-31 修改] 完全信任结节分类器 ====================
        # 当所有图像都无结节时，只执行非结节相关任务
        if all_no_nodule:
            print(f"  ✓ 所有图像预处理判断无结节，信任分类器结果，跳过结节相关工具")

            # 检测是否有腺体测量所需的区域图像 (LL/ML/LR/MR/M)
            measure_regions = {'LL', 'ML', 'LR', 'MR', 'M'}
            has_measure_images = any(
                (info.region if hasattr(info, 'region') else info.get('region', '')) in measure_regions
                for info in image_infos.values()
            )

            # ===== 阶段1: 腺体描述 + 腺体测量 (可并行) =====
            stage1_tasks = [
                {
                    'tool': 'gland_caption',
                    'target': 'auto_select',
                    'description': '生成甲状腺腺体整体描述'
                }
            ]

            if has_measure_images:
                stage1_tasks.append({
                    'tool': 'gland_measure',
                    'target': 'lobe_regions',  # LL/ML/LR/MR/M 区域
                    'description': '测量甲状腺各叶尺寸（需要LL/ML/LR/MR/M区域图像）'
                })

            plan.add_stage(
                stage_name="腺体分析",
                tasks=stage1_tasks
            )

            # ===== 阶段2: 颈部淋巴结检测 (仅在有NK区域图像时) =====
            if neck_images:
                plan.add_stage(
                    stage_name="颈部淋巴结检测",
                    tasks=[{
                        'tool': 'nkl_detector',
                        'target': 'neck_region',
                        'description': '检测颈部图像中的淋巴结'
                    }]
                )

            print(f"\n[Planner] 生成简化计划（无结节）: {len(plan.stages)} 个阶段")
            for stage in plan.stages:
                print(f"  阶段{stage['stage_id']}: {stage['stage_name']} ({len(stage['tasks'])} 个任务)")

            return plan
        # ==================== [修改结束] ====================

        # ---------------------- [2026-01-31 注释] 原CDFI二次验证逻辑 ----------------------
        # # 确定分割阶段的target策略
        # if all_no_nodule and cdfi_images:
        #     # 极端情况：所有图像预处理都判断无结节，但有CDFI图像
        #     # 对CDFI图像进行验证分割（CDFI通常针对疑似病灶区拍摄）
        #     print(f"  ⚠️ 极端情况: 所有图像预处理判断无结节，将对 {len(cdfi_images)} 张CDFI图像进行验证分割")
        #     segment_target = 'cdfi_modal'
        #     segment_desc = '对CDFI模态图像进行验证分割（预处理判断所有图像无结节，CDFI图像需二次验证）'
        # elif has_nodule_images:
        #     # 正常情况：只分割预处理检测到结节的图像
        #     segment_target = 'nodule_detected_preprocess'
        #     segment_desc = '对预处理检测到结节的图像进行分割'
        # else:
        #     # 没有任何图像（罕见）
        #     segment_target = 'all'
        #     segment_desc = '对所有图像进行结节分割'
        # ---------------------- [注释结束] ----------------------

        # [2026-01-31 修改] 有结节图像时的正常处理流程
        segment_target = 'nodule_detected_preprocess'
        segment_desc = '对预处理检测到结节的图像进行分割'

        # ===== 阶段1: 腺体描述 + 分割 + Spacing (可并行) =====
        plan.add_stage(
            stage_name="初始分析",
            tasks=[
                {
                    'tool': 'gland_caption',
                    'target': 'auto_select',
                    'description': '生成甲状腺腺体整体描述'
                },
                {
                    'tool': 'nodule_segment',
                    'target': segment_target,
                    'description': segment_desc
                },
                {
                    'tool': 'spacing_predict',
                    'target': 'nodule_detected_preprocess',  # [2026-01-31 修改] 只对有结节的图像预测spacing
                    'description': '预测有结节图像的像素间距'
                }
            ]
        )

        # ===== 阶段2: TIRADS特征分类 (依赖分割结果) =====
        plan.add_stage(
            stage_name="结节特征分析",
            tasks=[{
                'tool': 'tirads_classifier',
                'target': 'nodule_detected',  # 语义化: 只处理分割后检测到结节的图像
                'description': '对检测到结节的图像进行TIRADS特征分类'
            }]
        )

        # ===== 阶段3: 结节融合 =====
        plan.add_stage(
            stage_name="结节融合",
            tasks=[{
                'tool': 'nodule_fusion',
                'target': 'nodule_detected',
                'description': '融合多图像的结节信息为统一实例'
            }]
        )

        # ===== 阶段4: 颈部淋巴结检测 (仅在有NK区域图像时) =====
        if neck_images:
            plan.add_stage(
                stage_name="颈部淋巴结检测",
                tasks=[{
                    'tool': 'nkl_detector',
                    'target': 'neck_region',
                    'description': '检测颈部图像中的淋巴结'
                }]
            )

        print(f"\n[Planner] 生成计划: {len(plan.stages)} 个阶段")
        for stage in plan.stages:
            print(f"  阶段{stage['stage_id']}: {stage['stage_name']} ({len(stage['tasks'])} 个任务)")

        return plan

    def _create_plan_with_llm(self, image_infos: Dict[str, ImageInfo]) -> ExecutionPlan:
        """使用LLM生成计划"""
        if self._llm_manager is None:
            print("警告: LLM管理器未设置，使用规则生成")
            return self._create_plan_rule_based(image_infos)

        # ==================== [2026-01-31 修改] 无结节情况强制使用 rule-based ====================
        # 检测是否所有图像都无结节
        has_nodule_images = [iid for iid, info in image_infos.items()
                            if (info.has_nodule if hasattr(info, 'has_nodule') else info.get('has_nodule')) is True]
        no_nodule_images = [iid for iid, info in image_infos.items()
                           if (info.has_nodule if hasattr(info, 'has_nodule') else info.get('has_nodule')) is False]

        all_no_nodule = len(has_nodule_images) == 0 and len(no_nodule_images) > 0

        if all_no_nodule:
            # 无结节情况：强制使用 rule-based 计划，不依赖 LLM 判断
            print(f"[Planner LLM] 检测到所有 {len(no_nodule_images)} 张图像无结节，构建基础计划（跳过结节工具）")
            return self._create_plan_rule_based(image_infos)
        # ==================== [修改结束] ====================

        # 确保LLM已加载
        if not self._llm_manager.is_loaded():
            self._llm_manager.load()

        from openai_harmony import Message, Role, SystemContent, DeveloperContent, ReasoningEffort
        from datetime import datetime

        # 构建prompt
        prompt = self._build_planner_prompt(image_infos)

        # === DEBUG: 打印Planner Prompt ===
        print("\n" + "="*70)
        print("[Planner LLM] Prompt:")
        print("="*70)
        print(prompt[:3000] + "..." if len(prompt) > 3000 else prompt)
        print("="*70 + "\n")

        # 构建Harmony消息 - 使用LOW推理强度
        current_date = datetime.now().strftime("%Y-%m-%d")

        system_content = (
            SystemContent.new()
            .with_reasoning_effort(ReasoningEffort.LOW)
            .with_conversation_start_date(current_date)
        )
        system_msg = Message.from_role_and_content(Role.SYSTEM, system_content)

        developer_content = (
            DeveloperContent.new()
            .with_instructions(prompt)
        )
        developer_msg = Message.from_role_and_content(Role.DEVELOPER, developer_content)

        user_msg = Message.from_role_and_content(
            Role.USER,
            "请根据以上信息生成执行计划，只输出JSON格式。"
        )

        messages = [system_msg, developer_msg, user_msg]

        # 调用LLM
        response = self._llm_manager.generate_with_harmony(
            messages,
            max_new_tokens=2000,  # 增加token限制，避免JSON被截断
            temperature=0.3
        )

        # === DEBUG: 打印LLM Response ===
        print("\n" + "="*70)
        print("[Planner LLM] Response:")
        print("="*70)
        print(response[:3000] + "..." if len(response) > 3000 else response)
        print("="*70 + "\n")

        # 解析结果
        plan_json = self._extract_json(response)

        # === DEBUG: 打印提取的JSON ===
        if plan_json:
            print("[Planner LLM] 提取的JSON:")
            print(plan_json[:1500] + "..." if len(plan_json) > 1500 else plan_json)
            print()

        if plan_json:
            try:
                plan_dict = json.loads(plan_json)
                print("[Planner LLM] JSON解析成功!")
                return ExecutionPlan.from_dict(plan_dict)
            except json.JSONDecodeError as e:
                print(f"警告: JSON解析失败: {e}")

        print("警告: LLM输出解析失败，使用规则生成")
        return self._create_plan_rule_based(image_infos)

    def _extract_json(self, text: str) -> Optional[str]:
        """从文本中提取JSON"""
        # 尝试找到完整的JSON对象
        pattern = r'\{[\s\S]*"stages"[\s\S]*\}'
        match = re.search(pattern, text)
        if match:
            return match.group(0)

        # 备用方案: 找到第一个 { 和最后一个 }
        if '{' in text and '}' in text:
            start = text.find('{')
            end = text.rfind('}') + 1
            return text[start:end]

        return None

    def _build_planner_prompt(self, image_infos: Dict[str, ImageInfo]) -> str:
        """
        构建Planner的prompt

        给出工具能力和依赖，让LLM自主规划

        [2026-01-31 修改] 移除CDFI二次验证提示，完全信任结节分类器
        """
        # 格式化图像信息
        image_list = []
        for image_id, info in image_infos.items():
            if hasattr(info, 'to_dict'):
                info_dict = info.to_dict()
            else:
                info_dict = info
            image_list.append({
                'image_id': image_id,
                'region': info_dict.get('region'),
                'modal': info_dict.get('modal'),
                'has_nodule': info_dict.get('has_nodule')
            })

        # 格式化工具能力描述
        tools_desc = []
        for tool_name, tool_info in TOOL_CAPABILITIES.items():
            deps = tool_info.get('dependencies', [])
            deps_str = f" (依赖: {', '.join(deps)})" if deps else ""
            tools_desc.append(
                f"- **{tool_name}**: {tool_info['description']}\n"
                f"  - 输入target: {tool_info['input']['target']}\n"
                f"  - 输出: {tool_info['output']}{deps_str}"
            )

        # 统计 has_nodule 情况
        nodule_count = sum(1 for img in image_list if img.get('has_nodule') is True)
        no_nodule_count = sum(1 for img in image_list if img.get('has_nodule') is False)
        cdfi_count = sum(1 for img in image_list if img.get('modal') == 'cdfi')
        all_no_nodule = nodule_count == 0 and no_nodule_count > 0

        # ---------------------- [2026-01-31 注释] 原极端情况提示 ----------------------
        # # 极端情况提示
        # edge_case_hint = ""
        # if all_no_nodule and cdfi_count > 0:
        #     edge_case_hint = f"""
        # # ⚠️ 极端情况检测
        # **当前所有 {no_nodule_count} 张图像的预处理判断均为无结节。**
        #
        # 由于预处理分类器存在约 1.5% 的假阴性率，这可能是误判。请采取以下补救策略:
        # 1. **CDFI模态图像优先验证**: 现有 {cdfi_count} 张 CDFI 图像。CDFI 图像通常是医生针对疑似有结节区域拍摄的，应将其输入 `nodule_segment` 进行二次验证。
        # 2. **Original模态图像可信任**: 对于 `modal=original` 的图像，预处理判断较为可靠，无需额外分割验证。
        # 3. 因此，在分割阶段应使用 `"cdfi_modal"` 作为 target，而非 `"nodule_detected_preprocess"`。
        # """
        # ---------------------- [注释结束] ----------------------

        # [2026-01-31 修改] 新的无结节情况处理提示
        no_nodule_hint = ""
        if all_no_nodule:
            no_nodule_hint = f"""
# ✓ 无结节情况处理
**当前所有 {no_nodule_count} 张图像的预处理判断均为无结节。**

请信任预处理分类器的结果：
- **跳过所有结节相关工具**: 不要使用 `nodule_segment`、`tirads_classifier`、`nodule_fusion`
- 根据可用工具列表，自主选择合适的非结节相关工具执行
"""

        prompt = f"""# 角色
你是一个甲状腺超声诊断的工具调用规划器。

# 输入图像信息
共 {len(image_list)} 张预处理后的图像:
```json
{json.dumps(image_list, ensure_ascii=False, indent=2)}
```

# 预处理信息说明
每张图像的 `has_nodule` 字段来自预处理阶段的结节存在性二分类器:
- 模型性能: Accuracy=98.3%, Precision=96.5%, Recall=98.5%, F1=97.5%
- 使用阈值: 0.7295
- `has_nodule: true` → 高置信度检测到结节，应进行分割分类
- `has_nodule: false` → 高置信度无结节，**信任此判断，跳过结节相关工具**
- **你必须相信这个预处理信息**，只需对 `has_nodule=true` 的图像执行分割分类
{no_nodule_hint}
# 可用工具及其能力

{chr(10).join(tools_desc)}

# 规划要求
1. 理解工具间的依赖关系，合理安排阶段顺序
2. 无依赖的工具可放在同一阶段并行执行
3. 依赖其他工具输出的任务必须放在后面的阶段
4. 使用**语义化target**描述任务输入:
   - `"all"`: 所有图像
   - `"nodule_detected_preprocess"`: 预处理阶段判断有结节的图像 (has_nodule=true)
   - `"nodule_detected"`: 分割后确认有结节的图像 (执行时动态确定)
   - `"auto_select"`: 自动选择最佳图像
   - `"neck_region"`: 颈部区域图像 (region=NK)

# 输出格式
只输出JSON格式的执行计划，不要其他文字:
```json
{{
    "stages": [
        {{
            "stage_id": 1,
            "stage_name": "阶段名称",
            "tasks": [
                {{"tool": "工具名", "target": "语义化target", "description": "任务描述"}}
            ]
        }}
    ]
}}
```
"""
        return prompt


if __name__ == "__main__":
    # 测试代码
    from config import ToolConfig, ImageInfo

    # 创建测试数据
    test_infos = {
        'image_001': ImageInfo('image_001', '/path/1.png', '/orig/1.jpg', 'ML', 'original'),
        'image_002': ImageInfo('image_002', '/path/2.png', '/orig/2.jpg', 'M', 'cdfi'),
        'image_003': ImageInfo('image_003', '/path/3.png', '/orig/3.jpg', 'MR', 'original'),
    }

    # 创建Planner
    class DummyConfig:
        LLM_MODEL_NAME = "test"

    planner = PlannerAgent(DummyConfig(), use_llm=False)
    plan = planner.create_plan(test_infos)

    print("\n生成的执行计划:")
    print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
