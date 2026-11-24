"""
Executor Agent
支持两种模式：
1. StaticExecutorAgent: 静态按阶段执行Planner的计划
2. ReactExecutorAgent: ReAct模式，LLM动态决策工具调用
"""
import os
import sys
import json
from typing import Dict, List, Any, Optional

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ToolConfig, ImageInfo, ExecutionPlan


def _case_mask_dir(config, image_infos, image_ids) -> str:
    """分割掩码写入该病例的临时目录（与 ROI 图同在 TEMP_DIR/cases/<键>/ 下），避免不同病例的同名掩码互相覆盖；
    图像不在病例目录中时用 TEMP_DIR/masks。"""
    for image_id in image_ids:
        info = (image_infos or {}).get(image_id)
        if info is None:
            continue
        path = info.path if hasattr(info, 'path') else info.get('path')
        if not path:
            continue
        roi_dir = os.path.dirname(os.path.abspath(path))
        case_dir = os.path.dirname(roi_dir)
        if os.path.basename(roi_dir) == 'roi_images' and os.path.basename(os.path.dirname(case_dir)) == 'cases':
            return os.path.join(case_dir, 'masks')
    return os.path.join(config.TEMP_DIR, 'masks')


class StaticExecutorAgent:
    """
    Static Executor Agent - 按阶段静态执行计划

    - 每个阶段内的任务批量并行执行
    - 阶段间顺序执行，收集结果更新上下文
    - 适合快速执行，不需要LLM参与
    """

    def __init__(self, config: ToolConfig):
        """
        初始化Executor

        Args:
            config: ToolConfig配置对象
        """
        self.config = config
        self._tools = {}
        self._tools_loaded = False

        # 执行上下文
        self.context = {
            'image_infos': {},
            'segment_results': [],
            'spacing_results': [],
            'classification_results': [],
            'gland_caption': None,
            'gland_measure_result': None,
            'fusion_result': None,
            'nodule_detected_images': [],  # 检测到结节的图像ID列表
            'nkl_results': []  # 颈部淋巴结检测结果
        }

    def _load_tools(self):
        """延迟加载所有工具"""
        if self._tools_loaded:
            return

        print("\n[Executor] 加载工具...")

        from tools.gland_caption import GlandCaptionTool
        from tools.gland_measure import GlandMeasureTool
        from tools.nodule_segment import NoduleSegmentTool
        from tools.spacing_predict import SpacingPredictTool
        from tools.tirads_classifier import TIRADSClassifierTool
        from tools.nodule_fusion import NoduleFusionTool
        from tools.nkl_detector import NKLDetectorTool

        self._tools = {
            'gland_caption': GlandCaptionTool(self.config),
            'gland_measure': GlandMeasureTool(self.config),
            'nodule_segment': NoduleSegmentTool(self.config),
            'spacing_predict': SpacingPredictTool(self.config),
            'tirads_classifier': TIRADSClassifierTool(self.config),
            'nodule_fusion': NoduleFusionTool(self.config),
            'nkl_detector': NKLDetectorTool(self.config)
        }

        self._tools_loaded = True
        print(f"[Executor] 工具加载完成: {list(self._tools.keys())}")

    def execute(
        self,
        plan: ExecutionPlan,
        image_infos: Dict[str, ImageInfo],
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        执行整个计划

        Args:
            plan: 执行计划
            image_infos: 预处理后的图像信息
            verbose: 是否输出详细日志

        Returns:
            执行结果上下文
        """
        self._load_tools()

        # ==================== [2026-02-01 修改] 完整重置上下文 ====================
        # 必须在每次执行前完整重置，否则前一个病例的结果会污染当前病例
        self.context = {
            'image_infos': image_infos,
            'segment_results': [],
            'spacing_results': [],
            'classification_results': [],
            'gland_caption': None,
            'gland_measure_result': None,
            'fusion_result': None,
            'nodule_detected_images': [],
            'nkl_results': []
        }
        # ==================== [修改结束] ====================

        print("\n" + "="*70)
        print("Executor Agent - 执行计划")
        print("="*70)
        print(f"计划包含 {len(plan.stages)} 个阶段")

        # 按阶段执行
        for stage in plan.stages:
            self._execute_stage(stage, verbose)

        print("\n" + "="*70)
        print("计划执行完成")
        print("="*70)

        return self.context

    def _execute_stage(self, stage: Dict, verbose: bool = True):
        """执行单个阶段"""
        stage_id = stage['stage_id']
        stage_name = stage['stage_name']
        tasks = stage['tasks']

        print(f"\n{'─'*70}")
        print(f"[阶段 {stage_id}] {stage_name}")
        print(f"{'─'*70}")

        for task in tasks:
            self._execute_task(task, verbose)

    def _execute_task(self, task: Dict, verbose: bool = True):
        """
        执行单个任务

        支持语义化target字段:
        - 'all': 所有图像
        - 'nodule_detected': 检测到结节的图像
        - 'original_modal': original模态图像
        - 'auto_select': 自动选择
        - 或具体的图像ID列表
        """
        tool_name = task['tool']
        # 支持新的target字段，兼容旧的images字段
        target = task.get('target', task.get('images', []))
        description = task.get('description', '')

        if verbose:
            print(f"\n  [任务] {tool_name}: {description}")
            print(f"    target: {target}")

        if tool_name not in self._tools:
            print(f"  警告: 未知工具 {tool_name}")
            return

        tool = self._tools[tool_name]

        # 解析语义化target为实际图像列表
        resolved_images = self._resolve_target(target)
        if verbose and isinstance(target, str):
            print(f"    解析后图像: {resolved_images}")

        # 根据工具类型准备输入并执行
        if tool_name == 'gland_caption':
            result = self._execute_gland_caption(tool, resolved_images)
            self.context['gland_caption'] = result

        elif tool_name == 'nodule_segment':
            results = self._execute_nodule_segment(tool, resolved_images)
            self.context['segment_results'] = results
            # 更新检测到结节的图像列表
            self.context['nodule_detected_images'] = [
                r['image_id'] for r in results
                if r.get('success') and r.get('nodule_detected')
            ]
            if verbose:
                print(f"  检测到结节的图像: {self.context['nodule_detected_images']}")

        elif tool_name == 'spacing_predict':
            results = self._execute_spacing_predict(tool, resolved_images)
            self.context['spacing_results'] = results

        elif tool_name == 'tirads_classifier':
            # 只处理检测到结节的图像
            results = self._execute_tirads_classifier(tool, resolved_images)
            self.context['classification_results'] = results

        elif tool_name == 'nodule_fusion':
            result = self._execute_nodule_fusion(tool)
            self.context['fusion_result'] = result

        elif tool_name == 'gland_measure':
            result = self._execute_gland_measure(tool, resolved_images)
            self.context['gland_measure_result'] = result

        elif tool_name == 'nkl_detector':
            results = self._execute_nkl_detector(tool, resolved_images)
            self.context['nkl_results'] = results

    def _resolve_target(self, target) -> List[str]:
        """
        解析语义化target为实际图像ID列表

        Args:
            target: 语义化target或图像ID列表

        Returns:
            图像ID列表
        """
        image_infos = self.context['image_infos']

        if isinstance(target, list):
            # 已经是具体ID列表
            return target

        if target == 'all':
            return list(image_infos.keys())

        elif target == 'nodule_detected':
            return self.context.get('nodule_detected_images', [])

        elif target == 'original_modal':
            return [
                iid for iid, info in image_infos.items()
                if (info.modal if hasattr(info, 'modal') else info.get('modal')) == 'original'
            ]

        elif target == 'cdfi_modal':
            return [
                iid for iid, info in image_infos.items()
                if (info.modal if hasattr(info, 'modal') else info.get('modal')) == 'cdfi'
            ]

        elif target == 'auto_select':
            # 自动选择由工具内部处理
            return 'auto_select'

        elif target == 'neck_region':
            # 返回区域=NK的图像
            return [
                iid for iid, info in image_infos.items()
                if (info.region if hasattr(info, 'region') else info.get('region', '')) == 'NK'
            ]

        elif target == 'nodule_detected_preprocess':
            # 返回预处理阶段判断有结节的图像 (has_nodule=true)
            return [
                iid for iid, info in image_infos.items()
                if (info.has_nodule if hasattr(info, 'has_nodule') else info.get('has_nodule')) is True
            ]

        else:
            # 未知target，返回空列表
            print(f"  警告: 未知target '{target}'，返回空列表")
            return []

    def _execute_gland_caption(self, tool, images) -> Dict[str, Any]:
        """执行腺体描述生成"""
        infos_dict = {}
        for image_id, info in self.context['image_infos'].items():
            if hasattr(info, 'to_dict'):
                infos_dict[image_id] = info.to_dict()
            else:
                infos_dict[image_id] = info

        return tool.generate_caption(
            image_infos=infos_dict,
            image_ids=images if images != 'auto_select' else None
        )

    def _execute_nodule_segment(self, tool, images) -> List[Dict]:
        """执行结节分割"""
        image_infos = self.context['image_infos']

        if isinstance(images, list):
            target_images = images
        else:
            target_images = list(image_infos.keys())

        output_dir = _case_mask_dir(self.config, image_infos, target_images)
        items = []
        for image_id in target_images:
            if image_id in image_infos:
                info = image_infos[image_id]
                path = info.path if hasattr(info, 'path') else info.get('path')
                items.append({
                    'image_path': path,
                    'image_id': image_id,
                    'output_dir': output_dir
                })

        return tool.execute_batch(items)

    def _execute_spacing_predict(self, tool, images) -> List[Dict]:
        """执行Spacing预测"""
        image_infos = self.context['image_infos']

        if isinstance(images, list):
            target_images = images
        else:
            target_images = list(image_infos.keys())

        items = []
        for image_id in target_images:
            if image_id in image_infos:
                info = image_infos[image_id]
                path = info.path if hasattr(info, 'path') else info.get('path')
                items.append({
                    'image_path': path,
                    'image_id': image_id
                })

        return tool.execute_batch(items)

    def _execute_tirads_classifier(self, tool, images) -> List[Dict]:
        """执行TIRADS特征分类"""
        if images == 'nodule_detected':
            target_images = self.context['nodule_detected_images']
        elif isinstance(images, list):
            target_images = [i for i in images if i in self.context['nodule_detected_images']]
        else:
            target_images = self.context['nodule_detected_images']

        if not target_images:
            print("  没有检测到结节的图像，跳过分类")
            return []

        segment_map = {r['image_id']: r for r in self.context['segment_results'] if r.get('success')}
        image_infos = self.context['image_infos']

        items = []
        for image_id in target_images:
            if image_id in segment_map and image_id in image_infos:
                seg_result = segment_map[image_id]
                info = image_infos[image_id]
                path = info.path if hasattr(info, 'path') else info.get('path')
                items.append({
                    'image_path': path,
                    'mask_path': seg_result['mask_path'],
                    'image_id': image_id
                })

        if not items:
            print("  没有有效的分割结果，跳过分类")
            return []

        return tool.execute_batch(items)

    def _execute_nodule_fusion(self, tool) -> Dict[str, Any]:
        """执行结节融合"""
        return tool.fuse_nodules(
            image_infos=self.context['image_infos'],
            segment_results=self.context['segment_results'],
            classification_results=self.context['classification_results'],
            spacing_results=self.context['spacing_results']
        )

    def _execute_gland_measure(self, tool, images) -> Dict[str, Any]:
        """执行腺体测量"""
        image_infos = self.context['image_infos']

        # 构建image_id到region的映射
        image_regions = {}
        infos_dict = {}
        for img_id, info in image_infos.items():
            region = info.region if hasattr(info, 'region') else info.get('region', '')
            image_regions[img_id] = region
            if hasattr(info, 'to_dict'):
                infos_dict[img_id] = info.to_dict()
            else:
                infos_dict[img_id] = info

        # 只选择适用于测量的区域图像 (LL, ML, LR, MR, M)
        valid_regions = {'LL', 'ML', 'LR', 'MR', 'M'}
        if isinstance(images, list):
            target_ids = [i for i in images if image_regions.get(i) in valid_regions]
        else:
            target_ids = [img_id for img_id, region in image_regions.items() if region in valid_regions]

        if not target_ids:
            print("  没有适用于测量的区域图像(LL/ML/LR/MR/M)")
            return {'success': False, 'error': '没有适用于测量的区域图像'}

        return tool.execute(
            image_ids=target_ids,
            image_regions=image_regions,
            image_infos=infos_dict,
            spacing_results=self.context.get('spacing_results', [])
        )

    def _execute_nkl_detector(self, tool, images) -> List[Dict]:
        """执行颈部淋巴结检测"""
        image_infos = self.context['image_infos']

        # 只处理颈部(NK)区域图像
        if images == 'neck_region':
            target_images = [
                iid for iid, info in image_infos.items()
                if (info.region if hasattr(info, 'region') else info.get('region', '')) == 'NK'
            ]
        elif isinstance(images, list):
            target_images = images
        else:
            target_images = []

        if not target_images:
            print("  没有颈部区域图像，跳过淋巴结检测")
            return []

        # 收集图像路径
        image_paths = []
        for image_id in target_images:
            if image_id in image_infos:
                info = image_infos[image_id]
                path = info.path if hasattr(info, 'path') else info.get('path')
                image_paths.append(path)

        if not image_paths:
            return []

        # 执行检测
        results = tool.detect_batch(image_paths, show_progress=True)

        # 添加image_id
        for i, image_id in enumerate(target_images):
            if i < len(results):
                results[i]['image_id'] = image_id

        # 统计
        nkl_count = sum(1 for r in results if r.get('has_lymph_node'))
        print(f"  淋巴结检测: {nkl_count}/{len(results)} 含淋巴结")

        return results

    def get_context_summary(self) -> str:
        """获取执行上下文摘要"""
        lines = ["执行上下文摘要:"]
        lines.append(f"  图像数量: {len(self.context['image_infos'])}")
        lines.append(f"  分割结果: {len(self.context['segment_results'])} 个")
        lines.append(f"  检测到结节: {len(self.context['nodule_detected_images'])} 张")

        # 统计诊断结果
        segment_results = self.context['segment_results']
        malignant_count = sum(1 for r in segment_results if r.get('diagnosis_label') == 'malignant')
        if malignant_count > 0:
            lines.append(f"  疑似恶性: {malignant_count} 张")

        lines.append(f"  分类结果: {len(self.context['classification_results'])} 个")

        gland_caption = self.context.get('gland_caption')
        if isinstance(gland_caption, dict):
            caption_text = gland_caption.get('caption') or ""
            if caption_text:
                lines.append(f"  腺体描述: {str(caption_text)[:50]}...")
            elif gland_caption.get('error'):
                lines.append(f"  腺体描述: 失败 ({gland_caption.get('error')})")

        if self.context['fusion_result']:
            nodule_count = self.context['fusion_result'].get('total_nodule_instances', 0)
            lines.append(f"  融合结节实例: {nodule_count} 个")

        if self.context.get('nkl_results'):
            nkl_count = sum(1 for r in self.context['nkl_results'] if r.get('has_lymph_node'))
            lines.append(f"  颈部淋巴结: {nkl_count} 张含淋巴结")

        return '\n'.join(lines)


class ReactExecutorAgent:
    """
    ReAct Executor Agent - LLM驱动的动态执行器

    特点：
    - 以Planner的计划为指导纲要（而非严格执行）
    - LLM在ReAct循环中动态决策工具调用
    - 根据中间结果（如分割结果）动态选择后续输入
    - 使用Harmony通道分离：analysis(思考), commentary(工具调用), final(完成)
    """

    def __init__(self, config: ToolConfig, llm_manager=None):
        """
        初始化ReAct Executor

        Args:
            config: ToolConfig配置对象
            llm_manager: 共享的LLM管理器
        """
        self.config = config
        self._llm_manager = llm_manager
        self._tools = {}
        self._tools_loaded = False

        # 执行上下文
        self.context = {
            'image_infos': {},
            'segment_results': [],
            'spacing_results': [],
            'classification_results': [],
            'gland_caption': None,
            'gland_measure_result': None,
            'fusion_result': None,
            'nodule_detected_images': [],
            'nkl_results': []
        }

    def set_llm_manager(self, llm_manager):
        """设置LLM管理器"""
        self._llm_manager = llm_manager

    def _load_tools(self):
        """延迟加载所有工具"""
        if self._tools_loaded:
            return

        print("\n[ReAct Executor] 加载工具...")

        from tools.gland_caption import GlandCaptionTool
        from tools.gland_measure import GlandMeasureTool
        from tools.nodule_segment import NoduleSegmentTool
        from tools.spacing_predict import SpacingPredictTool
        from tools.tirads_classifier import TIRADSClassifierTool
        from tools.nodule_fusion import NoduleFusionTool
        from tools.nkl_detector import NKLDetectorTool

        self._tools = {
            'nodule_segment_batch': NoduleSegmentTool(self.config),
            'tirads_classifier_batch': TIRADSClassifierTool(self.config),
            'spacing_predict_batch': SpacingPredictTool(self.config),
            'gland_caption': GlandCaptionTool(self.config),
            'gland_measure': GlandMeasureTool(self.config),
            'nodule_fusion': NoduleFusionTool(self.config),
            'nkl_detector': NKLDetectorTool(self.config)
        }

        self._tools_loaded = True
        print(f"[ReAct Executor] 工具加载完成: {list(self._tools.keys())}")

    def _create_tool_definitions(self) -> str:
        """生成Harmony格式的工具定义（TypeScript-like语法）"""
        return """
namespace functions {

// Segment nodules in a batch of images and return mask paths and detection status.
type nodule_segment_batch = (_: {
  // Image IDs to process, for example ["image_000", "image_001"].
  image_ids: string[],
}) => any;

// Classify TI-RADS features for images with confirmed segmented nodules.
// Only images already processed by segmentation and confirmed as nodules are valid.
type tirads_classifier_batch = (_: {
  // Image IDs with confirmed nodules.
  image_ids: string[],
}) => any;

// Predict pixel spacing in mm/pixel for physical-size calculation.
type spacing_predict_batch = (_: {
  // Image IDs to process.
  image_ids: string[],
}) => any;

// Generate an overall thyroid gland description. The returned caption may be Chinese.
type gland_caption = () => any;

// Measure both thyroid lobes and estimate isthmus thickness.
// Region ontology: LL=lateral left, LR=lateral right, ML=transverse left,
// MR=transverse right, M=bilateral glands or isthmus in a transverse view.
type gland_measure = (_: {
  // Available LL/ML/LR/MR/M image IDs; all five are not required.
  image_ids: string[],
}) => any;

// Fuse multi-image nodule findings into unified instances.
// Run after segmentation, feature classification, and spacing prediction.
type nodule_fusion = () => any;

// Detect lymph nodes in cervical-region images (region=NK).
type nkl_detector = (_: {
  // Cervical-region image IDs to inspect.
  image_ids: string[],
}) => any;

} // namespace functions
"""

    def _create_developer_prompt(self, plan: ExecutionPlan, image_infos: Dict) -> str:
        """
        创建developer prompt

        新设计: 移除硬编码规则，从Planner计划推断执行顺序

        [2026-01-31 修改] 移除极端情况CDFI验证提示，完全信任结节分类器
        """
        # 转换image_infos为可序列化格式
        infos_json = []
        for image_id, info in image_infos.items():
            if hasattr(info, 'to_dict'):
                info_dict = info.to_dict()
            else:
                info_dict = dict(info) if isinstance(info, dict) else {'path': str(info)}
            info_dict['image_id'] = image_id
            infos_json.append(info_dict)

        # 转换plan为JSON
        plan_json = json.dumps(plan.to_dict() if hasattr(plan, 'to_dict') else plan.stages,
                               ensure_ascii=False, indent=2)

        # 统计预处理结节检测情况
        nodule_preprocess_images = [info['image_id'] for info in infos_json if info.get('has_nodule') is True]
        no_nodule_preprocess_images = [info['image_id'] for info in infos_json if info.get('has_nodule') is False]
        cdfi_images = [info['image_id'] for info in infos_json if info.get('modal') == 'cdfi']
        original_images = [info['image_id'] for info in infos_json if info.get('modal') == 'original']

        # ---------------------- [2026-01-31 注释] 原极端情况提示 ----------------------
        # # 极端情况提示
        # edge_case_hint = ""
        # if len(nodule_preprocess_images) == 0 and len(no_nodule_preprocess_images) > 0 and len(cdfi_images) > 0:
        #     edge_case_hint = f"""
        # # ⚠️ 极端情况处理
        # **当前所有图像的预处理判断均为无结节。** 由于预处理分类器存在约1.5%假阴性率，需二次验证:
        # - 对 `modal=cdfi` 的图像 ({cdfi_images}) 执行分割，验证是否真的无结节
        # - CDFI图像通常针对疑似病灶区域拍摄，需要特别关注
        # - `modal=original` 的图像可信任预处理结果
        # """
        # ---------------------- [注释结束] ----------------------

        # [2026-01-31 修改] 新的无结节情况提示
        no_nodule_hint = ""
        if len(nodule_preprocess_images) == 0 and len(no_nodule_preprocess_images) > 0:
            no_nodule_hint = """
# No-nodule handling
**Preprocessing classified every image as containing no nodule candidate. Trust this result.**
- Follow the Planner-generated execution plan.
- Do not call nodule-specific tools (`nodule_segment_batch`, `tirads_classifier_batch`, or `nodule_fusion`).
"""

        return f"""# Role
You are the executor for a thyroid-ultrasound diagnostic workflow. Follow the Planner plan and call tools to analyze the images.

# Execution plan
Execute the following staged plan in order:
```json
{plan_json}
```

# Region-code ontology
- LL: lateral-section left lobe, inferior/lateral view of the left thyroid lobe
- LR: lateral-section right lobe, inferior/lateral view of the right thyroid lobe
- M: transverse view showing both thyroid lobes in one frame or the isthmus
- ML: transverse left lobe
- MR: transverse right lobe
- NK: cervical region for neck soft-tissue and lymph-node survey

M may represent either bilateral glands in one transverse frame or an isthmus view. Use the available image and tool evidence instead of forcing every M image into only one subtype. The gland measurement tool may use M to estimate isthmus thickness.

# Image information
The workflow has {len(infos_json)} available images:
```json
{json.dumps(infos_json, ensure_ascii=False, indent=2)}
```

# Preprocessing contract
Each image has a `has_nodule` value from the preprocessing binary classifier (threshold 0.7295, accuracy 98.3%):
- Images flagged with a nodule candidate: {nodule_preprocess_images if nodule_preprocess_images else 'none'}
- Images flagged without a nodule candidate: {no_nodule_preprocess_images if no_nodule_preprocess_images else 'none'}
- Trust this routing signal and run nodule segmentation/classification only for positive images.
{no_nodule_hint}
# Available tools
{self._create_tool_definitions()}

# Semantic target resolution
- `"all"`: all images: {[info['image_id'] for info in infos_json]}
- `"nodule_detected_preprocess"`: preprocessing-positive images: {nodule_preprocess_images if nodule_preprocess_images else 'none'}
- `"nodule_detected"`: images confirmed by segmentation at execution time
- `"auto_select"`: let the tool choose representative images; pass no image IDs

# Tool dependencies
- `tirads_classifier_batch` requires masks from `nodule_segment_batch`.
- `nodule_fusion` requires segmentation results and should follow available feature/spacing results.

# Execution instructions
1. Follow the stages in order.
2. Tasks within one stage may be called sequentially.
3. Resolve `target="nodule_detected_preprocess"` to preprocessing-positive images.
4. Resolve `target="nodule_detected"` to images with `nodule_detected=true` in segmentation results.
5. Call one tool at a time and observe its result before continuing.
6. Tool results and report-facing medical text may be Chinese; preserve their content.
7. After all planned stages are complete, output `EXECUTION_COMPLETE` in the final channel.

Start with the first stage now.
"""

    def _execute_tool(self, tool_name: str, arguments: Dict) -> Dict[str, Any]:
        """执行单个工具调用"""
        print(f"\n[ReAct] 执行工具: {tool_name}")
        print(f"  参数: {json.dumps(arguments, ensure_ascii=False)}")

        if tool_name not in self._tools:
            return {"success": False, "error": f"未知工具: {tool_name}"}

        tool = self._tools[tool_name]

        try:
            if tool_name == 'nodule_segment_batch':
                image_ids = arguments.get('image_ids', [])
                results = self._run_segment_batch(tool, image_ids)
                # 更新检测到结节的图像列表
                self.context['segment_results'] = results
                self.context['nodule_detected_images'] = [
                    r['image_id'] for r in results
                    if r.get('success') and r.get('nodule_detected')
                ]
                return {
                    "success": True,
                    "results": results,
                    "nodule_detected_images": self.context['nodule_detected_images'],
                    "summary": f"分割完成: {len(results)} 张图像, {len(self.context['nodule_detected_images'])} 张检测到结节"
                }

            elif tool_name == 'tirads_classifier_batch':
                image_ids = arguments.get('image_ids', [])
                results = self._run_tirads_classifier_batch(tool, image_ids)
                self.context['classification_results'] = results
                return {
                    "success": True,
                    "results": results,
                    "summary": f"TIRADS分类完成: {len(results)} 张图像"
                }

            elif tool_name == 'spacing_predict_batch':
                image_ids = arguments.get('image_ids', [])
                results = self._run_spacing_batch(tool, image_ids)
                self.context['spacing_results'] = results
                return {
                    "success": True,
                    "results": results,
                    "summary": f"Spacing预测完成: {len(results)} 张图像"
                }

            elif tool_name == 'gland_caption':
                result = self._run_gland_caption(tool)
                self.context['gland_caption'] = result
                # 详细调试输出
                if result.get('success'):
                    print(f"  [GlandCaption] 选择的图像: {[img['image_id'] for img in result.get('selected_images', [])]}")
                    caption = result.get('caption', '')
                    print(f"  [GlandCaption] 生成的描述: {caption[:100]}..." if len(caption) > 100 else f"  [GlandCaption] 生成的描述: {caption}")
                else:
                    print(f"  [GlandCaption] 失败: {result.get('error')}")
                return result

            elif tool_name == 'nodule_fusion':
                result = self._run_nodule_fusion(tool)
                self.context['fusion_result'] = result
                return result

            elif tool_name == 'nkl_detector':
                image_ids = arguments.get('image_ids', [])
                results = self._run_nkl_detector(tool, image_ids)
                self.context['nkl_results'] = results
                nkl_count = sum(1 for r in results if r.get('has_lymph_node'))
                return {
                    "success": True,
                    "results": results,
                    "summary": f"NKL检测完成: {len(results)} 张图像, {nkl_count} 张含淋巴结"
                }

            elif tool_name == 'gland_measure':
                image_ids = arguments.get('image_ids', [])
                result = self._run_gland_measure(tool, image_ids)
                self.context['gland_measure_result'] = result
                if result.get('success'):
                    print(f"  [GlandMeasure] 测量结果: {result.get('measurement_text', '')}")
                return result

            else:
                return {"success": False, "error": f"未实现的工具: {tool_name}"}

        except Exception as e:
            print(f"  工具执行异常: {e}")
            return {"success": False, "error": str(e)}

    def _run_segment_batch(self, tool, image_ids: List[str]) -> List[Dict]:
        """运行批量分割"""
        image_infos = self.context['image_infos']
        output_dir = _case_mask_dir(self.config, image_infos, image_ids)

        items = []
        for image_id in image_ids:
            if image_id in image_infos:
                info = image_infos[image_id]
                path = info.path if hasattr(info, 'path') else info.get('path')
                items.append({
                    'image_path': path,
                    'image_id': image_id,
                    'output_dir': output_dir
                })

        return tool.execute_batch(items)

    def _run_tirads_classifier_batch(self, tool, image_ids: List[str]) -> List[Dict]:
        """运行批量TIRADS分类"""
        # 只处理检测到结节的图像
        valid_ids = [i for i in image_ids if i in self.context['nodule_detected_images']]
        if not valid_ids:
            return []

        segment_map = {r['image_id']: r for r in self.context['segment_results'] if r.get('success')}
        image_infos = self.context['image_infos']

        items = []
        for image_id in valid_ids:
            if image_id in segment_map and image_id in image_infos:
                seg_result = segment_map[image_id]
                info = image_infos[image_id]
                path = info.path if hasattr(info, 'path') else info.get('path')
                items.append({
                    'image_path': path,
                    'mask_path': seg_result['mask_path'],
                    'image_id': image_id
                })

        return tool.execute_batch(items) if items else []

    def _run_spacing_batch(self, tool, image_ids: List[str]) -> List[Dict]:
        """运行批量spacing预测"""
        image_infos = self.context['image_infos']

        items = []
        for image_id in image_ids:
            if image_id in image_infos:
                info = image_infos[image_id]
                path = info.path if hasattr(info, 'path') else info.get('path')
                items.append({
                    'image_path': path,
                    'image_id': image_id
                })

        return tool.execute_batch(items)

    def _run_gland_caption(self, tool) -> Dict[str, Any]:
        """运行腺体描述生成"""
        infos_dict = {}
        for image_id, info in self.context['image_infos'].items():
            if hasattr(info, 'to_dict'):
                infos_dict[image_id] = info.to_dict()
            else:
                infos_dict[image_id] = info

        # 预先显示可用图像信息
        print(f"  [GlandCaption] 可用图像: {list(infos_dict.keys())}")
        for img_id, info in infos_dict.items():
            region = info.get('region', 'N/A')
            modal = info.get('modal', 'N/A')
            print(f"    - {img_id}: region={region}, modal={modal}")

        return tool.generate_caption(image_infos=infos_dict)

    def _run_nodule_fusion(self, tool) -> Dict[str, Any]:
        """运行结节融合"""
        return tool.fuse_nodules(
            image_infos=self.context['image_infos'],
            segment_results=self.context['segment_results'],
            classification_results=self.context['classification_results'],
            spacing_results=self.context['spacing_results']
        )

    def _run_nkl_detector(self, tool, image_ids: List[str]) -> List[Dict]:
        """运行颈部淋巴结检测"""
        image_infos = self.context['image_infos']

        # 筛选NK区域图像
        nk_paths = []
        for image_id in image_ids:
            if image_id in image_infos:
                info = image_infos[image_id]
                region = info.region if hasattr(info, 'region') else info.get('region', '')
                if region == 'NK':
                    path = info.path if hasattr(info, 'path') else info.get('path')
                    if path:
                        nk_paths.append(path)

        if not nk_paths:
            print("  [NKL] 没有找到NK区域图像")
            return []

        print(f"  [NKL] 检测 {len(nk_paths)} 张颈部图像...")
        results = tool.detect_batch(nk_paths, show_progress=True)
        return results

    def _run_gland_measure(self, tool, image_ids: List[str]) -> Dict[str, Any]:
        """运行腺体测量"""
        image_infos = self.context['image_infos']

        # 构建image_id到region的映射和image_infos字典
        image_regions = {}
        infos_dict = {}
        for img_id, info in image_infos.items():
            region = info.region if hasattr(info, 'region') else info.get('region', '')
            image_regions[img_id] = region
            if hasattr(info, 'to_dict'):
                infos_dict[img_id] = info.to_dict()
            else:
                infos_dict[img_id] = info

        # 只选择适用于测量的区域图像 (LL, ML, LR, MR, M)
        valid_regions = {'LL', 'ML', 'LR', 'MR', 'M'}
        target_ids = [i for i in image_ids if image_regions.get(i) in valid_regions]

        if not target_ids:
            print("  [GlandMeasure] 没有适用于测量的区域图像(LL/ML/LR/MR/M)")
            return {'success': False, 'error': '没有适用于测量的区域图像', 'measurement_text': ''}

        return tool.execute(
            image_ids=target_ids,
            image_regions=image_regions,
            image_infos=infos_dict,
            spacing_results=self.context.get('spacing_results', [])
        )

    def _summarize_tool_result(self, tool_name: str, result: Dict) -> Dict:
        """
        对工具结果进行摘要，避免LLM上下文过长导致OOM

        策略:
        - 保留success/error等状态字段
        - 对于列表类结果，只保留关键信息摘要
        - 对于radiomics等特征密集型结果，只保留统计摘要
        """
        if not result.get('success', False):
            # 失败结果直接返回
            return result

        if tool_name == 'radiomics_extract_batch':
            # Radiomics: 只返回摘要统计，不返回原始特征
            results = result.get('results', [])
            summary_results = []
            for r in results:
                if r.get('success'):
                    features = r.get('features', {})
                    # 只保留特征数量和关键形态特征
                    key_features = {}
                    for key in ['original_shape_Elongation', 'original_shape_Sphericity',
                                'original_shape_Maximum2DDiameterSlice']:
                        if key in features:
                            key_features[key] = round(features[key], 4) if isinstance(features[key], float) else features[key]

                    summary_results.append({
                        'image_id': r.get('image_id'),
                        'success': True,
                        'feature_count': len(features),
                        'key_features': key_features
                    })
                else:
                    summary_results.append({
                        'image_id': r.get('image_id'),
                        'success': False,
                        'error': r.get('error', 'unknown')
                    })

            return {
                'success': True,
                'summary': result.get('summary', f'Radiomics提取完成: {len(summary_results)} 张图像'),
                'results_summary': summary_results,
                'note': '完整特征已保存到context，此处仅显示摘要'
            }

        elif tool_name == 'nodule_classifier_batch':
            # 分类结果: 保留分类名称，移除置信度详情
            results = result.get('results', [])
            summary_results = []
            for r in results:
                if r.get('success'):
                    classifications = r.get('classifications', {})
                    # 只保留类名
                    simple_class = {k: v.get('class_name', 'unknown')
                                   for k, v in classifications.items()}
                    summary_results.append({
                        'image_id': r.get('image_id'),
                        'success': True,
                        'classifications': simple_class
                    })
                else:
                    summary_results.append(r)

            return {
                'success': True,
                'summary': result.get('summary', f'分类完成: {len(summary_results)} 张图像'),
                'results': summary_results
            }

        elif tool_name == 'tirads_classifier_batch':
            # TIRADS分类结果: 只保留特征名称，移除概率分布（避免OOM）
            results = result.get('results', [])
            summary_results = []
            for r in results:
                if r.get('success'):
                    features = r.get('classifications') or r.get('features') or {}
                    # 只保留每个特征的分类结果名称
                    simple_features = {}
                    for task_key, task_result in features.items():
                        if isinstance(task_result, dict):
                            # 提取 predicted_class 或 class_name
                            class_name = task_result.get('predicted_class') or task_result.get('class_name', 'unknown')
                            simple_features[task_key] = class_name
                    summary_results.append({
                        'image_id': r.get('image_id'),
                        'success': True,
                        'features': simple_features
                    })
                else:
                    summary_results.append({
                        'image_id': r.get('image_id'),
                        'success': False,
                        'error': r.get('error', 'unknown')
                    })

            return {
                'success': True,
                'summary': result.get('summary', f'TIRADS分类完成: {len(summary_results)} 张图像'),
                'results': summary_results,
                'note': '完整特征概率已保存到context，此处仅显示分类名称'
            }

        elif tool_name == 'nodule_segment_batch':
            # 分割结果: 保留关键信息，移除 image_path/mask_path/probabilities 等长字段
            results = result.get('results', [])
            compact_results = []
            success_count = 0
            detected_count = 0
            malignant_count = 0

            for r in results:
                if r.get('success'):
                    success_count += 1
                    is_detected = bool(r.get('nodule_detected'))
                    if is_detected:
                        detected_count += 1
                    if r.get('diagnosis_label') == 'malignant':
                        malignant_count += 1

                    compact_results.append({
                        'image_id': r.get('image_id'),
                        'success': True,
                        'nodule_detected': is_detected,
                        'nodule_area_pixels': r.get('nodule_area_pixels'),
                        'diagnosis_label': r.get('diagnosis_label'),
                        'diagnosis_confidence': r.get('diagnosis_confidence'),
                        'tirads_level': r.get('tirads_level'),
                        'tirads_confidence': r.get('tirads_confidence'),
                    })
                else:
                    compact_results.append({
                        'image_id': r.get('image_id'),
                        'success': False,
                        'error': r.get('error', 'unknown')
                    })

            return {
                'success': result.get('success', True),
                'summary': result.get('summary', f'分割完成: {len(results)} 张图像'),
                'stats': {
                    'total': len(results),
                    'success': success_count,
                    'nodule_detected': detected_count,
                    'malignant': malignant_count,
                },
                'nodule_detected_images': result.get('nodule_detected_images', []),
                'results': compact_results,
                'note': '完整分割结果(含mask_path/完整概率)已保存到context，此处仅保留决策必要字段'
            }

        elif tool_name == 'spacing_predict_batch':
            # Spacing结果: 保留每张图像间距，移除 image_path/message
            results = result.get('results', [])
            compact_results = []

            xs = []
            ys = []
            success_count = 0
            for r in results:
                if r.get('success'):
                    success_count += 1
                    x = r.get('spacing_x_mm')
                    y = r.get('spacing_y_mm')
                    if isinstance(x, (int, float)):
                        xs.append(float(x))
                    if isinstance(y, (int, float)):
                        ys.append(float(y))
                    compact_results.append({
                        'image_id': r.get('image_id'),
                        'success': True,
                        'spacing_x_mm': round(float(x), 4) if isinstance(x, (int, float)) else None,
                        'spacing_y_mm': round(float(y), 4) if isinstance(y, (int, float)) else None,
                        'unit': r.get('unit', 'mm/pixel'),
                    })
                else:
                    compact_results.append({
                        'image_id': r.get('image_id'),
                        'success': False,
                        'error': r.get('error', 'unknown')
                    })

            spacing_stats = {
                'total': len(results),
                'success': success_count,
            }
            if xs and ys:
                spacing_stats.update({
                    'x_min': round(min(xs), 4),
                    'x_max': round(max(xs), 4),
                    'x_mean': round(sum(xs) / len(xs), 4),
                    'y_min': round(min(ys), 4),
                    'y_max': round(max(ys), 4),
                    'y_mean': round(sum(ys) / len(ys), 4),
                })

            return {
                'success': result.get('success', True),
                'summary': result.get('summary', f'Spacing预测完成: {len(results)} 张图像'),
                'stats': spacing_stats,
                'results': compact_results,
                'note': '完整spacing结果(含image_path/message)已保存到context，此处仅保留关键数值'
            }

        elif tool_name == 'gland_caption':
            # 腺体描述: 保持原样
            return result

        elif tool_name == 'nodule_fusion':
            # 融合结果: 移除详细的images_map
            if 'fused_nodules' in result:
                simplified_nodules = []
                for n in result['fused_nodules']:
                    simplified = {
                        'nodule_id': n.get('nodule_id'),
                        'region': n.get('region'),
                        'size': n.get('size'),
                        'source_image_count': len(n.get('images_map', {}))
                    }
                    simplified_nodules.append(simplified)
                return {
                    'success': True,
                    'total_nodule_instances': result.get('total_nodule_instances', len(simplified_nodules)),
                    'fused_nodules': simplified_nodules
                }
            return result

        else:
            # 其他工具: 返回原样
            return result

    def _create_tool_response_message(self, tool_name: str, result: Dict):
        """创建工具响应消息（对结果进行摘要以减少上下文长度）"""
        from openai_harmony import Message, Role, Author

        # 对结果进行摘要
        summarized_result = self._summarize_tool_result(tool_name, result)

        author = Author.new(Role.TOOL, f"functions.{tool_name}")
        result_json = json.dumps(summarized_result, ensure_ascii=False, default=str)

        # 打印摘要长度以便调试
        print(f"  [LLM上下文] {tool_name} 响应长度: {len(result_json)} 字符")

        return (
            Message.from_author_and_content(author, result_json)
            .with_channel("commentary")
        )

    def _resolve_react_task_image_ids(self, target) -> List[str]:
        """Resolve planner task targets into image IDs for ReAct recovery."""
        image_infos = self.context.get('image_infos') or {}

        if isinstance(target, list):
            return [image_id for image_id in target if image_id in image_infos]

        if target == 'all':
            return list(image_infos.keys())

        if target in {'nodule_detected_preprocess', 'has_nodule'}:
            return [
                image_id for image_id, info in image_infos.items()
                if (info.has_nodule if hasattr(info, 'has_nodule') else info.get('has_nodule')) is True
            ]

        if target == 'nodule_detected':
            return list(self.context.get('nodule_detected_images') or [])

        if target in {'neck_region', 'NK'}:
            return [
                image_id for image_id, info in image_infos.items()
                if (info.region if hasattr(info, 'region') else info.get('region', '')) == 'NK'
            ]

        if target in {'gland_region', 'lobe_regions'}:
            valid_regions = {'LL', 'ML', 'LR', 'MR', 'M'}
            return [
                image_id for image_id, info in image_infos.items()
                if (info.region if hasattr(info, 'region') else info.get('region', '')) in valid_regions
            ]

        if target == 'auto_select':
            return []

        return []

    def _task_is_satisfied(self, task: Dict) -> bool:
        """Return whether a planner task already has enough context."""
        tool_name = task.get('tool')
        target = task.get('target', task.get('images', []))

        if tool_name == 'gland_caption':
            return bool(self.context.get('gland_caption'))

        if tool_name == 'gland_measure':
            if not self._resolve_react_task_image_ids(target):
                return True
            return bool(self.context.get('gland_measure_result'))

        if tool_name == 'nodule_segment':
            if not self._resolve_react_task_image_ids(target):
                return True
            return bool(self.context.get('segment_results'))

        if tool_name == 'spacing_predict':
            if not self._resolve_react_task_image_ids(target):
                return True
            return bool(self.context.get('spacing_results'))

        if tool_name == 'tirads_classifier':
            if not self.context.get('nodule_detected_images'):
                return bool(self.context.get('segment_results'))
            return bool(self.context.get('classification_results'))

        if tool_name == 'nodule_fusion':
            if not self.context.get('nodule_detected_images'):
                return bool(self.context.get('segment_results'))
            return bool(self.context.get('fusion_result'))

        if tool_name == 'nkl_detector':
            if not self._resolve_react_task_image_ids(target):
                return True
            return bool(self.context.get('nkl_results'))

        return False

    def _task_to_react_tool_call(self, task: Dict) -> Optional[Dict[str, Any]]:
        """Map planner task names to ReAct tool call names and arguments."""
        tool_name = task.get('tool')
        target = task.get('target', task.get('images', []))

        if tool_name == 'gland_caption':
            return {'name': 'gland_caption', 'arguments': {}}

        if tool_name == 'gland_measure':
            image_ids = self._resolve_react_task_image_ids(target)
            return {'name': 'gland_measure', 'arguments': {'image_ids': image_ids}} if image_ids else None

        if tool_name == 'nodule_segment':
            image_ids = self._resolve_react_task_image_ids(target)
            return {'name': 'nodule_segment_batch', 'arguments': {'image_ids': image_ids}} if image_ids else None

        if tool_name == 'spacing_predict':
            image_ids = self._resolve_react_task_image_ids(target)
            return {'name': 'spacing_predict_batch', 'arguments': {'image_ids': image_ids}} if image_ids else None

        if tool_name == 'tirads_classifier':
            image_ids = self._resolve_react_task_image_ids(target)
            return {'name': 'tirads_classifier_batch', 'arguments': {'image_ids': image_ids}} if image_ids else None

        if tool_name == 'nodule_fusion':
            return {'name': 'nodule_fusion', 'arguments': {}}

        if tool_name == 'nkl_detector':
            image_ids = self._resolve_react_task_image_ids(target)
            return {'name': 'nkl_detector', 'arguments': {'image_ids': image_ids}} if image_ids else None

        return None

    def _next_plan_guided_recovery_call(self, plan: ExecutionPlan) -> Optional[Dict[str, Any]]:
        """Choose the next not-yet-satisfied planner task when API ReAct stalls."""
        stages = plan.stages if hasattr(plan, 'stages') else []
        for stage in stages:
            for task in stage.get('tasks', []):
                if self._task_is_satisfied(task):
                    continue
                return self._task_to_react_tool_call(task)
        return None

    def execute(
        self,
        plan: ExecutionPlan,
        image_infos: Dict[str, ImageInfo],
        max_iterations: int = 15,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        ReAct模式执行

        Args:
            plan: 执行计划纲要
            image_infos: 预处理后的图像信息
            max_iterations: 最大迭代次数
            verbose: 是否输出详细日志

        Returns:
            执行结果上下文
        """
        if self._llm_manager is None:
            print("警告: LLM管理器未设置，回退到静态执行")
            static_executor = StaticExecutorAgent(self.config)
            return static_executor.execute(plan, image_infos, verbose)

        self._load_tools()

        # ==================== [2026-02-01 修改] 完整重置上下文 ====================
        # 必须在每次执行前完整重置，否则前一个病例的结果会污染当前病例
        self.context = {
            'image_infos': image_infos,
            'segment_results': [],
            'spacing_results': [],
            'classification_results': [],
            'gland_caption': None,
            'gland_measure_result': None,
            'fusion_result': None,
            'nodule_detected_images': [],
            'nkl_results': []
        }
        # ==================== [修改结束] ====================

        print("\n" + "="*70)
        print("ReAct Executor Agent - 开始执行")
        print("="*70)

        # 确保LLM已加载
        if not self._llm_manager.is_loaded():
            self._llm_manager.load()

        from openai_harmony import Message, Role, SystemContent, DeveloperContent, ReasoningEffort
        from datetime import datetime

        # 构建初始对话
        current_date = datetime.now().strftime("%Y-%m-%d")

        system_content = (
            SystemContent.new()
            .with_reasoning_effort(ReasoningEffort.LOW)
            .with_conversation_start_date(current_date)
        )
        system_msg = Message.from_role_and_content(Role.SYSTEM, system_content)

        developer_prompt = self._create_developer_prompt(plan, image_infos)
        developer_content = (
            DeveloperContent.new()
            .with_instructions(developer_prompt)
            .with_function_tools(self._get_harmony_tool_descriptions())
        )
        developer_msg = Message.from_role_and_content(Role.DEVELOPER, developer_content)

        user_msg = Message.from_role_and_content(
            Role.USER,
            f"Start executing the plan for these {len(image_infos)} thyroid-ultrasound images."
        )

        messages = [system_msg, developer_msg, user_msg]

        tool_call_count = 0
        recovery_call_count = 0

        # ReAct循环
        for iteration in range(max_iterations):
            print(f"\n{'─'*70}")
            print(f"[ReAct 迭代 {iteration + 1}/{max_iterations}]")
            print('─'*70)

            try:
                # 生成并解析
                result = self._llm_manager.generate_with_parsing(
                    messages,
                    max_new_tokens=1000,
                    temperature=0.3,
                    top_p=0.6,
                    verbose=verbose
                )

                # 将解析的消息添加到对话历史
                for msg in result['parsed_messages']:
                    if msg['recipient']:
                        # 工具调用消息
                        assistant_msg = (
                            Message.from_role_and_content(Role.ASSISTANT, msg['content'])
                            .with_channel(msg['channel'])
                            .with_recipient(msg['recipient'])
                        )
                    else:
                        # 普通消息
                        assistant_msg = Message.from_role_and_content(
                            Role.ASSISTANT, msg['content']
                        )
                        if msg['channel']:
                            assistant_msg = assistant_msg.with_channel(msg['channel'])
                    messages.append(assistant_msg)

                # 检查工具调用
                if result['tool_calls']:
                    for call in result['tool_calls']:
                        tool_name = call['name']
                        arguments = call.get('arguments', {})
                        tool_call_count += 1

                        print(f"\n[工具调用 #{tool_call_count}] {tool_name}")

                        # 执行工具
                        tool_result = self._execute_tool(tool_name, arguments or {})

                        # 添加工具响应
                        tool_response_msg = self._create_tool_response_message(tool_name, tool_result)
                        messages.append(tool_response_msg)

                    continue

                # 检查是否完成
                final_content = result['final_content']
                if final_content and "EXECUTION_COMPLETE" in final_content:
                    print(f"\n[ReAct] 执行完成 (共 {tool_call_count} 次工具调用)")
                    break

                recovery_call = self._next_plan_guided_recovery_call(plan)
                if recovery_call:
                    recovery_call_count += 1
                    tool_name = recovery_call['name']
                    arguments = recovery_call.get('arguments', {})
                    tool_call_count += 1
                    print(f"\n[ReAct Recovery #{recovery_call_count}] API未返回工具调用，按Planner计划补执行: {tool_name}")
                    print(f"  参数: {json.dumps(arguments, ensure_ascii=False)}")

                    assistant_msg = (
                        Message.from_role_and_content(Role.ASSISTANT, json.dumps(arguments, ensure_ascii=False))
                        .with_channel("commentary")
                        .with_recipient(f"functions.{tool_name}")
                    )
                    messages.append(assistant_msg)

                    tool_result = self._execute_tool(tool_name, arguments or {})
                    tool_response_msg = self._create_tool_response_message(tool_name, tool_result)
                    messages.append(tool_response_msg)
                    continue

                # 没有工具调用也没有完成信号，提示继续
                print("[ReAct] 引导模型继续...")
                hint = Message.from_role_and_content(
                    Role.USER,
                    "Continue the execution plan. If all tool calls are complete, output EXECUTION_COMPLETE in the final channel."
                )
                messages.append(hint)

            except Exception as e:
                print(f"\n[ReAct] 迭代出错: {e}")
                import traceback
                traceback.print_exc()
                break

        print("\n" + "="*70)
        print("ReAct执行完成")
        print("="*70)
        print(self.get_context_summary())

        return self.context

    def _get_harmony_tool_descriptions(self):
        """获取Harmony格式的工具描述列表"""
        from openai_harmony import ToolDescription

        return [
            ToolDescription.new(
                "nodule_segment_batch",
                "Segment nodules in a batch of images and return masks and detection status.",
                parameters={
                    "type": "object",
                    "properties": {
                        "image_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Image IDs to process"
                        }
                    },
                    "required": ["image_ids"]
                }
            ),
            ToolDescription.new(
                "tirads_classifier_batch",
                "Classify TI-RADS features for images with confirmed segmented nodules.",
                parameters={
                    "type": "object",
                    "properties": {
                        "image_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Image IDs with confirmed nodules"
                        }
                    },
                    "required": ["image_ids"]
                }
            ),
            ToolDescription.new(
                "spacing_predict_batch",
                "Predict pixel spacing in mm/pixel for a batch of images.",
                parameters={
                    "type": "object",
                    "properties": {
                        "image_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Image IDs to process"
                        }
                    },
                    "required": ["image_ids"]
                }
            ),
            ToolDescription.new(
                "gland_caption",
                "Generate an overall thyroid gland description; returned medical text may be Chinese.",
                parameters={
                    "type": "object",
                    "properties": {}
                }
            ),
            ToolDescription.new(
                "gland_measure",
                "Measure both thyroid lobes and estimate isthmus thickness from available region views.",
                parameters={
                    "type": "object",
                    "properties": {
                        "image_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Available LL/ML/LR/MR/M image IDs; M is a transverse bilateral-gland or isthmus view"
                        }
                    },
                    "required": ["image_ids"]
                }
            ),
            ToolDescription.new(
                "nodule_fusion",
                "Fuse multi-image nodule findings into unified instances.",
                parameters={
                    "type": "object",
                    "properties": {}
                }
            ),
            ToolDescription.new(
                "nkl_detector",
                "Detect lymph nodes in cervical-region images with region=NK.",
                parameters={
                    "type": "object",
                    "properties": {
                        "image_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Cervical-region image IDs to inspect"
                        }
                    },
                    "required": ["image_ids"]
                }
            )
        ]

    def get_context_summary(self) -> str:
        """获取执行上下文摘要"""
        lines = ["执行上下文摘要:"]
        lines.append(f"  图像数量: {len(self.context['image_infos'])}")
        lines.append(f"  分割结果: {len(self.context['segment_results'])} 个")
        lines.append(f"  检测到结节: {len(self.context['nodule_detected_images'])} 张")

        # 统计诊断结果
        segment_results = self.context['segment_results']
        malignant_count = sum(1 for r in segment_results if r.get('diagnosis_label') == 'malignant')
        if malignant_count > 0:
            lines.append(f"  疑似恶性: {malignant_count} 张")

        lines.append(f"  分类结果: {len(self.context['classification_results'])} 个")

        gland_caption = self.context.get('gland_caption')
        if isinstance(gland_caption, dict):
            caption_text = gland_caption.get('caption') or ""
            if caption_text:
                lines.append(f"  腺体描述: {str(caption_text)[:50]}...")
            elif gland_caption.get('error'):
                lines.append(f"  腺体描述: 失败 ({gland_caption.get('error')})")

        if self.context['fusion_result']:
            nodule_count = self.context['fusion_result'].get('total_nodule_instances', 0)
            lines.append(f"  融合结节实例: {nodule_count} 个")

        return '\n'.join(lines)


# 兼容性别名
ExecutorAgent = StaticExecutorAgent


if __name__ == "__main__":
    print("Executor Agent - 需要通过完整Pipeline测试")
