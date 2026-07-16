"""
Report Generator
基于执行上下文生成最终的超声诊断报告
"""
import os
import sys
import json
import ast
import importlib.util
import torch
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ToolConfig, get_region_description


class ReportGenerator:
    """
    报告生成器

    整合执行上下文中的所有信息，生成标准的超声所见和超声提示
    """

    def __init__(self, config: ToolConfig, use_llm: bool = True, llm_manager=None):
        """
        初始化报告生成器

        Args:
            config: ToolConfig配置对象
            use_llm: 是否使用LLM生成报告
            llm_manager: 共享的LLM管理器实例
        """
        self.config = config
        self.use_llm = use_llm
        self._llm_manager = llm_manager
        self.report_generation_method = getattr(config, 'REPORT_GENERATION_METHOD', 'auto') if config else 'auto'
        self._template_retrieval_module = None
        self._template_retrieval_banks = None
        self.last_generation_debug: Optional[Dict[str, Any]] = None

    def generate(self, context: Dict[str, Any]) -> str:
        """Generate final report from executor context."""
        print("\n" + "=" * 70)
        print("Generate Report")
        print("=" * 70)

        method = (self.report_generation_method or 'auto').lower()
        self.last_generation_debug = {
            "method": method,
            "success": True,
        }

        if method == 'template_retrieval':
            try:
                return self._generate_template_retrieval(context)
            except Exception as e:
                print(f"[ReportGenerator] template_retrieval failed: {e}, fallback to template.")
                self.last_generation_debug = {
                    "method": "template_retrieval",
                    "success": False,
                    "error": str(e),
                    "fallback": "template",
                }
                return self._generate_template_based(context)

        if method == 'template':
            return self._generate_template_based(context)

        if method == 'llm':
            if self.use_llm and self._llm_manager is not None:
                try:
                    return self._generate_with_llm(context)
                except Exception as e:
                    print(f"[ReportGenerator] llm failed: {e}, fallback to template.")
                    return self._generate_template_based(context)
            print("[ReportGenerator] report method is 'llm' but llm is unavailable, fallback to template.")
            return self._generate_template_based(context)

        # auto mode: keep original behavior
        if self.use_llm and self._llm_manager is not None:
            try:
                return self._generate_with_llm(context)
            except Exception as e:
                print(f"[ReportGenerator] llm failed in auto mode: {e}, fallback to template.")
                return self._generate_template_based(context)
        return self._generate_template_based(context)

    def _resolve_template_retrieval_path(self, configured_path: str, default_relative: str) -> Path:
        """Resolve absolute/relative path for template-retrieval assets."""
        project_root = Path(__file__).resolve().parents[2]
        raw_path = configured_path or default_relative
        p = Path(raw_path)
        if p.is_absolute():
            return p
        return (project_root / p).resolve()

    def _load_template_retrieval_module(self):
        """Lazy-load step8 template-retrieval module from file path."""
        if self._template_retrieval_module is not None:
            return self._template_retrieval_module

        script_path = self._resolve_template_retrieval_path(
            getattr(self.config, 'TEMPLATE_RETRIEVAL_SCRIPT_PATH', '') if self.config else '',
            'Template-retrieval-reportgenerate/step8_generate_report_v6.py'
        )
        if not script_path.exists():
            raise FileNotFoundError(f"template-retrieval script not found: {script_path}")

        spec = importlib.util.spec_from_file_location('template_retrieval_step8_v6', str(script_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"failed to load template-retrieval module: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._template_retrieval_module = module
        return module

    def _load_template_retrieval_json(self, configured_path: str, default_relative: str, required: bool = True):
        """Load template-retrieval json bank with optional fallback."""
        path = self._resolve_template_retrieval_path(configured_path, default_relative)
        if not path.exists():
            if required:
                raise FileNotFoundError(f"template-retrieval bank not found: {path}")
            return None
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _load_template_retrieval_banks_if_needed(self):
        """Lazy-load banks used by template-retrieval report generator."""
        if self._template_retrieval_banks is not None:
            return self._template_retrieval_banks

        if self.config is None:
            raise RuntimeError('config is required for template-retrieval report generation')

        template_bank = self._load_template_retrieval_json(
            getattr(self.config, 'TEMPLATE_RETRIEVAL_TEMPLATE_BANK_PATH', ''),
            'Template-retrieval-reportgenerate/template_bank_v5.json',
            required=True,
        )
        nodule_bank = self._load_template_retrieval_json(
            getattr(self.config, 'TEMPLATE_RETRIEVAL_NODULE_BANK_PATH', ''),
            'Template-retrieval-reportgenerate/nodule_template_bank_v8.json',
            required=True,
        )
        impression_bank = self._load_template_retrieval_json(
            getattr(self.config, 'TEMPLATE_RETRIEVAL_IMPRESSION_BANK_PATH', ''),
            'Template-retrieval-reportgenerate/impression_template_bank.json',
            required=False,
        )
        impression_clause_bank = self._load_template_retrieval_json(
            getattr(self.config, 'TEMPLATE_RETRIEVAL_IMPRESSION_CLAUSE_BANK_PATH', ''),
            'Template-retrieval-reportgenerate/impression_clause_bank.json',
            required=False,
        )

        self._template_retrieval_banks = {
            'template_bank': template_bank,
            'nodule_bank': nodule_bank,
            'impression_bank': impression_bank,
            'impression_clause_bank': impression_clause_bank,
        }
        return self._template_retrieval_banks

    @staticmethod
    def _normalize_context_for_template_retrieval(context: Dict[str, Any]) -> Dict[str, Any]:
        """Convert runtime context objects into plain dict for step8 build_report()."""
        tool = dict(context or {})

        image_infos = tool.get('image_infos') or {}
        normalized_image_infos = {}
        for image_id, info in image_infos.items():
            if isinstance(info, dict):
                normalized_image_infos[image_id] = info
            elif hasattr(info, 'to_dict'):
                normalized_image_infos[image_id] = info.to_dict()
            else:
                normalized_image_infos[image_id] = {
                    'image_id': image_id,
                    'path': getattr(info, 'path', ''),
                    'original_path': getattr(info, 'original_path', ''),
                    'region': getattr(info, 'region', ''),
                    'modal': getattr(info, 'modal', ''),
                }
        tool['image_infos'] = normalized_image_infos

        fusion_result = tool.get('fusion_result')
        if isinstance(fusion_result, str):
            parsed = None
            try:
                parsed = json.loads(fusion_result)
            except Exception:
                try:
                    parsed = ast.literal_eval(fusion_result)
                except Exception:
                    parsed = {}
            tool['fusion_result'] = parsed if isinstance(parsed, dict) else {}

        return tool

    def _generate_template_retrieval(self, context: Dict[str, Any]) -> str:
        """Generate report with Template-retrieval-reportgenerate/step8 (optional backend)."""
        module = self._load_template_retrieval_module()
        banks = self._load_template_retrieval_banks_if_needed()
        tool = self._normalize_context_for_template_retrieval(context)
        use_template_imp = getattr(self.config, 'TEMPLATE_RETRIEVAL_USE_TEMPLATE_IMPRESSION', True)

        report, debug = module.build_report(
            tool,
            banks['template_bank'],
            banks['nodule_bank'],
            banks['impression_bank'],
            banks['impression_clause_bank'],
            use_template_imp=use_template_imp,
        )

        self.last_generation_debug = {
            "method": "template_retrieval",
            "success": True,
            "template_retrieval_debug": debug if isinstance(debug, dict) else {},
        }

        imp_source = debug.get('imp_source', 'unknown') if isinstance(debug, dict) else 'unknown'
        print(f"  [ReportGenerator] Template-retrieval generation done (impression_source={imp_source})")
        return report

    def _generate_template_based(self, context: Dict[str, Any]) -> str:
        """基于模板生成报告"""
        sections = []

        # ===== 超声所见 =====
        sections.append("超声所见：")

        # 1. 腺体描述
        gland_caption = context.get('gland_caption') or {}
        if gland_caption.get('success'):
            sections.append(gland_caption.get('caption', ''))
        else:
            sections.append("甲状腺形态大小正常，腺包膜光滑，腺实质回声欠均匀，内见少量纤细分枝状彩色血流信号。")

        # 2. 结节描述
        fusion_result = context.get('fusion_result') or {}
        if fusion_result.get('success'):
            nodules = fusion_result.get('fused_nodules', [])

            # 按区域分组
            left_nodules = [n for n in nodules if n.get('region') == 'left']
            right_nodules = [n for n in nodules if n.get('region') == 'right']
            other_nodules = [n for n in nodules if n.get('region') not in ['left', 'right']]

            # 左叶结节
            if left_nodules:
                left_desc = self._format_nodule_description(left_nodules, "左叶", context)
                sections.append(left_desc)

            # 右叶结节
            if right_nodules:
                right_desc = self._format_nodule_description(right_nodules, "右叶", context)
                sections.append(right_desc)

            # 其他区域结节
            if other_nodules:
                other_desc = self._format_nodule_description(other_nodules, "峡部/颈部", context)
                sections.append(other_desc)

        # 3. 淋巴结
        sections.append("双侧颈部未见明显异常淋巴结回声。")

        # ===== 超声提示 =====
        sections.append("\n超声提示：")

        if fusion_result and fusion_result.get('fused_nodules'):
            nodules = fusion_result.get('fused_nodules', [])
            for nodule in nodules:
                region_name = {'left': '左叶', 'right': '右叶', 'bilateral': '峡部', 'neck': '颈部'}.get(
                    nodule.get('region'), '甲状腺')
                sections.append(f"甲状腺{region_name}结节，建议随诊观察；")
        else:
            sections.append("甲状腺未见明显异常回声。")

        return '\n'.join(sections)

    def _format_nodule_description(
        self,
        nodules: List[Dict],
        region_name: str,
        context: Dict[str, Any]
    ) -> str:
        """格式化结节描述"""
        if not nodules:
            return ""

        # 获取分类结果映射
        class_map = {}
        for r in context.get('classification_results', []):
            if r.get('success'):
                class_map[r['image_id']] = r.get('classifications', {})

        descriptions = []
        for nodule in nodules:
            nodule_id = nodule.get('nodule_id', 0)
            size = nodule.get('size', {})

            # 尺寸描述
            if 'horizontal_mm' in size and 'vertical_mm' in size:
                size_str = f"约{size['horizontal_mm']:.1f}×{size['vertical_mm']:.1f}mm"
            elif 'horizontal' in size and 'vertical' in size:
                size_str = f"约{size['horizontal']}×{size['vertical']}像素"
            else:
                size_str = ""

            # 获取分类特征(从关联图像)
            image_ids = list(nodule.get('images_map', {}).keys())
            features = {}
            for img_id in image_ids:
                if img_id in class_map:
                    features = class_map[img_id]
                    break

            # 构建描述
            desc_parts = []

            # 成分
            composition = features.get('composition', {}).get('class_name', '')
            if 'solid' in composition.lower() or '实性' in composition:
                desc_parts.append("实性低回声")
            elif 'mixed' in composition.lower() or '混合' in composition:
                desc_parts.append("混合性回声")
            elif 'cystic' in composition.lower() or '囊' in composition:
                desc_parts.append("囊性暗区")
            else:
                desc_parts.append("回声")

            # 尺寸
            if size_str:
                desc_parts.append(f"大小{size_str}")

            # 边缘
            margin = features.get('margin', {}).get('class_name', '')
            if '光滑' in margin or 'smooth' in margin.lower():
                desc_parts.append("边界清")
            elif '不规则' in margin or 'irregular' in margin.lower() or 'ill' in margin.lower():
                desc_parts.append("边界欠清，形态欠规则")
            else:
                desc_parts.append("边界可见")

            descriptions.append('，'.join(desc_parts))

        if len(descriptions) == 1:
            return f"甲状腺{region_name}探及{descriptions[0]}。"
        else:
            joined = "；另见".join(descriptions)
            return f"甲状腺{region_name}探及{joined}。"

    def _generate_with_llm(self, context: Dict[str, Any]) -> str:
        """使用LLM生成报告 (使用通道分离解析)"""
        if self._llm_manager is None:
            raise RuntimeError("LLM管理器未设置")

        if not self._llm_manager.is_loaded():
            self._llm_manager.load()

        prompt = self._build_report_prompt(context)

        # === DEBUG: 打印Report Generator Prompt ===
        print("\n" + "="*70)
        print("[Report LLM] Prompt:")
        print("="*70)
        print(prompt[:2000] + "..." if len(prompt) > 2000 else prompt)
        print("="*70 + "\n")

        # 使用Harmony编码调用LLM
        from openai_harmony import Message, Role, SystemContent, DeveloperContent, ReasoningEffort

        system_content = SystemContent.new().with_reasoning_effort(ReasoningEffort.LOW)
        system_msg = Message.from_role_and_content(Role.SYSTEM, system_content)

        developer_content = DeveloperContent.new().with_instructions(prompt)
        developer_msg = Message.from_role_and_content(Role.DEVELOPER, developer_content)

        user_msg = Message.from_role_and_content(Role.USER, "请生成诊断报告。")

        messages = [system_msg, developer_msg, user_msg]

        # 使用通道分离解析生成
        result = self._llm_manager.generate_with_parsing(
            messages,
            max_new_tokens=self.config.MAX_NEW_TOKENS,
            temperature=self.config.TEMPERATURE,
            top_p=self.config.TOP_P,
            verbose=True  # 显示通道分析调试信息
        )

        # === DEBUG: 打印各通道内容 ===
        print("\n" + "="*70)
        print("[Report LLM] 通道分离结果:")
        print("="*70)

        # 显示思考过程 (analysis channel)
        if result['analysis']:
            print("\n[思考过程 (analysis)]:")
            for msg in result['analysis']:
                content = msg['content'][:500] + "..." if len(msg['content']) > 500 else msg['content']
                print(content)
            print("-"*70)

        # 显示最终输出 (final channel)
        print("\n[最终输出 (final)]:")
        print(result['final_content'])
        print("="*70 + "\n")

        # 只返回final通道内容
        response = result['final_content']

        # 验证输出
        if response and "超声所见" in response:
            return response
        else:
            print("警告: LLM final通道输出格式不符，使用模板生成")
            return self._generate_template_based(context)

    def _build_report_prompt(self, context: Dict[str, Any]) -> str:
        """构建包含完整工具调用信息的报告生成 prompt。

        与训练时的 build_report_generation_prompt 格式完全一致

        包含：
        1. 腺体描述 (gland_caption)
        2. 腺体测量 (gland_measure_result)
        3. 结节信息 (fusion_result + segment_results + classification_results)
           - 通过 images_map 关联结节与分类/分割结果
           - 保留概率分布，不只是 winner
        4. 组学特征摘要 (radiomics_results)
        5. 淋巴结检测 (nkl_results)

        Args:
            context: 执行上下文
        """
        import re as re_module

        # 辅助函数
        def _ensure_dict(val):
            if isinstance(val, dict):
                return val
            return {}

        def _parse_fusion_result(fusion_result):
            """解析 fusion_result，处理字符串格式（包含 np.int64 等）"""
            if isinstance(fusion_result, dict):
                return fusion_result

            if isinstance(fusion_result, str):
                try:
                    cleaned = fusion_result
                    cleaned = re_module.sub(r"np\.int64\((\d+)\)", r"\1", cleaned)
                    cleaned = re_module.sub(r"np\.float64\(([\d.]+)\)", r"\1", cleaned)
                    return eval(cleaned)
                except Exception:
                    return {}
            return {}

        def _format_prob_top2(probs: Dict[str, float], threshold: float = 0.1) -> str:
            """格式化概率分布，显示 top 候选"""
            if not probs:
                return ""
            sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
            parts = []
            for name, prob in sorted_probs[:3]:
                if prob >= threshold:
                    parts.append(f"{name}({prob:.0%})")
            return " / ".join(parts) if parts else ""

        def _format_size_mm(size: Dict) -> str:
            """格式化尺寸为 A × B mm"""
            if not size:
                return "未知"

            h_mm = size.get('horizontal_mm')
            v_mm = size.get('vertical_mm')
            d_mm = size.get('depth_mm')

            if h_mm and v_mm:
                if d_mm:
                    return f"{float(h_mm):.1f} × {float(v_mm):.1f} × {float(d_mm):.1f} mm"
                else:
                    return f"{float(h_mm):.1f} × {float(v_mm):.1f} mm"

            h = size.get('horizontal', 0)
            v = size.get('vertical', 0)
            if h and v:
                return f"约 {int(h)} × {int(v)} 像素"

            return "未知"

        def _get_region_name(region: str) -> str:
            """区域名称映射"""
            return {
                'left': '左叶',
                'right': '右叶',
                'bilateral': '双侧/峡部',
                'isthmus': '峡部',
                'neck': '颈部'
            }.get(region, region or '未知')

        # =====================================================================
        # 1. 腺体描述
        # =====================================================================
        info_lines = []

        gland = _ensure_dict(context.get('gland_caption'))
        if gland.get('success'):
            info_lines.append(f"【腺体整体描述】\n{gland.get('caption', '')}")

        # =====================================================================
        # 1.5 腺体测量
        # =====================================================================
        gland_measure = _ensure_dict(context.get('gland_measure_result'))
        if gland_measure.get('success'):
            measurement_text = gland_measure.get('measurement_text', '')
            if measurement_text:
                info_lines.append(f"\n【腺体测量】\n{measurement_text}")

        # =====================================================================
        # 2. 构建查找表：image_id -> 分割/分类/组学结果
        # =====================================================================
        segment_map = {}
        for seg in (context.get('segment_results') or []):
            if isinstance(seg, dict) and seg.get('success'):
                segment_map[seg.get('image_id')] = seg

        classification_map = {}
        for clf in (context.get('classification_results') or []):
            if isinstance(clf, dict) and clf.get('success'):
                classification_map[clf.get('image_id')] = clf

        # =====================================================================
        # 3. 结节信息（通过 images_map 关联）
        # =====================================================================
        fusion = _parse_fusion_result(context.get('fusion_result'))

        if fusion.get('success'):
            nodules = fusion.get('fused_nodules', [])
            if nodules and isinstance(nodules, list):
                info_lines.append(f"\n【检测到的结节】共 {len(nodules)} 个")

                for n in nodules:
                    if not isinstance(n, dict):
                        continue

                    nodule_id = n.get('nodule_id', '?')
                    region = _get_region_name(n.get('region'))
                    size_str = _format_size_mm(n.get('size', {}))
                    images_map = n.get('images_map', {})

                    info_lines.append(f"\n## 结节 #{nodule_id} ({region})")
                    info_lines.append(f"- 尺寸: {size_str}")

                    source_images = list(images_map.keys())
                    if source_images:
                        info_lines.append(f"- 来源图像: {', '.join(source_images)}")

                    primary_image_id = source_images[0] if source_images else None

                    # 分割结果
                    if primary_image_id and primary_image_id in segment_map:
                        seg = segment_map[primary_image_id]
                        diag = seg.get('diagnosis_label', '')
                        diag_conf = seg.get('diagnosis_confidence', 0)
                        tirads = seg.get('tirads_level', '')
                        tirads_conf = seg.get('tirads_confidence', 0)
                        tirads_probs = seg.get('tirads_probabilities', [])

                        info_lines.append(f"- 分割诊断: {diag}(置信度{diag_conf:.2f}), TIRADS-{tirads}(置信度{tirads_conf:.2f})")

                        if tirads_probs and len(tirads_probs) >= 5:
                            probs_str = ", ".join([f"{i+1}级={p:.1%}" for i, p in enumerate(tirads_probs)])
                            info_lines.append(f"  - TIRADS概率分布: {probs_str}")

                    # 分类特征
                    if primary_image_id and primary_image_id in classification_map:
                        clf = classification_map[primary_image_id]
                        clsf = clf.get('classifications', {})
                        if isinstance(clsf, dict):
                            info_lines.append("- 特征分类:")

                            task_names = {
                                'margin': '边缘', 'shape': '形态', 'echogenicity': '回声',
                                'composition': '成分', 'echogenic_foci': '强回声灶'
                            }

                            for task, result in clsf.items():
                                if not isinstance(result, dict):
                                    continue
                                task_name = task_names.get(task, task)
                                probs = result.get('probabilities', {})
                                prob_str = _format_prob_top2(probs)
                                if prob_str:
                                    info_lines.append(f"  - {task_name}: {prob_str}")

        # =====================================================================
        # 4. 淋巴结检测
        # =====================================================================
        nkl_results = context.get('nkl_results', [])
        if nkl_results and isinstance(nkl_results, list):
            lymph_positive = [r for r in nkl_results
                             if isinstance(r, dict) and r.get('success') and r.get('has_lymph_node')]

            if lymph_positive:
                info_lines.append(f"\n【淋巴结检测】")
                info_lines.append(f"- 检测到 {len(lymph_positive)} 处可能含淋巴结的图像:")
                for r in lymph_positive[:3]:
                    path = r.get('image_path', '')
                    conf = r.get('confidence', 0)
                    img_name = os.path.basename(path) if path else "未知"
                    info_lines.append(f"  - {img_name}: 含淋巴结(置信度{conf:.2f})")
            else:
                info_lines.append(f"\n【淋巴结检测】")
                info_lines.append("- 未检测到明显淋巴结")

        # =====================================================================
        # 5. 组装最终 Prompt
        # =====================================================================
        prompt = f"""# 角色
你是一位专业的甲状腺超声诊断医生，需要根据提供的分析结果生成规范的超声诊断报告。
# 分析结果
{chr(10).join(info_lines)}

# 任务
基于以上分析结果，生成一份规范的超声诊断报告，包含"超声所见"和"超声提示"两部分。
请严格模仿上述参考报告的行文风格和结构。

# 报告结构模板
超声所见：
甲状腺左叶大小约__×__×__mm，右叶大小约__×__×__mm，峡部厚约__mm。
甲状腺形态__，包膜__，实质回声__，CDFI：__。
甲状腺[位置]见[回声类型]，大小约__×__mm，边界[清/欠清]，形态[规则/欠规则]，内部回声__，CDFI：__。
[淋巴结描述（仅在超声所见中描述，不要在超声提示中重复）]:
- 若检测到淋巴结: "颈部探及异常肿大淋巴结。"
- 若未检测到淋巴结: "双侧颈部未见明显异常淋巴结回声。"
超声提示：
甲状腺[位置][回声类型]，符合TI-RADS __级；/ 甲状腺[位置]未见明显异常回声。
（注意：超声提示中只写结节诊断和TIRADS分级，不要写淋巴结）

# 结节描述要求
- 同一位置的多个结节应合并描述：如"甲状腺左叶见多个低回声，大小约12×8mm、6×5mm等"
- 使用自然语言段落，不用编号列表
- 结节特征按顺序描述：回声类型→大小→边界→形态→内部回声→血流

# 严格禁止（违反将导致报告不合格）
1. 禁止使用编号列表格式（如"结节 #1"、"1. 结节"、"结节1"）
2. 禁止引用内部图像ID（如image_003、image_012）
3. 禁止显示置信度百分比（如89%、98%、0.56）
4. 禁止在"超声所见"中写TIRADS分级，TIRADS只在"超声提示"中出现
5. 禁止使用"诊断为良性"等非规范表述

# 错误示例（绝对避免）
结节 #1（image_003）：成分为混合囊性与实性（89%），回声为低回声（98%）
诊断为良性，TIRADS-3（置信度0.56）

# 正确示例（请模仿）
甲状腺左叶见多个低回声，较大约12×8mm、6×5mm，边界尚清，形态规则，内部回声欠均匀，CDFI：部分内可见血流信号。

# 输出
请简短思考后，将最终报告输出到final通道。报告内容以"超声所见："开头。
"""

        return prompt

    def save_report(self, report: str, output_dir: str) -> str:
        """保存报告到文件"""
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{timestamp}.txt"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"甲状腺超声诊断报告\n")
            f.write(f"{'='*50}\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*50}\n\n")
            f.write(report)

        print(f"报告已保存: {filepath}")
        return filepath


if __name__ == "__main__":
    # 测试模板生成
    generator = ReportGenerator(None, use_llm=False)

    # 模拟上下文
    test_context = {
        'gland_caption': {
            'success': True,
            'caption': '甲状腺形态大小正常，腺包膜光滑，腺实质回声欠均匀。'
        },
        'fusion_result': {
            'success': True,
            'fused_nodules': [
                {'nodule_id': 1, 'region': 'left', 'size': {'horizontal_mm': 10.5, 'vertical_mm': 8.2}, 'images_map': {'image_001': [0]}}
            ]
        },
        'classification_results': []
    }

    report = generator._generate_template_based(test_context)
    print("\n生成的报告:")
    print(report)
