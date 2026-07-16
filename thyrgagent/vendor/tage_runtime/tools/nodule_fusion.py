"""
结节融合工具
根据区域分类和结节尺寸，将多张图像中的结节匹配融合为结节实例
使用 measure_nodule_diameter.py 进行精确测量
"""
import os
import sys
import json
import cv2
from typing import List, Dict, Any, Optional

from tools.base_tool import BaseTool


class NoduleFusionTool(BaseTool):
    """
    结节融合工具

    整合多张图像的结节信息为统一的结节实例
    使用精确的水平/垂直最大径测量进行匹配
    """

    def __init__(self, config):
        """
        初始化结节融合工具

        Args:
            config: ToolConfig配置对象
        """
        super().__init__(
            name="nodule_fusion",
            description="根据区域分类和结节尺寸，融合多张图像中的结节为统一实例"
        )
        self.config = config
        self._fusion_tool = None
        self._measure_module = None

    def _load_fusion_tool(self):
        """延迟加载融合工具和测量模块"""
        if self._fusion_tool is None:
            print("  [Fusion] 加载结节融合工具...")

            if self.config.NODULE_FUSION_DIR not in sys.path:
                sys.path.insert(0, self.config.NODULE_FUSION_DIR)

            from nodule_fusion import NoduleFusionTool as CoreFusionTool
            from measure_nodule_diameter import measure_nodules_from_mask, NoduleInfo

            self._fusion_tool = CoreFusionTool(
                tolerance=self.config.NODULE_FUSION_TOLERANCE,
                min_area=self.config.NODULE_FUSION_MIN_AREA
            )

            # 保存测量函数引用
            self._measure_nodules = measure_nodules_from_mask

            print("  [Fusion] 结节融合工具加载完成")

    def execute(self, **kwargs) -> Dict[str, Any]:
        """
        执行结节融合

        Args:
            image_infos: 预处理后的图像信息 {image_id: ImageInfo}
            segment_results: 分割结果列表
            classification_results: 分类结果列表(可选)
            spacing_results: spacing预测结果列表(可选)

        Returns:
            融合结果字典
        """
        image_infos = kwargs.get('image_infos', {})
        segment_results = kwargs.get('segment_results', [])
        classification_results = kwargs.get('classification_results', [])
        spacing_results = kwargs.get('spacing_results', [])

        return self.fuse_nodules(
            image_infos=image_infos,
            segment_results=segment_results,
            classification_results=classification_results,
            spacing_results=spacing_results
        )

    def fuse_nodules(
        self,
        image_infos: Dict[str, Any],
        segment_results: List[Dict],
        classification_results: Optional[List[Dict]] = None,
        spacing_results: Optional[List[Dict]] = None
    ) -> Dict[str, Any]:
        """
        融合结节信息

        Args:
            image_infos: 图像信息字典 (包含region区域代码)
            segment_results: 分割结果列表 (包含mask_path)
            classification_results: 分类结果列表
            spacing_results: spacing结果列表

        Returns:
            融合结果字典
        """
        self._load_fusion_tool()

        try:
            # 构建融合输入数据（包含成分信息用于匹配）
            fusion_input = self._build_fusion_input(
                image_infos=image_infos,
                segment_results=segment_results,
                classification_results=classification_results
            )

            if not fusion_input:
                return {
                    'success': False,
                    'error': '没有有效的结节数据进行融合',
                    'fused_nodules': []
                }

            # 执行融合
            fused_results = self._fusion_tool.fuse_nodules(fusion_input)

            # 附加分类和spacing信息
            enriched_nodules = self._enrich_nodule_info(
                fused_results=fused_results,
                classification_results=classification_results,
                spacing_results=spacing_results
            )

            return {
                'success': True,
                'fused_nodules': [n.to_dict() for n in enriched_nodules],
                'total_nodule_instances': len(enriched_nodules),
                'input_images': len(fusion_input),
                'message': f'融合完成: {len(fusion_input)} 张图像 → {len(enriched_nodules)} 个结节实例'
            }

        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': str(e),
                'fused_nodules': []
            }

    def _build_fusion_input(
        self,
        image_infos: Dict[str, Any],
        segment_results: List[Dict],
        classification_results: Optional[List[Dict]] = None
    ) -> List:
        """
        构建融合工具的输入数据

        使用 measure_nodule_diameter.py 精确测量每个结节的水平/垂直最大径
        同时提取 COMPOSITION 成分信息用于融合匹配
        """
        from nodule_fusion import ImageNoduleData, NoduleMeasurement

        # 建立image_id到分割结果的映射
        segment_map = {r['image_id']: r for r in segment_results if r.get('success')}

        # 建立image_id到成分(COMPOSITION)的映射
        composition_map = {}
        if classification_results:
            for r in classification_results:
                if r.get('success') and r.get('image_id'):
                    classifications = r.get('classifications', {})
                    # 提取 composition 的 class_name
                    comp_info = classifications.get('composition', {})
                    if comp_info:
                        composition_map[r['image_id']] = comp_info.get('class_name')

        fusion_input = []

        for image_id, info in image_infos.items():
            # 获取分割结果
            seg_result = segment_map.get(image_id)
            if not seg_result or not seg_result.get('nodule_detected'):
                continue

            # 获取图像区域信息
            if hasattr(info, 'region'):
                region_code = info.region
            else:
                region_code = info.get('region', 'unknown')

            # 获取掩码路径
            mask_path = seg_result.get('mask_path')
            if not mask_path or not os.path.exists(mask_path):
                print(f"  [Fusion] 警告: 掩码文件不存在 {mask_path}")
                continue

            # 读取掩码并精确测量结节
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"  [Fusion] 警告: 无法读取掩码 {mask_path}")
                continue

            # 二值化
            _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

            # 使用 measure_nodule_diameter.py 精确测量
            nodule_infos = self._measure_nodules(
                binary_mask,
                min_area=self.config.NODULE_FUSION_MIN_AREA,
                split_screen_check=True
            )

            if not nodule_infos:
                continue

            # 转换为 NoduleMeasurement
            measurements = [
                NoduleMeasurement(
                    horizontal=n.horizontal_diameter,
                    vertical=n.vertical_diameter,
                    area=n.area
                ) for n in nodule_infos
            ]

            # 获取该图像的成分信息（如果有）
            composition = composition_map.get(image_id)

            nodule_data = ImageNoduleData(
                image_id=image_id,
                mask_path=mask_path,
                region_code=region_code,
                confidence=1.0,
                nodules=measurements,
                composition=composition  # 传入成分信息
            )

            fusion_input.append(nodule_data)
            comp_str = f", 成分={composition}" if composition else ""
            print(f"  [Fusion] {image_id}: 区域={region_code}, 结节数={len(measurements)}{comp_str}")

        return fusion_input

    def _enrich_nodule_info(
        self,
        fused_results: List,
        classification_results: Optional[List[Dict]] = None,
        spacing_results: Optional[List[Dict]] = None
    ) -> List:
        """为融合结果附加分类和尺寸信息"""
        if not classification_results and not spacing_results:
            return fused_results

        # 建立映射
        class_map = {}
        if classification_results:
            for r in classification_results:
                if r.get('success'):
                    class_map[r['image_id']] = r.get('classifications', {})

        spacing_map = {}
        if spacing_results:
            for r in spacing_results:
                if r.get('success'):
                    spacing_map[r['image_id']] = {
                        'spacing_x': r.get('spacing_x_mm', 0),
                        'spacing_y': r.get('spacing_y_mm', 0)
                    }

        # 附加信息到每个融合结节
        for nodule in fused_results:
            # 获取关联的图像ID
            image_ids = list(nodule.images_map.keys())

            # 附加分类信息(使用第一个有效的)
            for img_id in image_ids:
                if img_id in class_map:
                    nodule.classifications = class_map[img_id]
                    break

            # 附加spacing信息(用于计算物理尺寸)
            for img_id in image_ids:
                if img_id in spacing_map:
                    spacing = spacing_map[img_id]
                    # 计算物理尺寸(mm)
                    if nodule.size.get('horizontal'):
                        nodule.size['horizontal_mm'] = nodule.size['horizontal'] * spacing['spacing_x']
                    if nodule.size.get('vertical'):
                        nodule.size['vertical_mm'] = nodule.size['vertical'] * spacing['spacing_y']
                    if nodule.size.get('depth'):
                        nodule.size['depth_mm'] = nodule.size['depth'] * spacing['spacing_x']
                    break

        return fused_results

    def format_fusion_report(self, fusion_result: Dict[str, Any]) -> str:
        """
        格式化融合结果为可读报告

        Args:
            fusion_result: fuse_nodules的返回结果

        Returns:
            格式化的报告字符串
        """
        if not fusion_result.get('success'):
            return f"融合失败: {fusion_result.get('error')}"

        nodules = fusion_result.get('fused_nodules', [])

        lines = [
            f"结节融合报告",
            f"="*50,
            f"总结节实例数: {len(nodules)}"
        ]

        region_names = {
            'left': '左叶',
            'right': '右叶',
            'bilateral': '双侧/峡部',
            'neck': '颈部'
        }

        for nodule in nodules:
            region = region_names.get(nodule['region'], nodule['region'])
            size = nodule.get('size', {})

            size_str = []
            if 'horizontal_mm' in size:
                size_str.append(f"水平{size['horizontal_mm']:.1f}mm")
            if 'vertical_mm' in size:
                size_str.append(f"垂直{size['vertical_mm']:.1f}mm")
            if 'depth_mm' in size:
                size_str.append(f"深度{size['depth_mm']:.1f}mm")
            if not size_str:
                # 像素尺寸
                if 'horizontal' in size:
                    size_str.append(f"水平{size['horizontal']}px")
                if 'vertical' in size:
                    size_str.append(f"垂直{size['vertical']}px")

            lines.append(f"\n结节 #{nodule['nodule_id']} ({region}):")
            lines.append(f"  尺寸: {', '.join(size_str)}")
            lines.append(f"  来源图像: {list(nodule['images_map'].keys())}")

            # 如果有分类结果
            if 'classifications' in nodule:
                lines.append(f"  TIRADS特征: {nodule['classifications']}")

        return '\n'.join(lines)

    def get_tool_description(self) -> Dict[str, Any]:
        """获取工具描述（供Planner使用）"""
        return {
            'name': self.name,
            'description': '将多张图像中的结节融合为统一实例，基于区域和尺寸匹配',
            'input': {
                'requires': ['segment_results', 'image_infos'],
                'optional': ['classification_results', 'spacing_results'],
                'description': '需要分割结果(掩码路径)和图像信息(区域代码)'
            },
            'dependencies': ['nodule_segment'],
            'output': {
                'fused_nodules': '融合后的结节实例列表，每个包含region、size、images_map',
                'total_nodule_instances': '总结节实例数量'
            }
        }


if __name__ == "__main__":
    print("结节融合工具 - 需要通过完整Pipeline测试")
