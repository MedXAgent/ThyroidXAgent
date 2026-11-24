"""
预处理Pipeline编排器
串行执行ROI提取，并行执行CDFI检测和区域分类
"""
import os
import sys
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ToolConfig, ImageInfo
from preprocessing.roi_preprocessor import ROIPreprocessor
from preprocessing.cdfi_detector import CDFIDetector
from preprocessing.region_classifier import RegionClassifier
from preprocessing.nodule_exists_classifier import NoduleExistsClassifier


def case_artifact_dir(temp_dir, image_paths) -> Path:
    """每个病例的临时目录 TEMP_DIR/cases/<键>：键取输入图像绝对路径（排序后）的 SHA-256 前 16 位。
    同一病例重跑用回同一目录；不同病例的 ROI 图、分割掩码与预处理结果互不覆盖。"""
    joined = "\n".join(sorted(os.path.abspath(str(p)) for p in image_paths))
    key = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
    return Path(temp_dir) / "cases" / key


class PreprocessingPipeline:
    """预处理Pipeline - 编排ROI提取、CDFI检测、区域分类"""

    def __init__(self, config: ToolConfig):
        """
        初始化预处理Pipeline

        Args:
            config: ToolConfig配置对象
        """
        self.config = config
        self.roi_preprocessor = ROIPreprocessor(config)
        self.cdfi_detector = CDFIDetector(config)
        self.region_classifier = RegionClassifier(config)
        self.nodule_exists_classifier = NoduleExistsClassifier(config)

        # 临时目录
        self.temp_dir = Path(config.TEMP_DIR)
        self.roi_output_dir = self.temp_dir / "roi_images"

    def process(self, image_paths: List[str], parallel: bool = True) -> Dict[str, ImageInfo]:
        """
        执行完整的预处理流程

        Args:
            image_paths: 输入图像路径列表
            parallel: 是否并行执行CDFI和区域分类

        Returns:
            以image_id为key的ImageInfo字典
        """
        print("\n" + "="*70)
        print("甲状腺超声图像预处理Pipeline")
        print("="*70)
        print(f"输入图像数量: {len(image_paths)}")

        # 创建输出目录：按病例分目录，避免不同病例的同名 ROI 图互相覆盖
        roi_output_dir = case_artifact_dir(self.temp_dir, image_paths) / "roi_images"
        roi_output_dir.mkdir(parents=True, exist_ok=True)

        # ===== 阶段1: ROI提取 (串行) =====
        print("\n[阶段1] ROI提取...")
        roi_results = self.roi_preprocessor.process_batch(
            image_paths,
            str(roi_output_dir)
        )

        # 过滤成功的结果
        successful_images = {
            image_id: result
            for image_id, result in roi_results.items()
            if result['success']
        }

        if not successful_images:
            print("警告: 所有图像ROI提取失败")
            return {}

        # 收集ROI图像路径
        roi_image_paths = [
            result['roi_path']
            for result in successful_images.values()
        ]

        # ===== 阶段2: CDFI检测 + 区域分类 + 结节存在性检测 (可并行) =====
        print("\n[阶段2] CDFI检测 + 区域分类 + 结节检测...")

        if parallel:
            # 并行执行
            cdfi_results, region_results, nodule_exists_results = self._parallel_detection(roi_image_paths)
        else:
            # 串行执行
            cdfi_results = self.cdfi_detector.detect_batch(roi_image_paths)
            region_results = self.region_classifier.classify_batch(roi_image_paths)
            nodule_exists_results = self.nodule_exists_classifier.classify_batch(roi_image_paths)

        # ===== 整合结果 =====
        print("\n[阶段3] 整合结果...")
        image_infos = self._merge_results(
            roi_results,
            cdfi_results,
            region_results,
            nodule_exists_results
        )

        # 打印汇总
        self._print_summary(image_infos)

        return image_infos

    def _parallel_detection(self, roi_image_paths: List[str]) -> tuple:
        """并行执行CDFI检测、区域分类和结节存在性检测"""
        cdfi_results = {}
        region_results = {}
        nodule_exists_results = {}

        with ThreadPoolExecutor(max_workers=3) as executor:
            # 提交任务
            cdfi_future = executor.submit(
                self.cdfi_detector.detect_batch,
                roi_image_paths,
                False  # 使用简单RGB检测
            )
            region_future = executor.submit(
                self.region_classifier.classify_batch,
                roi_image_paths
            )
            nodule_exists_future = executor.submit(
                self.nodule_exists_classifier.classify_batch,
                roi_image_paths
            )

            # 收集结果
            cdfi_results = cdfi_future.result()
            region_results = region_future.result()
            nodule_exists_results = nodule_exists_future.result()

        return cdfi_results, region_results, nodule_exists_results

    def _merge_results(
        self,
        roi_results: Dict[str, Dict],
        cdfi_results: Dict[str, Dict],
        region_results: Dict[str, Dict],
        nodule_exists_results: Dict[str, Dict]
    ) -> Dict[str, ImageInfo]:
        """整合所有预处理结果为ImageInfo对象"""
        image_infos = {}

        for image_id, roi_result in roi_results.items():
            if not roi_result['success']:
                continue

            roi_path = roi_result['roi_path']
            original_path = roi_result['original_path']

            # 获取CDFI结果
            cdfi_result = cdfi_results.get(roi_path, {})
            modal = cdfi_result.get('modal', 'original') if cdfi_result.get('success') else 'original'

            # 获取区域分类结果
            region_result = region_results.get(roi_path, {})
            region_code = region_result.get('region_code', 'unknown') if region_result.get('success') else 'unknown'

            # 获取结节存在性结果
            nodule_result = nodule_exists_results.get(roi_path, {})
            has_nodule = nodule_result.get('has_nodule') if nodule_result.get('success') else None

            # 创建ImageInfo
            image_info = ImageInfo(
                image_id=image_id,
                path=roi_path,
                original_path=original_path,
                region=region_code,
                modal=modal,
                has_nodule=has_nodule
            )

            image_infos[image_id] = image_info

        return image_infos

    def _print_summary(self, image_infos: Dict[str, ImageInfo]):
        """打印预处理汇总"""
        print("\n" + "="*70)
        print("预处理Pipeline完成")
        print("="*70)

        # 统计
        modal_counts = {'original': 0, 'cdfi': 0}
        region_counts = {}
        nodule_counts = {'has_nodule': 0, 'no_nodule': 0, 'unknown': 0}

        for info in image_infos.values():
            modal_counts[info.modal] = modal_counts.get(info.modal, 0) + 1
            region_counts[info.region] = region_counts.get(info.region, 0) + 1
            if info.has_nodule is True:
                nodule_counts['has_nodule'] += 1
            elif info.has_nodule is False:
                nodule_counts['no_nodule'] += 1
            else:
                nodule_counts['unknown'] += 1

        print(f"\n总图像数: {len(image_infos)}")

        print(f"\n模态分布:")
        for modal, count in modal_counts.items():
            print(f"  {modal}: {count}")

        print(f"\n区域分布:")
        for region, count in sorted(region_counts.items()):
            print(f"  {region}: {count}")

        print(f"\n结节检测:")
        print(f"  有结节: {nodule_counts['has_nodule']}")
        print(f"  无结节: {nodule_counts['no_nodule']}")
        if nodule_counts['unknown'] > 0:
            print(f"  未知: {nodule_counts['unknown']}")

        print("\n图像列表:")
        for image_id, info in image_infos.items():
            nodule_str = "有结节" if info.has_nodule else ("无结节" if info.has_nodule is False else "未知")
            print(f"  {image_id}: Region={info.region}, Modal={info.modal}, Nodule={nodule_str}")

    def save_results(self, image_infos: Dict[str, ImageInfo], output_path: str):
        """保存预处理结果到JSON文件"""
        data = {
            image_id: info.to_dict()
            for image_id, info in image_infos.items()
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"\n预处理结果已保存到: {output_path}")

    @staticmethod
    def load_results(input_path: str) -> Dict[str, ImageInfo]:
        """从JSON文件加载预处理结果"""
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return {
            image_id: ImageInfo.from_dict(info_dict)
            for image_id, info_dict in data.items()
        }


def main():
    """主函数 - 测试预处理Pipeline"""
    import argparse

    parser = argparse.ArgumentParser(description="预处理Pipeline测试")
    parser.add_argument("--image-dir", required=True, help="输入图像目录")
    parser.add_argument("--config", default="./agent_config.json", help="配置文件路径")
    parser.add_argument("--output", default="./preprocessing_results.json", help="输出JSON路径")
    parser.add_argument("--no-parallel", action="store_true", help="禁用并行处理")
    args = parser.parse_args()

    # 加载配置
    config = ToolConfig.from_json(args.config)

    # 获取图像列表
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    image_paths = []
    for f in sorted(os.listdir(args.image_dir)):
        if any(f.lower().endswith(ext) for ext in extensions):
            image_paths.append(os.path.join(args.image_dir, f))

    if not image_paths:
        print(f"错误: 在 {args.image_dir} 中未找到图像文件")
        return

    print(f"找到 {len(image_paths)} 张图像")

    # 执行预处理
    pipeline = PreprocessingPipeline(config)
    image_infos = pipeline.process(image_paths, parallel=not args.no_parallel)

    # 保存结果
    if image_infos:
        pipeline.save_results(image_infos, args.output)


if __name__ == "__main__":
    main()
