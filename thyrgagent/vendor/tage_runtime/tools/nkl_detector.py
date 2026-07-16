"""
颈部淋巴结检测工具
用于检测颈部区域(region=NK)图像是否包含淋巴结
"""
import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

import torch
from PIL import Image

# 添加项目内 ThyroidNKL 路径
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
NKL_PATH = os.getenv(
    "THYRG_NKL_ROOT",
    str(Path(os.getenv("THYRG_MODEL_ROOT", str(_PROJECT_ROOT / "model_weights"))) / "nkl_detector"),
)
if os.path.exists(NKL_PATH):
    sys.path.insert(0, os.path.join(NKL_PATH, "thyroid_nkl"))

from .base_tool import BatchTool


class NKLDetectorTool(BatchTool):
    """
    颈部淋巴结检测工具

    检测颈部区域图像是否包含淋巴结
    仅适用于 region='NK' 的图像
    """

    CLASS_NAMES = ['NK (普通颈部)', 'NKL (含淋巴结)']

    def __init__(self, config):
        """
        初始化NKL检测工具

        Args:
            config: ToolConfig 配置对象
        """
        super().__init__(
            name='nkl_detector',
            description='检测颈部区域(region=NK)图像中是否存在淋巴结'
        )
        self.config = config
        self._model = None
        self._transform = None
        self._device = None

    def _load_model(self):
        """懒加载模型"""
        if self._model is not None:
            return

        print("  [NKL] 加载颈部淋巴结检测模型...")

        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        import importlib.util

        nkl_dir = getattr(self.config, 'NKL_DIR', os.path.join(NKL_PATH, 'thyroid_nkl'))

        # 保存原始状态
        original_sys_path = sys.path.copy()
        original_config = sys.modules.get('config')

        # 临时修改环境以加载正确的模块
        sys.path.insert(0, nkl_dir)
        if 'config' in sys.modules:
            del sys.modules['config']

        try:
            # 加载 model 模块
            model_path = os.path.join(nkl_dir, 'model.py')
            if not os.path.exists(model_path):
                raise ImportError(f"找不到 model.py: {model_path}")

            spec = importlib.util.spec_from_file_location("nkl_model", model_path)
            model_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(model_module)

            # 加载 dataset 模块
            dataset_path = os.path.join(nkl_dir, 'dataset.py')
            if not os.path.exists(dataset_path):
                raise ImportError(f"找不到 dataset.py: {dataset_path}")

            spec = importlib.util.spec_from_file_location("nkl_dataset", dataset_path)
            dataset_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(dataset_module)
        finally:
            # 恢复原始状态
            sys.path = original_sys_path
            if original_config is not None:
                sys.modules['config'] = original_config
            elif 'config' in sys.modules:
                del sys.modules['config']

        checkpoint_path = getattr(self.config, 'NKL_CHECKPOINT', None)
        if not checkpoint_path:
            raise ValueError("未配置 NKL_CHECKPOINT")

        backbone = getattr(self.config, 'NKL_BACKBONE', 'resnet34')
        img_size = getattr(self.config, 'NKL_IMG_SIZE', 224)

        self._model = model_module.load_model(
            checkpoint_path=checkpoint_path,
            backbone=backbone,
            device=str(self._device)
        )
        self._model.eval()

        self._transform = dataset_module.get_test_transform(img_size)

        print(f"  [NKL] 模型加载完成 (设备: {self._device})")

    def detect(self, image_path: str) -> Dict[str, Any]:
        """
        检测单张图像是否包含淋巴结

        Args:
            image_path: 图像路径

        Returns:
            {
                'success': bool,
                'has_lymph_node': bool,
                'prediction': str,
                'confidence': float,
                'probabilities': {'NK': float, 'NKL': float}
            }
        """
        self._load_model()

        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self._transform(image).unsqueeze(0).to(self._device)

            with torch.no_grad():
                outputs = self._model(image_tensor)
                probs = torch.softmax(outputs, dim=1)
                pred = torch.argmax(probs, dim=1).item()

            return {
                'success': True,
                'image_path': image_path,
                'has_lymph_node': pred == 1,
                'prediction': self.CLASS_NAMES[pred],
                'class_id': pred,
                'confidence': float(probs[0][pred]),
                'probabilities': {
                    'NK': float(probs[0][0]),
                    'NKL': float(probs[0][1])
                }
            }
        except Exception as e:
            return {
                'success': False,
                'image_path': image_path,
                'has_lymph_node': None,
                'error': str(e)
            }

    def execute_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        实现 BatchTool 接口的批量执行方法

        Args:
            items: 每个item包含 {'image_path': str, ...}

        Returns:
            检测结果列表
        """
        image_paths = [item.get('image_path') for item in items if item.get('image_path')]
        return self.detect_batch(image_paths, show_progress=False)

    def detect_batch(
        self,
        image_paths: List[str],
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        批量检测多张图像

        Args:
            image_paths: 图像路径列表
            show_progress: 是否显示进度

        Returns:
            检测结果列表
        """
        from tqdm import tqdm

        self._load_model()

        results = []
        iterator = image_paths
        if show_progress:
            iterator = tqdm(image_paths, desc="  [NKL] Detecting")

        for path in iterator:
            result = self.detect(path)
            results.append(result)

        # 统计
        success_count = sum(1 for r in results if r['success'])
        nkl_count = sum(1 for r in results if r.get('has_lymph_node'))

        print(f"  [NKL] 完成: {success_count}/{len(results)} 成功, {nkl_count} 含淋巴结")

        return results

    def detect_for_case(
        self,
        image_infos: Dict[str, Any],
        region_filter: str = 'NK'
    ) -> List[Dict[str, Any]]:
        """
        对病例中的颈部图像进行淋巴结检测

        Args:
            image_infos: {image_id: ImageInfo} 预处理结果
            region_filter: 要检测的区域代码 (默认 'NK')

        Returns:
            仅颈部图像的检测结果列表
        """
        # 筛选颈部图像
        nk_images = []
        for image_id, info in image_infos.items():
            if hasattr(info, 'region'):
                region = info.region
            else:
                region = info.get('region', '')

            if region == region_filter:
                if hasattr(info, 'path'):
                    nk_images.append((image_id, info.path))
                else:
                    nk_images.append((image_id, info.get('path')))

        if not nk_images:
            print(f"  [NKL] 未找到 region={region_filter} 的图像")
            return []

        print(f"  [NKL] 发现 {len(nk_images)} 张颈部图像")

        # 检测
        paths = [p for _, p in nk_images]
        results = self.detect_batch(paths, show_progress=True)

        # 添加 image_id
        for i, (image_id, _) in enumerate(nk_images):
            results[i]['image_id'] = image_id

        return results
