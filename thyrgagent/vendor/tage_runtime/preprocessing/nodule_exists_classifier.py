"""
结节存在性分类器
封装 ThyroidNoduleExists 模型，用于预处理阶段检测图像是否包含结节
"""
import os
import sys
from typing import Dict, List, Optional
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

# 添加项目内 ThyroidNoduleExists 路径
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
NODULE_EXISTS_PATH = os.getenv(
    "THYRG_NODULE_EXISTS_ROOT",
    str(Path(os.getenv("THYRG_MODEL_ROOT", str(_PROJECT_ROOT / "model_weights"))) / "nodule_exists"),
)
if os.path.exists(NODULE_EXISTS_PATH):
    sys.path.insert(0, NODULE_EXISTS_PATH)


# 最佳阈值（基于测试集评估）
# Accuracy: 0.9830, Precision: 0.9652, Recall: 0.9848, F1: 0.9749
NODULE_EXISTS_THRESHOLD = 0.7295


class NoduleExistsClassifier:
    """
    结节存在性分类器

    封装 ThyroidNoduleExists 模型，批量检测图像是否包含结节
    使用阈值 0.7295 进行分类（而非默认的 0.5）
    """

    def __init__(self, config, threshold: float = None):
        """
        初始化分类器

        Args:
            config: ToolConfig 对象，包含模型路径
        """
        self.config = config
        self._model = None
        self._transform = None
        self._device = None
        self._class_names = ['no_nodule', 'has_nodule']
        # 使用配置的阈值或默认最佳阈值
        self.threshold = threshold if threshold is not None else NODULE_EXISTS_THRESHOLD

    def _load_model(self):
        """懒加载模型"""
        if self._model is not None:
            return

        print("  [NoduleExists] 加载结节存在性分类器...")

        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        import importlib.util

        nodule_exists_dir = getattr(self.config, 'NODULE_EXISTS_DIR', NODULE_EXISTS_PATH)

        # 保存原始状态
        original_sys_path = sys.path.copy()
        original_config = sys.modules.get('config')

        # 临时修改环境以加载正确的模块
        sys.path.insert(0, nodule_exists_dir)
        if 'config' in sys.modules:
            del sys.modules['config']

        try:
            # 加载 model 模块
            model_path = os.path.join(nodule_exists_dir, 'model.py')
            if not os.path.exists(model_path):
                raise ImportError(f"找不到 model.py: {model_path}")

            spec = importlib.util.spec_from_file_location("nodule_exists_model", model_path)
            model_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(model_module)

            # 加载 dataset 模块
            dataset_path = os.path.join(nodule_exists_dir, 'dataset.py')
            if not os.path.exists(dataset_path):
                raise ImportError(f"找不到 dataset.py: {dataset_path}")

            spec = importlib.util.spec_from_file_location("nodule_exists_dataset", dataset_path)
            dataset_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(dataset_module)
        finally:
            # 恢复原始状态
            sys.path = original_sys_path
            if original_config is not None:
                sys.modules['config'] = original_config
            elif 'config' in sys.modules:
                del sys.modules['config']

        # 加载模型
        checkpoint_path = getattr(self.config, 'NODULE_EXISTS_CHECKPOINT', None)
        if not checkpoint_path:
            raise ValueError("未配置 NODULE_EXISTS_CHECKPOINT")

        self._model = model_module.load_model(
            checkpoint_path=checkpoint_path,
            model_name='resnet50',
            num_classes=2,
            device=str(self._device)
        )
        self._model.eval()

        # 加载预处理变换
        self._transform = dataset_module.get_transforms('test')

        print(f"  [NoduleExists] 分类器加载完成 (设备: {self._device})")

    def classify_single(self, image_path: str) -> Dict:
        """
        单张图像分类

        Args:
            image_path: 图像路径

        Returns:
            {'has_nodule': bool, 'confidence': float, 'success': bool}
        """
        self._load_model()

        try:
            image = Image.open(image_path).convert('RGB')
            img_tensor = self._transform(image).unsqueeze(0).to(self._device)

            with torch.no_grad():
                outputs = self._model(img_tensor)
                probs = torch.softmax(outputs, dim=1)
                # 使用阈值进行分类（而非 argmax）
                nodule_prob = probs[0, 1].item()  # has_nodule 类的概率
                has_nodule = nodule_prob >= self.threshold

            return {
                'success': True,
                'has_nodule': has_nodule,
                'confidence': nodule_prob,
                'predicted_label': 'has_nodule' if has_nodule else 'no_nodule',
                'threshold_used': self.threshold
            }
        except Exception as e:
            return {
                'success': False,
                'has_nodule': None,
                'confidence': 0.0,
                'error': str(e)
            }

    def classify_batch(
        self,
        image_paths: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> Dict[str, Dict]:
        """
        批量图像分类

        Args:
            image_paths: 图像路径列表
            batch_size: 批次大小
            show_progress: 是否显示进度条

        Returns:
            {image_path: {'has_nodule': bool, 'confidence': float, 'success': bool}}
        """
        self._load_model()

        results = {}

        # 分批处理
        num_batches = (len(image_paths) + batch_size - 1) // batch_size
        iterator = range(num_batches)

        if show_progress:
            iterator = tqdm(iterator, desc="  [NoduleExists] Batch")

        for batch_idx in iterator:
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(image_paths))
            batch_paths = image_paths[start_idx:end_idx]

            # 加载和预处理图像
            batch_tensors = []
            valid_paths = []

            for path in batch_paths:
                try:
                    image = Image.open(path).convert('RGB')
                    img_tensor = self._transform(image)
                    batch_tensors.append(img_tensor)
                    valid_paths.append(path)
                except Exception as e:
                    results[path] = {
                        'success': False,
                        'has_nodule': None,
                        'confidence': 0.0,
                        'error': str(e)
                    }

            if not batch_tensors:
                continue

            # 批量推理
            batch_input = torch.stack(batch_tensors).to(self._device)

            with torch.no_grad():
                outputs = self._model(batch_input)
                probs = torch.softmax(outputs, dim=1)
                pred_classes = outputs.argmax(dim=1)

            # 存储结果（使用阈值进行分类）
            for i, path in enumerate(valid_paths):
                nodule_prob = probs[i, 1].item()  # has_nodule 类的概率
                has_nodule = nodule_prob >= self.threshold

                results[path] = {
                    'success': True,
                    'has_nodule': has_nodule,
                    'confidence': nodule_prob,
                    'predicted_label': 'has_nodule' if has_nodule else 'no_nodule',
                    'threshold_used': self.threshold
                }

        # 统计
        total = len(results)
        success_count = sum(1 for r in results.values() if r['success'])
        nodule_count = sum(1 for r in results.values() if r.get('has_nodule'))

        print(f"  [NoduleExists] 完成: {success_count}/{total} 成功, {nodule_count} 有结节")

        return results
