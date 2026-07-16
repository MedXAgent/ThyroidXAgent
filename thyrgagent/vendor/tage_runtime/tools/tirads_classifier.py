"""
TIRADS 特征分类工具 (AutoGluon 多模态模型)
使用 5 个独立的 AutoGluon 模型进行 TIRADS 特征分类
每个模型输入: 图像 + Radiomics 特征
"""
import os
import sys
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from pathlib import Path

from tools.base_tool import BatchTool


# TIRADS 任务配置
TIRADS_TASKS = {
    "COMPOSITION": {
        "folder": "COMPOSITION_radiomics_fusion",
        "num_classes": 3,
        "class_names": ["Cystic", "Mixed cystic and solid", "Solid"],
        "chinese_names": ["囊性", "混合性", "实性"]
    },
    "ECHOGENICITY": {
        "folder": "ECHOGENICITY_radiomics_fusion",
        "num_classes": 4,
        "class_names": ["Anechoic", "Hyperechoic", "Hypoechoic", "Isoechoic"],
        "chinese_names": ["无回声", "高回声", "低回声", "等回声"]
    },
    "ECHOGENIC_FOCI": {
        "folder": "ECHOGENIC_FOCI_radiomics_fusion",
        "num_classes": 3,
        "class_names": ["Macrocalcifications", "None", "Punctate echogenic foci"],
        "chinese_names": ["粗大钙化", "无", "点状强回声"]
    },
    "MARGIN": {
        "folder": "MARGIN_radiomics_fusion",
        "num_classes": 2,
        "class_names": ["Ill-defined", "Smooth"],
        "chinese_names": ["边界模糊", "边界光滑"]
    },
    "SHAPE": {
        "folder": "SHAPE_radiomics_fusion",
        "num_classes": 2,
        "class_names": ["Taller-than-wide", "Wider-than-tall"],
        "chinese_names": ["纵横比≥1", "纵横比<1"]
    }
}


class RadiomicsExtractor:
    """
    内置 Radiomics 特征提取器
    与 AutoGluon 训练时使用的配置完全一致
    """

    def __init__(self):
        self._extractor = None

    def _create_extractor(self):
        """创建 PyRadiomics 特征提取器"""
        if self._extractor is not None:
            return

        import SimpleITK as sitk
        from radiomics import featureextractor

        # 关键设置：与训练时完全一致
        settings = {
            'binWidth': 25,
            'resampledPixelSpacing': None,
            'interpolator': sitk.sitkBSpline,
            'force2D': True,
            'force2Ddimension': 0,
            'correctMask': True,
            'geometryTolerance': 1e-3,
            'label': 1,
        }

        self._extractor = featureextractor.RadiomicsFeatureExtractor(**settings)

        # 启用特征类 (与训练一致)
        self._extractor.disableAllFeatures()
        self._extractor.enableFeatureClassByName('firstorder')
        self._extractor.enableFeatureClassByName('shape2D')
        self._extractor.enableFeatureClassByName('glcm')
        self._extractor.enableFeatureClassByName('glrlm')
        self._extractor.enableFeatureClassByName('glszm')
        self._extractor.enableFeatureClassByName('gldm')
        self._extractor.enableFeatureClassByName('ngtdm')

    def _load_and_preprocess(self, image_path: str, mask_path: str):
        """加载并预处理图像和 mask"""
        import cv2
        import SimpleITK as sitk

        # 读取图像 (转灰度)
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")

        # 读取 mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"无法读取 mask: {mask_path}")

        # 确保 mask 是二值的 (0 和 1)
        if mask.max() > 1:
            _, mask = cv2.threshold(mask, 127, 1, cv2.THRESH_BINARY)

        # 确保 mask 中有前景像素
        if mask.sum() == 0:
            raise ValueError(f"Mask 全为 0，没有前景区域: {mask_path}")

        # 确保图像和 mask 尺寸一致
        if img.shape != mask.shape:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        # 转换为 SimpleITK
        sitk_image = sitk.GetImageFromArray(img.astype(np.float32))
        sitk_mask = sitk.GetImageFromArray(mask.astype(np.uint8))

        return sitk_image, sitk_mask

    def extract(self, image_path: str, mask_path: str) -> Optional[Dict[str, float]]:
        """
        提取单个样本的 Radiomics 特征

        Returns:
            特征字典，失败返回 None
        """
        self._create_extractor()

        try:
            sitk_image, sitk_mask = self._load_and_preprocess(image_path, mask_path)
            feature_vector = self._extractor.execute(sitk_image, sitk_mask)

            # 清理：只保留特征，移除诊断信息
            clean_features = {}
            for key, value in feature_vector.items():
                if not key.startswith('diagnostics'):
                    if hasattr(value, 'item'):
                        clean_features[key] = value.item()
                    else:
                        clean_features[key] = value

            return clean_features

        except Exception as e:
            print(f"  [Radiomics] 提取失败: {e}")
            return None


class TIRADSClassifierTool(BatchTool):
    """
    TIRADS 特征分类工具 - 使用 AutoGluon 多模态模型

    输入: 图像 + 掩码
    输出: 5个 TIRADS 特征的分类结果
      - COMPOSITION: 成分
      - ECHOGENICITY: 回声
      - ECHOGENIC_FOCI: 强回声灶
      - MARGIN: 边缘
      - SHAPE: 形态
    """

    def __init__(self, config):
        """
        初始化 TIRADS 分类工具

        Args:
            config: ToolConfig 配置对象
        """
        super().__init__(
            name="tirads_classifier",
            description="使用AutoGluon多模态模型分析结节的TIRADS特征（成分、回声、强回声灶、边缘、形态）"
        )
        self.config = config
        self._predictors = {}  # task_name -> predictor
        self._radiomics_extractor = RadiomicsExtractor()
        self._loaded = False

    def _load_predictors(self):
        """延迟加载所有 AutoGluon 预测器"""
        if self._loaded:
            return

        print("  [TIRADS] 加载 AutoGluon 多模态模型...")

        from autogluon.multimodal import MultiModalPredictor

        base_dir = self.config.TIRADS_CLASSIFIER_BASE_DIR

        for task_name, task_config in TIRADS_TASKS.items():
            model_path = os.path.join(base_dir, task_config['folder'])

            if not os.path.exists(model_path):
                print(f"  [TIRADS] 警告: {task_name} 模型不存在: {model_path}")
                continue

            try:
                predictor = MultiModalPredictor.load(model_path)
                self._predictors[task_name] = predictor
                print(f"  [TIRADS] 加载 {task_name} 模型成功")
            except Exception as e:
                print(f"  [TIRADS] 加载 {task_name} 模型失败: {e}")

        self._loaded = True
        print(f"  [TIRADS] 共加载 {len(self._predictors)} 个模型")

    @staticmethod
    def _normalize_labels(raw_labels: Any, expected_len: int) -> List[Any]:
        """将预测标签统一转换为长度固定的列表。"""
        if isinstance(raw_labels, pd.Series):
            labels = raw_labels.tolist()
        elif isinstance(raw_labels, pd.DataFrame):
            if raw_labels.shape[1] > 0:
                labels = raw_labels.iloc[:, 0].tolist()
            else:
                labels = []
        elif isinstance(raw_labels, np.ndarray):
            if raw_labels.ndim > 1 and raw_labels.shape[1] == 1:
                raw_labels = raw_labels.reshape(-1)
            labels = raw_labels.tolist()
        elif isinstance(raw_labels, (list, tuple)):
            labels = list(raw_labels)
        else:
            labels = [raw_labels]

        # 兼容少数模型返回 [[label], [label], ...] 的场景
        labels = [
            (v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v)
            for v in labels
        ]

        if len(labels) < expected_len:
            labels.extend(["unknown"] * (expected_len - len(labels)))
        return labels[:expected_len]

    def _normalize_proba_rows(self, task_name: str, raw_proba: Any, expected_len: int) -> List[Dict[str, float]]:
        """
        将 predict_proba 输出统一转换为按样本行对齐的概率字典列表。
        为保持和旧逻辑一致，非DataFrame分支仍使用 sorted(class_names) 作为列顺序。
        """
        rows: List[Dict[str, float]] = []

        if isinstance(raw_proba, pd.DataFrame):
            n = min(expected_len, len(raw_proba))
            for i in range(n):
                rows.append({k: float(v) for k, v in raw_proba.iloc[i].to_dict().items()})
        else:
            arr = np.asarray(raw_proba)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)

            task_config = TIRADS_TASKS[task_name]
            class_names = sorted(task_config['class_names'])

            n = min(expected_len, arr.shape[0] if arr.ndim >= 2 else 0)
            for i in range(n):
                row = {}
                for j, name in enumerate(class_names):
                    if j < arr.shape[1]:
                        row[name] = float(arr[i][j])
                rows.append(row)

        while len(rows) < expected_len:
            rows.append({})

        return rows[:expected_len]

    @staticmethod
    def _to_python_scalar(value: Any) -> Any:
        """将numpy标量转换为Python标量。"""
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                return value
        return value

    def _format_task_result(self, task_name: str, pred_label: Any, proba_dict: Dict[str, float]) -> Dict[str, Any]:
        """按旧版输出格式构造单任务分类结果。"""
        pred_label = self._to_python_scalar(pred_label)
        confidence = float(proba_dict.get(pred_label, 0.0))

        task_config = TIRADS_TASKS[task_name]
        class_names = task_config['class_names']
        chinese_names = task_config['chinese_names']

        if pred_label in class_names:
            idx = class_names.index(pred_label)
            chinese_name = chinese_names[idx]
        else:
            chinese_name = pred_label

        return {
            'class_name': pred_label,
            'class_name_cn': chinese_name,
            'confidence': confidence,
            'probabilities': {k: float(v) for k, v in proba_dict.items()}
        }

    def classify_single(
        self,
        image_path: str,
        mask_path: str,
        image_id: str
    ) -> Dict[str, Any]:
        """
        分类单个结节的 TIRADS 特征

        Args:
            image_path: 图像路径
            mask_path: 掩码路径
            image_id: 图像ID

        Returns:
            分类结果字典
        """
        self._load_predictors()

        try:
            if not os.path.exists(mask_path):
                return {
                    'success': False,
                    'image_id': image_id,
                    'error': f'掩码文件不存在: {mask_path}'
                }

            # 1. 提取 Radiomics 特征
            features = self._radiomics_extractor.extract(image_path, mask_path)
            if features is None:
                return {
                    'success': False,
                    'image_id': image_id,
                    'error': 'Radiomics 特征提取失败'
                }

            # 2. 构建预测数据 (image + features)
            pred_data = {'image': image_path}
            pred_data.update(features)
            pred_df = pd.DataFrame([pred_data])

            # 3. 对每个任务进行预测
            classifications = {}

            for task_name, predictor in self._predictors.items():
                try:
                    # 预测
                    pred_label = predictor.predict(pred_df)[0]
                    pred_proba = predictor.predict_proba(pred_df)

                    if isinstance(pred_proba, pd.DataFrame):
                        proba_dict = pred_proba.iloc[0].to_dict()
                    else:
                        # 如果是数组，使用类别名称作为键
                        task_config = TIRADS_TASKS[task_name]
                        class_names = sorted(task_config['class_names'])
                        proba_dict = {name: float(pred_proba[0][i]) for i, name in enumerate(class_names)}

                    # 获取预测类别的置信度
                    confidence = proba_dict.get(pred_label, 0.0)

                    # 获取中文名称
                    task_config = TIRADS_TASKS[task_name]
                    class_names = task_config['class_names']
                    chinese_names = task_config['chinese_names']

                    if pred_label in class_names:
                        idx = class_names.index(pred_label)
                        chinese_name = chinese_names[idx]
                    else:
                        chinese_name = pred_label

                    classifications[task_name.lower()] = {
                        'class_name': pred_label,
                        'class_name_cn': chinese_name,
                        'confidence': float(confidence),
                        'probabilities': {k: float(v) for k, v in proba_dict.items()}
                    }

                except Exception as e:
                    print(f"  [TIRADS] {task_name} 预测失败: {e}")
                    classifications[task_name.lower()] = {
                        'class_name': 'unknown',
                        'class_name_cn': '未知',
                        'confidence': 0.0,
                        'probabilities': {},
                        'error': str(e)
                    }

            return {
                'success': True,
                'image_id': image_id,
                'image_path': image_path,
                'mask_path': mask_path,
                'classifications': classifications,
                'message': 'TIRADS特征分类完成'
            }

        except Exception as e:
            return {
                'success': False,
                'image_id': image_id,
                'image_path': image_path,
                'error': str(e)
            }

    def execute_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量执行 TIRADS 分类

        Args:
            items: 每个 item 包含 {'image_path': str, 'mask_path': str, 'image_id': str}

        Returns:
            分类结果列表
        """
        if not items:
            return []

        print(f"\n[TIRADS分类] 开始分类 {len(items)} 个结节...")

        self._load_predictors()

        # 结果按输入顺序回填，确保和旧版完全一致
        results: List[Optional[Dict[str, Any]]] = [None] * len(items)
        valid_entries: List[Dict[str, Any]] = []

        # 1) 预处理所有输入，提取Radiomics特征
        for i, item in enumerate(items):
            image_path = item['image_path']
            mask_path = item['mask_path']
            image_id = item.get('image_id', f'image_{i:03d}')

            if not os.path.exists(mask_path):
                results[i] = {
                    'success': False,
                    'image_id': image_id,
                    'error': f'掩码文件不存在: {mask_path}'
                }
                continue

            features = self._radiomics_extractor.extract(image_path, mask_path)
            if features is None:
                results[i] = {
                    'success': False,
                    'image_id': image_id,
                    'error': 'Radiomics 特征提取失败'
                }
                continue

            pred_data = {'image': image_path}
            pred_data.update(features)
            valid_entries.append({
                'index': i,
                'image_id': image_id,
                'image_path': image_path,
                'mask_path': mask_path,
                'pred_data': pred_data,
                'classifications': {}
            })

        # 2) 按任务批量推理（保持 predict + predict_proba 逻辑不变）
        if valid_entries:
            pred_df = pd.DataFrame([entry['pred_data'] for entry in valid_entries])

            for task_name, predictor in self._predictors.items():
                try:
                    batch_labels_raw = predictor.predict(pred_df)
                    batch_proba_raw = predictor.predict_proba(pred_df)

                    batch_labels = self._normalize_labels(batch_labels_raw, len(valid_entries))
                    batch_proba_rows = self._normalize_proba_rows(task_name, batch_proba_raw, len(valid_entries))

                    for row_idx, entry in enumerate(valid_entries):
                        task_result = self._format_task_result(
                            task_name=task_name,
                            pred_label=batch_labels[row_idx],
                            proba_dict=batch_proba_rows[row_idx]
                        )
                        entry['classifications'][task_name.lower()] = task_result

                except Exception as e:
                    print(f"  [TIRADS] {task_name} 批量预测失败: {e}")
                    for entry in valid_entries:
                        entry['classifications'][task_name.lower()] = {
                            'class_name': 'unknown',
                            'class_name_cn': '未知',
                            'confidence': 0.0,
                            'probabilities': {},
                            'error': str(e)
                        }

            for entry in valid_entries:
                results[entry['index']] = {
                    'success': True,
                    'image_id': entry['image_id'],
                    'image_path': entry['image_path'],
                    'mask_path': entry['mask_path'],
                    'classifications': entry['classifications'],
                    'message': 'TIRADS特征分类完成'
                }

        # 3) 保底补齐（理论上不会触发），避免返回None
        for i, result in enumerate(results):
            if result is None:
                image_id = items[i].get('image_id', f'image_{i:03d}')
                image_path = items[i].get('image_path', '')
                results[i] = {
                    'success': False,
                    'image_id': image_id,
                    'image_path': image_path,
                    'error': 'Unknown classification error'
                }

        # 4) 与旧版保持一致的逐样本日志输出
        final_results: List[Dict[str, Any]] = []
        for i, result in enumerate(results):
            assert result is not None
            final_results.append(result)
            image_id = result.get('image_id', f'image_{i:03d}')
            if result.get('success'):
                classifications = result.get('classifications', {})
                summary = []
                for task, info in classifications.items():
                    summary.append(f"{task}:{info.get('class_name_cn', '未知')}")
                print(f"  [{i+1}/{len(items)}] {image_id}: {', '.join(summary)}")
            else:
                print(f"  [{i+1}/{len(items)}] {image_id}: 分类失败 - {result.get('error')}")

        # 清理 CUDA 缓存
        self.cleanup_cuda()

        success_count = sum(1 for r in final_results if r['success'])
        print(f"\n[TIRADS分类] 完成: {success_count}/{len(items)} 成功")

        return final_results

    def format_classification_report(self, classification_result: Dict[str, Any]) -> str:
        """
        格式化分类结果为可读报告

        Args:
            classification_result: classify_single 的返回结果

        Returns:
            格式化的报告字符串
        """
        if not classification_result.get('success'):
            return f"分类失败: {classification_result.get('error')}"

        classifications = classification_result['classifications']
        lines = ["结节TIRADS特征分析:"]

        task_names_cn = {
            'composition': '成分',
            'echogenicity': '回声',
            'echogenic_foci': '强回声灶',
            'margin': '边缘',
            'shape': '形态'
        }

        for task_name, info in classifications.items():
            cn_name = task_names_cn.get(task_name, task_name)
            class_cn = info.get('class_name_cn', info['class_name'])
            lines.append(f"  {cn_name}: {class_cn} (置信度: {info['confidence']:.2%})")

        return '\n'.join(lines)

    def get_tool_description(self) -> Dict[str, Any]:
        """获取工具描述"""
        return {
            'name': self.name,
            'description': self.description,
            'input': {
                'image_path': '图像路径',
                'mask_path': '分割掩码路径(由nodule_segment返回)',
                'image_id': '图像ID'
            },
            'output': {
                'classifications': {
                    'composition': '成分(Cystic/Mixed/Solid)',
                    'echogenicity': '回声(Anechoic/Hyperechoic/Hypoechoic/Isoechoic)',
                    'echogenic_foci': '强回声灶(Macrocalcifications/None/Punctate)',
                    'margin': '边缘(Ill-defined/Smooth)',
                    'shape': '形态(Taller-than-wide/Wider-than-tall)'
                }
            }
        }


if __name__ == "__main__":
    # 测试代码
    import argparse

    parser = argparse.ArgumentParser(description="测试 TIRADS 分类")
    parser.add_argument("--image", required=True, help="图像路径")
    parser.add_argument("--mask", required=True, help="掩码路径")
    parser.add_argument("--config", default="./agent_config.json", help="配置文件")
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import ToolConfig

    config = ToolConfig.from_json(args.config)
    tool = TIRADSClassifierTool(config)

    results = tool.execute_batch([{
        'image_path': args.image,
        'mask_path': args.mask,
        'image_id': 'test_001'
    }])

    print("\n分类结果:")
    for r in results:
        if r['success']:
            print(tool.format_classification_report(r))
