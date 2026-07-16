"""
腺体描述工具 (KMVE模型实现)
基于训练好的KMVE (SGF) 模型生成腺体描述
"""
import os
import json
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from typing import Dict, Any, List, Optional
from collections import Counter

from tools.base_tool import BatchTool


_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_MODEL_ROOT = Path(os.getenv("THYRG_MODEL_ROOT", str(_PROJECT_ROOT / "model_weights")))


class KMVETokenizer:
    """
    简化版Tokenizer用于推理
    从训练数据构建词表并进行解码
    """
    def __init__(self, ann_path: str, technical_word_path: str = None, threshold: int = 3):
        self.ann_path = ann_path
        self.threshold = threshold

        # 加载jieba并设置用户词典
        import jieba
        # 使用独立Tokenizer实例，避免全局jieba词典在长进程中被其他模块污染
        self._jieba = jieba.Tokenizer()
        if technical_word_path and os.path.exists(technical_word_path):
            self._jieba.load_userdict(technical_word_path)

        # 加载标注数据
        with open(ann_path, 'r', encoding='utf-8-sig') as f:
            self.ann = json.load(f)

        # 构建词表
        self.token2idx, self.idx2token = self._create_vocabulary()

    def _create_vocabulary(self):
        """从训练数据构建词表"""
        total_tokens = []
        for split in ['train', 'test', 'val']:
            if split not in self.ann:
                continue
            for example in self.ann[split]:
                tokens = list(self._jieba.lcut(example['finding']))
                total_tokens.extend(tokens)

        counter = Counter(total_tokens)
        vocab = [k for k, v in counter.items()] + ['<unk>']

        token2idx, idx2token = {}, {}
        for idx, token in enumerate(vocab):
            token2idx[token] = idx + 1
            idx2token[idx + 1] = token

        return token2idx, idx2token

    def get_vocab_size(self):
        return len(self.token2idx)

    def decode(self, ids):
        """将token IDs解码为文本"""
        txt = ''
        for i, idx in enumerate(ids):
            idx = int(idx)
            if idx > 0:
                if i >= 1:
                    txt += ''  # 中文不需要空格
                txt += self.idx2token.get(idx, '<unk>')
            else:
                break
        return txt

    def decode_batch(self, ids_batch):
        """批量解码"""
        return [self.decode(ids) for ids in ids_batch]


class KMVEConfig:
    """KMVE模型配置 (模拟训练时的args)"""
    def __init__(self):
        # 模型结构参数
        self.visual_extractor = 'resnet101'
        self.visual_extractor_pretrained = False  # 推理时不需要预训练
        self.d_model = 512
        self.d_ff = 512
        self.d_vf = 2048
        self.num_heads = 8
        self.num_layers = 3
        self.dropout = 0.1
        self.drop_prob_lm = 0.5
        self.use_bn = 0
        self.nhidden = 512

        # 生成参数
        self.max_seq_length = 150
        self.bos_idx = 0
        self.eos_idx = 0
        self.pad_idx = 0
        self.sample_n = 1
        self.output_logsoftmax = 1
        self.decoding_constraint = 0

        # 聚类数
        self.distiller_num = 5


class GlandCaptionTool(BatchTool):
    """
    腺体描述工具 - KMVE模型实现

    输入: 两张最能凸显腺体整体的图像(如双侧腺体同框或正切左右叶)
    输出: 甲状腺腺体的描述文本
    """

    def __init__(self, config=None):
        """
        初始化腺体描述工具

        Args:
            config: ToolConfig配置对象
        """
        super().__init__(
            name="gland_caption",
            description="选取最能凸显甲状腺腺体整体的图像，生成腺体整体描述"
        )
        self.config = config
        self._model = None
        self._tokenizer = None
        self._transform = None
        self._device = None

    def _load_model(self):
        """加载KMVE模型"""
        if self._model is not None and self._transform is not None and self._tokenizer is not None:
            return

        print("  [GlandCaption] 加载KMVE腺体描述模型...")

        # 确定设备
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 获取配置路径
        if self.config:
            model_path = self.config.GLAND_CAPTION_MODEL_PATH
            ann_path = self.config.GLAND_CAPTION_ANN_PATH
            tech_word_path = self.config.GLAND_CAPTION_TECHNICAL_WORD
        else:
            # 默认路径 (用于测试)
            model_path = str(_MODEL_ROOT / "gland_caption" / "models" / "model_best.pth")
            ann_path = str(_MODEL_ROOT / "gland_caption" / "gland_caption_kmve.json")
            tech_word_path = str(_MODEL_ROOT / "gland_caption" / "key_technical_words.txt")

        # 创建模型配置
        kmve_config = KMVEConfig()

        # 先清空内部状态，避免上一次失败留下半初始化对象
        self._model = None
        self._tokenizer = None
        self._transform = None

        def _build_and_load(current_tech_word_path):
            """构建tokenizer+model并加载checkpoint，成功才返回对象。"""
            tokenizer = KMVETokenizer(ann_path, current_tech_word_path)
            print(f"    词表大小: {tokenizer.get_vocab_size()}")

            from tools.kmve.SGF_model import SGF
            model = SGF(kmve_config, tokenizer)

            checkpoint = torch.load(model_path, map_location=self._device)
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
            model.load_state_dict(state_dict)
            model.to(self._device)
            model.eval()

            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
            ])
            return model, tokenizer, transform

        try:
            try:
                model, tokenizer, transform = _build_and_load(tech_word_path)
            except RuntimeError as e:
                err_text = str(e)
                # 兼容性兜底: 若词表维度不匹配，尝试不加载技术词典再构建一次
                if "size mismatch" in err_text and tech_word_path:
                    print("  [GlandCaption] 检测到词表维度不匹配，重试: 不加载 technical_word 词典...")
                    model, tokenizer, transform = _build_and_load(None)
                else:
                    raise

            # 仅在全部成功后再赋值，保证对象状态一致
            self._model = model
            self._tokenizer = tokenizer
            self._transform = transform

            print(f"  [GlandCaption] KMVE模型加载完成 (设备: {self._device})")
        except Exception:
            # 失败回滚，避免后续出现 'NoneType' object is not callable
            self._model = None
            self._tokenizer = None
            self._transform = None
            raise

    def _preprocess_images(self, image_paths: List[str]) -> torch.Tensor:
        """
        预处理图像

        Args:
            image_paths: 两张图像的路径列表

        Returns:
            处理后的图像tensor (1, 2, C, H, W)
        """
        images = []
        for path in image_paths[:2]:  # 只取前两张
            img = Image.open(path).convert('RGB')
            img = self._transform(img)
            images.append(img)

        # 如果只有一张图像，复制一份
        if len(images) == 1:
            images.append(images[0].clone())

        # Stack成 (2, C, H, W) 然后添加batch维度
        images_tensor = torch.stack(images, dim=0).unsqueeze(0)  # (1, 2, C, H, W)
        return images_tensor.to(self._device)

    def select_gland_images(self, image_infos: Dict[str, Dict]) -> List[str]:
        """
        选择最适合描述腺体整体的图像

        优先选择:
        1. 双侧腺体同框(M区域)的图像
        2. 正切左右叶(ML, MR)的图像
        3. 优先选择一张original模态和一张cdfi模态

        Args:
            image_infos: 图像信息字典

        Returns:
            选中的图像ID列表(最多2张)
        """
        # 按区域分组
        m_images = []  # 双侧/峡部
        ml_images = [] # 左叶正切
        mr_images = [] # 右叶正切

        for image_id, info in image_infos.items():
            region = info.get('region', '')
            if region == 'M':
                m_images.append((image_id, info))
            elif region == 'ML':
                ml_images.append((image_id, info))
            elif region == 'MR':
                mr_images.append((image_id, info))

        selected = []

        # 优先选择M区域
        if m_images:
            # 尝试选择一张original和一张cdfi
            original = [img for img in m_images if img[1].get('modal') == 'original']
            cdfi = [img for img in m_images if img[1].get('modal') == 'cdfi']

            if original:
                selected.append(original[0][0])
            if cdfi and len(selected) < 2:
                selected.append(cdfi[0][0])
            if not selected and m_images:
                selected.append(m_images[0][0])

        # 如果M区域不够，补充ML/MR
        if len(selected) < 2:
            for images in [ml_images, mr_images]:
                for image_id, info in images:
                    if image_id not in selected:
                        selected.append(image_id)
                        if len(selected) >= 2:
                            break
                if len(selected) >= 2:
                    break

        # 如果还不够，从所有图像中选择
        if len(selected) < 2:
            for image_id in image_infos:
                if image_id not in selected:
                    selected.append(image_id)
                    if len(selected) >= 2:
                        break

        return selected[:2]

    def execute_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量执行腺体描述生成

        Args:
            items: 每个item包含 {'image_infos': Dict, 'image_ids': Optional[List[str]]}

        Returns:
            结果列表
        """
        results = []

        for item in items:
            result = self.generate_caption(
                image_infos=item.get('image_infos', {}),
                image_ids=item.get('image_ids')
            )
            results.append(result)

        return results

    def generate_caption(
        self,
        image_infos: Dict[str, Dict],
        image_ids: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        生成腺体描述

        Args:
            image_infos: 预处理后的图像信息
            image_ids: 指定的图像ID列表，如果为None则自动选择

        Returns:
            结果字典
        """
        # 自动选择图像
        if image_ids is None:
            image_ids = self.select_gland_images(image_infos)

        if not image_ids:
            return {
                'success': False,
                'error': '没有找到适合描述腺体的图像',
                'caption': None
            }

        # 获取选中图像的信息
        selected_info = []
        image_paths = []
        for image_id in image_ids:
            if image_id in image_infos:
                info = image_infos[image_id]
                path = info.get('path') if isinstance(info, dict) else getattr(info, 'path', None)
                if path:
                    image_paths.append(path)
                    selected_info.append({
                        'image_id': image_id,
                        'region': info.get('region') if isinstance(info, dict) else getattr(info, 'region', None),
                        'modal': info.get('modal') if isinstance(info, dict) else getattr(info, 'modal', None),
                        'path': path
                    })

        if not image_paths:
            return {
                'success': False,
                'error': '无法获取选中图像的路径',
                'caption': None
            }

        # 确保模型已加载
        try:
            self._load_model()
        except Exception as e:
            return {
                'success': False,
                'error': f'模型加载失败: {str(e)}',
                'caption': None
            }

        # 预处理图像
        try:
            images = self._preprocess_images(image_paths)
        except Exception as e:
            return {
                'success': False,
                'error': f'图像预处理失败: {str(e)}',
                'caption': None
            }

        # 模型推理
        try:
            with torch.no_grad():
                output, _ = self._model(images, mode='sample')
                # output shape: (1, max_seq_length)
                caption = self._tokenizer.decode(output[0].cpu().numpy())
        except Exception as e:
            return {
                'success': False,
                'error': f'模型推理失败: {str(e)}',
                'caption': None
            }

        return {
            'success': True,
            'caption': caption,
            'selected_images': selected_info,
            'is_mock': False,  # 真实推理输出
            'message': f'腺体描述生成完成 (使用 {len(selected_info)} 张图像)'
        }

    def get_tool_description(self) -> Dict[str, Any]:
        """获取工具描述"""
        return {
            'name': self.name,
            'description': self.description,
            'input': {
                'image_infos': '预处理后的图像信息字典',
                'image_ids': '可选，指定用于生成描述的图像ID列表'
            },
            'output': {
                'caption': '腺体描述文本',
                'selected_images': '实际使用的图像信息'
            },
            'note': 'KMVE (SGF) 模型实现'
        }


if __name__ == "__main__":
    # 测试代码
    tool = GlandCaptionTool()

    # 模拟输入
    test_infos = {
        'image_001': {'region': 'ML', 'modal': 'original', 'path': '/path/1.png'},
        'image_002': {'region': 'M', 'modal': 'original', 'path': '/path/2.png'},
        'image_003': {'region': 'M', 'modal': 'cdfi', 'path': '/path/3.png'},
        'image_004': {'region': 'MR', 'modal': 'original', 'path': '/path/4.png'},
    }

    # 测试图像选择
    selected = tool.select_gland_images(test_infos)
    print("腺体描述工具测试:")
    print(f"  选中图像ID: {selected}")

    # 注意: 实际推理需要真实的图像路径和模型
    # result = tool.generate_caption(test_infos)
    # print(f"  成功: {result['success']}")
    # print(f"  描述: {result['caption']}")
