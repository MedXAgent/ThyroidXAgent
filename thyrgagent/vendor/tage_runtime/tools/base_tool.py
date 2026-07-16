"""
工具基类定义
"""
import gc
import torch
import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Union
from pathlib import Path


class BaseTool(ABC):
    """工具基类"""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self._model = None

    @abstractmethod
    def execute(self, **kwargs) -> Dict[str, Any]:
        """执行工具，子类必须实现"""
        pass

    def cleanup_cuda(self):
        """清理CUDA缓存"""
        if torch.cuda.is_available():
            before = torch.cuda.memory_allocated() / 1024**3
            torch.cuda.empty_cache()
            gc.collect()
            after = torch.cuda.memory_allocated() / 1024**3
            print(f"  [CUDA清理] {before:.2f}GB → {after:.2f}GB (释放 {before-after:.2f}GB)")

    def make_serializable(self, obj: Any) -> Any:
        """将对象转换为JSON可序列化格式"""
        if isinstance(obj, dict):
            return {k: self.make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self.make_serializable(item) for item in obj]
        elif isinstance(obj, (np.bool_, np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, Path):
            return str(obj)
        return obj

    def get_tool_description(self) -> Dict[str, Any]:
        """获取工具的描述信息，用于Planner"""
        return {
            'name': self.name,
            'description': self.description
        }


class BatchTool(BaseTool):
    """支持批量处理的工具基类"""

    def __init__(self, name: str, description: str):
        super().__init__(name, description)

    @abstractmethod
    def execute_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """批量执行工具

        Args:
            items: 每个item包含执行所需的参数

        Returns:
            每个item的执行结果列表
        """
        pass

    def execute(self, **kwargs) -> Dict[str, Any]:
        """单次执行，内部调用批量执行"""
        results = self.execute_batch([kwargs])
        return results[0] if results else {}


class ToolRegistry:
    """工具注册表"""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool):
        """注册工具"""
        self._tools[tool.name] = tool
        print(f"  [注册工具] {tool.name}")

    def get(self, name: str) -> BaseTool:
        """获取工具"""
        if name not in self._tools:
            raise KeyError(f"工具 '{name}' 未注册")
        return self._tools[name]

    def list_tools(self) -> List[str]:
        """列出所有已注册的工具"""
        return list(self._tools.keys())

    def get_all_descriptions(self) -> List[Dict[str, Any]]:
        """获取所有工具的描述"""
        return [tool.get_tool_description() for tool in self._tools.values()]
