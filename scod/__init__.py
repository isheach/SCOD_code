# -*- coding: utf-8 -*-
"""
SCOD: 基于最小生成树和树聚类的异常检测算法。

主要算法 (在 methods.py 中实现):
- MST_SCOD: 基于 MST + tree_clustering 的异常检测方法

入口建议:
- 直接调用算法类: from scod.methods import MST_SCOD
- 跑实验: 用项目根目录的 main.py 串联所有方法
"""

from . import isheach
from . import methods
from . import data_io
from . import analyze

__version__ = '1.0.0'
__all__ = ['isheach', 'methods', 'data_io', 'analyze']
