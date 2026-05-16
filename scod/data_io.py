# -*- coding: utf-8 -*-
"""
数据集读取工具。

支持两种格式：
- ARFF (来自 ELKI / DAMI repository 标准格式)
- CSV  (从 ARFF 转换出来, 用 arff2csv 工具)

数据集目录由模块级常量 DEFAULT_DATA_DIR 指定，默认是项目根目录下的 data/。
也可以在 get_data_csv / get_data_arff 中显式传入 base_dir 参数。
"""

import os

import numpy as np
import pandas as pd

# 项目根目录: scod/data_io.py -> 项目根目录 -> data/
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.abspath(os.path.join(_THIS_DIR, '..', 'data'))


def _split_features_labels(dataset: np.ndarray):
    """
    解析 DAMI 风格的数据集: 倒数第二列是 yes/no 异常标签, 最后一列是 id。
    返回 (feature_matrix, label_array)。
    """
    data_set = dataset[:, :-2].astype(float)
    # 自动找出含 'yes' 或 'no' 的那一列作为标签列
    indices = [
        i for i, val in enumerate(dataset[0])
        if isinstance(val, str) and ('yes' in val.lower() or 'no' in val.lower())
    ]
    if not indices:
        raise ValueError("未找到标签列 (期望含 'yes'/'no' 字符串的列)")
    lab_set = dataset[:, indices[0]]
    lab_set = np.where(lab_set == 'yes', 1, np.where(lab_set == 'no', 0, lab_set)).astype(int)
    return data_set, lab_set


def get_data_csv(data_name: str, base_dir: str = None):
    """从 CSV 文件读取数据集。"""
    base_dir = base_dir or DEFAULT_DATA_DIR
    path = os.path.join(base_dir, data_name)
    df = pd.read_csv(path, skiprows=1, header=None)
    return _split_features_labels(np.array(df))


def get_data_arff(data_name: str, base_dir: str = None):
    """从 ARFF 文件读取数据集（需要 liac-arff 包）。"""
    import arff  # 局部导入，避免 ARFF 不用时也强制依赖
    base_dir = base_dir or DEFAULT_DATA_DIR
    path = os.path.join(base_dir, data_name)
    with open(path, 'r', encoding='utf-8') as f:
        data = arff.load(f)
    return _split_features_labels(np.array(data['data']))


def list_csv_datasets(base_dir: str = None):
    """列出数据目录中的所有 CSV 数据集。"""
    base_dir = base_dir or DEFAULT_DATA_DIR
    if not os.path.exists(base_dir):
        return []
    return sorted(f for f in os.listdir(base_dir) if f.endswith('.csv'))
