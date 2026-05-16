# -*- coding: utf-8 -*-
"""
结果分析: 把每个方法跑出来的明细 CSV 汇总成 "每个数据集 × 每个方法的最佳指标" 表格。

输入: 一个 CSV 文件，列顺序为
    [AUROC, AveragePrecision, R-Precision, Max-F1, RunTime,
     Dataset, MethodTag, Param1, Param2, Param3, ...]
    或者
    [MethodTag, Param1, Param2, Param3, Dataset, MethodSubTag,
     AUROC, AveragePrecision, R-Precision, Max-F1, RunTime]
    (前 5 列是指标+用时，第 5 列 Dataset，第 6 列 MethodTag，第 7 列以后是参数 —— 这是 1.6 旧版的格式；
     程序自动适配。)

输出: xlsx, 每行是 (Dataset, Method, 最佳参数组合, AUROC, AveragePrecision, R-Precision, Max-F1)。
"""

import os

import numpy as np
import pandas as pd
from tqdm import tqdm


_BAD_TOKENS = ('_', '.')


def _extract_dataset_base_name(input_str: str) -> str:
    """从 'Annthyroid_withoutdupl_norm_05_v1.csv' 取到 'Annthyroid'."""
    idx = input_str.find("_")
    return input_str[:idx] if idx > 0 else input_str


def process_data(input_file: str, output_file: str):
    """处理单个方法的结果文件，输出每个数据集上 AUROC 最高的那个参数组合。"""
    if input_file.endswith(".csv"):
        df = pd.read_csv(input_file)
    else:
        df = pd.read_excel(input_file, engine='openpyxl')

    original_columns = df.columns.tolist()
    original_data = df.to_dict()

    n_cols = len(original_columns)
    param_count = n_cols - 7  # 前 4 个指标 + 1 用时 + Dataset + Method = 7 个非参数列

    dataset_col = original_columns[5]
    method_col = original_columns[6]
    param_cols = original_columns[7:7 + param_count] if param_count > 0 else []
    metric_cols = original_columns[0:4]

    # 按数据集名分组，组内再按参数组合分组
    by_dataset: dict = {}
    for row_idx in range(len(original_data[dataset_col])):
        params = [original_data[c][row_idx] for c in param_cols]
        metrics = [original_data[c][row_idx] for c in metric_cols]
        key = _extract_dataset_base_name(original_data[dataset_col][row_idx])
        by_dataset.setdefault(key, []).append(params + metrics)

    rows = []
    for dataset_name, records in by_dataset.items():
        # 同一个 (数据集, 参数组合) 可能出现在多个 csv 切片里, 求平均
        agg = {}
        for rec in records:
            params_tuple = tuple(rec[:param_count])
            agg.setdefault(params_tuple, []).append(rec[param_count:])

        # 每个参数组合的平均指标
        param_means = [(p, np.mean(np.array(v), axis=0)) for p, v in agg.items()]

        if param_count > 0:
            # 选择 AUROC 最高的参数组合
            best_idx = int(np.argmax([m[0] for _, m in param_means]))
            best_params, best_metrics = param_means[best_idx]
            rows.append([dataset_name, original_data[method_col][0], *best_params, *best_metrics])
        else:
            # 无参数方法直接取整体平均
            mean_metrics = np.mean(np.array([m for _, m in param_means]), axis=0)
            rows.append([dataset_name, original_data[method_col][0], *mean_metrics])

    cols = ["Dataset", "Method"]
    cols += [f"Param{i + 1}" for i in range(param_count)]
    cols += ["AUROC", "AveragePrecision", "R-Precision", "Max-F1"]

    output_xlsx = output_file[:-4] + ".xlsx" if output_file.endswith(".csv") else output_file
    pd.DataFrame(rows, columns=cols).to_excel(output_xlsx, index=False)
    return output_xlsx


def aggregate_results(results_dir: str, output_dir: str):
    """
    把 results_dir 下所有 *.csv 都过一遍 process_data，输出到 output_dir。
    每个方法一份 xlsx。
    """
    os.makedirs(output_dir, exist_ok=True)
    files = [f for f in os.listdir(results_dir) if f.endswith(('.csv', '.xlsx'))]
    out_paths = []
    for f in tqdm(files, desc="分析结果"):
        in_path = os.path.join(results_dir, f)
        out_path = os.path.join(output_dir, f)
        try:
            out_paths.append(process_data(in_path, out_path))
        except Exception as e:
            print(f"[WARN] 处理 {f} 失败: {e}")
    return out_paths


def combine_into_single_table(analyze_dir: str, output_xlsx: str):
    """
    把每个方法的 xlsx 汇总到一张大表里, 每行是 (Dataset, Method, AUROC, AveragePrecision, R-Precision, Max-F1)。
    便于做方法横向对比。
    """
    rows = []
    for f in sorted(os.listdir(analyze_dir)):
        if not f.endswith('.xlsx'):
            continue
        df = pd.read_excel(os.path.join(analyze_dir, f))
        for _, r in df.iterrows():
            rows.append({
                'Dataset': r.get('Dataset'),
                'Method': r.get('Method'),
                'AUROC': r.get('AUROC'),
                'AveragePrecision': r.get('AveragePrecision'),
                'R-Precision': r.get('R-Precision'),
                'Max-F1': r.get('Max-F1'),
            })
    pd.DataFrame(rows).to_excel(output_xlsx, index=False)
    return output_xlsx
