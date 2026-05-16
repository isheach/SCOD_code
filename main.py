# -*- coding: utf-8 -*-
"""
MST_SCOD 主入口: 一次运行完成整个 pipeline。

流程:
    1. 遍历 METHOD_REGISTRY 中的每个 (或 CLI 指定的) 方法
    2. 对每个方法跑 (参数网格 × 数据集) 的全部组合, 直接输出到 results/{method}.csv
       (中间不需要手动搬运任何文件)
    3. 跑完所有方法之后, 用 scod.analyze 把所有方法的明细结果汇总成:
       - analyze/{method}.xlsx  (每个方法在每个数据集上的最佳超参 + 指标)
       - summary.xlsx           (所有方法横向对比的总表)

用法:
    # 跑全部方法
    python main.py

    # 只跑指定的几个方法
    python main.py --methods MST_SCOD LOF KNN HBOS

    # 列出所有可用方法
    python main.py --list

    # 指定自定义数据目录 / 结果目录
    python main.py --data-dir /path/to/data --results-dir /path/to/results

    # 只汇总分析 (不再重跑方法)
    python main.py --analyze-only
"""

import argparse
import os
import sys

# 让脚本能直接 `python main.py` 跑 (不需要 pip install -e .)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scod import analyze, data_io
from scod.runners import METHOD_REGISTRY, get_runner, run_method


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
DEFAULT_RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
DEFAULT_ANALYZE_DIR = os.path.join(PROJECT_ROOT, 'analyze')
DEFAULT_SUMMARY_PATH = os.path.join(PROJECT_ROOT, 'summary.xlsx')


def list_methods():
    print("已注册的方法:")
    for name, runner in METHOD_REGISTRY.items():
        n_params = len(runner.param_grid)
        print(f"  - {name:18s}  device={runner.device:4s}  n_params={n_params}")


def run_pipeline(method_names, data_dir, results_dir, analyze_dir, summary_path,
                 analyze_only=False):
    # 数据集列表
    datasets = data_io.list_csv_datasets(base_dir=data_dir)
    if not datasets and not analyze_only:
        print(f"[ERROR] 数据目录 {data_dir} 中没有找到 .csv 数据集")
        print(f"        把 DAMI 格式的 csv 放到 {data_dir} 后重试")
        sys.exit(1)

    if not analyze_only:
        print(f"将要跑的方法: {method_names}")
        print(f"将要跑的数据集 ({len(datasets)} 个): {datasets[:5]}{'...' if len(datasets) > 5 else ''}")
        print(f"结果输出到: {results_dir}")
        print()

        for name in method_names:
            try:
                runner = get_runner(name)
            except KeyError as e:
                print(f"[WARN] {e}")
                continue

            print(f"\n{'=' * 60}\n开始跑方法: {name}\n{'=' * 60}")
            try:
                run_method(runner, datasets, results_dir, data_dir=data_dir)
            except Exception as e:
                # 单个方法挂了不影响其他方法
                print(f"[ERROR] {name} 整体失败: {e}")
                import traceback
                traceback.print_exc()
                continue

    # 分析汇总
    print(f"\n{'=' * 60}\n开始汇总分析\n{'=' * 60}")
    if not os.path.exists(results_dir) or not os.listdir(results_dir):
        print(f"[ERROR] 结果目录 {results_dir} 为空, 没什么可分析的")
        return

    analyze.aggregate_results(results_dir, analyze_dir)
    analyze.combine_into_single_table(analyze_dir, summary_path)
    print(f"\n完成. 各方法的最佳参数明细在: {analyze_dir}/")
    print(f"     横向对比总表在: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="MST_SCOD 异常检测实验主入口")
    parser.add_argument('--methods', nargs='+', default=None,
                        help='只跑这些方法 (默认全部). 用 --list 查看所有名称')
    parser.add_argument('--data-dir', default=DEFAULT_DATA_DIR,
                        help=f'数据集目录 (默认 {DEFAULT_DATA_DIR})')
    parser.add_argument('--results-dir', default=DEFAULT_RESULTS_DIR,
                        help=f'结果目录 (默认 {DEFAULT_RESULTS_DIR})')
    parser.add_argument('--analyze-dir', default=DEFAULT_ANALYZE_DIR,
                        help=f'分析结果目录 (默认 {DEFAULT_ANALYZE_DIR})')
    parser.add_argument('--summary', default=DEFAULT_SUMMARY_PATH,
                        help=f'汇总表路径 (默认 {DEFAULT_SUMMARY_PATH})')
    parser.add_argument('--list', action='store_true', help='列出所有可用方法后退出')
    parser.add_argument('--analyze-only', action='store_true',
                        help='不重跑方法, 只对已有的结果做汇总分析')
    args = parser.parse_args()

    if args.list:
        list_methods()
        return

    method_names = args.methods or list(METHOD_REGISTRY.keys())
    run_pipeline(
        method_names=method_names,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        analyze_dir=args.analyze_dir,
        summary_path=args.summary,
        analyze_only=args.analyze_only,
    )


if __name__ == '__main__':
    main()
