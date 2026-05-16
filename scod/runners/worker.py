# -*- coding: utf-8 -*-
"""
通用任务执行器。

合并了原项目里 6 份高度雷同的入口文件:
- SCOD.py / MSCOD.py (旧的手工 chunk-runner 模式)
- SCOD_gpu.py / MSCOD_cpu.py / MSTSCOD_cpu.py / MSTSCOD_new_cpu.py (新的 TaskManager 模式)

对外只提供一个函数: run_method(runner, ...) -> 直接把结果落到 results/{name}.csv。

新流程的关键改动:
1. 一次性生成所有 (参数组合 × 数据集) 任务, 不再切成 100 份手工搬运。
2. 工作进程启动时通过 initializer 把数据集预加载到内存, 避免每个任务重复 IO。
3. 边跑边以 chunk 形式 append 到 csv, 不会因为中途崩了而丢全部结果。
4. 自动支持断点续跑: 启动前读已有 csv, 跳过已经做过的任务。

如果跑的任务量非常大 (例如几十万组) 想要分多机协作, 可以改用底层的
scod.isheach.manage.TaskManager (保留在包里, 但 main 流程已不依赖它)。
"""

import multiprocessing
import os
import time
import warnings
from typing import Sequence

import pandas as pd
import torch

from .registry import MethodRunner
from ..isheach.manage import generate_parameter_combinations
from ..isheach import torch_fun
from .. import data_io


# ------------------------------------------------------------------------------
# 子进程内部使用的全局变量 (initializer 注入)
# ------------------------------------------------------------------------------
_WORKER_RUNNER: MethodRunner = None
_DATASET_CACHE: dict = {}


def _worker_init(runner: MethodRunner, dataset_names, data_dir):
    """每个工作进程启动时调用: 缓存数据集 + 设置线程数。"""
    global _WORKER_RUNNER, _DATASET_CACHE
    _WORKER_RUNNER = runner
    torch.set_num_threads(1)

    for name in dataset_names:
        try:
            feat, lab = data_io.get_data_csv(name, base_dir=data_dir)
            tensor = torch.tensor(feat, dtype=torch.float32, device=runner.device)
            tensor = (tensor - torch.mean(tensor)) / torch.std(tensor)
            _DATASET_CACHE[name] = (tensor, lab)
        except Exception as e:
            print(f"[worker_init pid={os.getpid()}] 加载 {name} 失败: {e}")
            _DATASET_CACHE[name] = (None, None)


def _worker_task(task_tuple):
    """单个 (参数组合, 数据集) 任务。返回结果行 list。"""
    runner = _WORKER_RUNNER
    n_params = len(runner.param_grid)

    param_values = task_tuple[:n_params]
    dataset_name = task_tuple[n_params]

    try:
        warnings.filterwarnings("ignore")
        data_feature, data_lab = _DATASET_CACHE.get(dataset_name, (None, None))
        if data_feature is None:
            raise RuntimeError(f"数据集 '{dataset_name}' 未在 worker_init 中加载成功")

        param_kwargs = {name: val for (name, _spec), val in zip(runner.param_grid, param_values)}
        clf = runner.build_clf(device=runner.device, **param_kwargs)

        start = time.time()
        clf.fit(data_feature)
        end = time.time()
        metrics = torch_fun.compute_metrics_vectorized(clf.get_score(), data_lab)

        row = [dataset_name, runner.name, *param_values]
        row.extend(metrics[0].tolist())
        row.append(end - start)

        if runner.device == 'cuda':
            del clf, data_feature
            torch.cuda.empty_cache()

        return row

    except Exception as e:
        print(f"[worker_task] 失败: {dataset_name} | params={param_values} | {e}")
        return [dataset_name, runner.name, *param_values, -1, -1, -1, -1, -1]


# ------------------------------------------------------------------------------
# CSV 持久化辅助
# ------------------------------------------------------------------------------
def _result_header(runner: MethodRunner):
    return (
        ['Dataset', 'Method']
        + [name for name, _ in runner.param_grid]
        + ['AUROC', 'AveragePrecision', 'R-Precision', 'Max-F1', 'RunTime']
    )


def _load_done_tasks(csv_path: str, n_params: int):
    """读已有 csv, 返回已经做过的 (dataset, *params) 集合, 用于断点续跑。"""
    if not os.path.exists(csv_path):
        return set()
    try:
        df = pd.read_csv(csv_path)
        if df.empty:
            return set()
        done = set()
        for _, r in df.iterrows():
            params = tuple(r.iloc[2:2 + n_params].tolist())
            done.add((r['Dataset'], *params))
        return done
    except Exception as e:
        print(f"[load_done_tasks] 读 {csv_path} 失败: {e}, 当作空集合处理")
        return set()


# ------------------------------------------------------------------------------
# 对外接口
# ------------------------------------------------------------------------------
def run_method(
    runner: MethodRunner,
    dataset_names: Sequence[str],
    results_dir: str,
    data_dir: str = None,
    flush_every: int = 100,
):
    """
    跑一个方法 (参数网格 × 数据集), 把结果写到 results_dir/{runner.name}.csv。

    Args:
        runner: MethodRunner 实例 (描述用什么类、参数网格、设备等)
        dataset_names: 数据集文件名列表 (会传给 data_io.get_data_csv)
        results_dir: 结果输出目录 (会确保存在)
        data_dir: 数据集所在目录 (None = data_io.DEFAULT_DATA_DIR)
        flush_every: 每跑完多少个任务把内存里的结果 flush 到 csv 一次
    """
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, f"{runner.name}.csv")

    n_params = len(runner.param_grid)
    header = _result_header(runner)

    # 1. 生成参数 × 数据集 的笛卡尔积
    param_specs = [spec for _, spec in runner.param_grid]
    all_tasks = generate_parameter_combinations(*param_specs, dataset_names)

    # 2. 断点续跑: 跳过已经做过的
    done = _load_done_tasks(csv_path, n_params)
    todo = [
        t for t in all_tasks
        if (t[n_params], *t[:n_params]) not in done
    ]
    if len(todo) < len(all_tasks):
        print(f"[{runner.name}] 跳过 {len(all_tasks) - len(todo)} 个已完成任务, 剩余 {len(todo)} 个")
    if not todo:
        print(f"[{runner.name}] 全部已完成, 跳过")
        return csv_path

    # 3. 如果文件不存在, 先写表头
    if not os.path.exists(csv_path):
        pd.DataFrame(columns=header).to_csv(csv_path, index=False)

    # 4. 启动进程池跑任务, 边跑边写
    if runner.use_spawn or runner.device == 'cuda':
        ctx = multiprocessing.get_context('spawn')
    else:
        ctx = multiprocessing.get_context()

    n_proc = runner.n_processes if runner.n_processes is not None else multiprocessing.cpu_count()
    print(f"[{runner.name}] 启动 {n_proc} 个工作进程, 共 {len(todo)} 个任务, device={runner.device}")

    unique_datasets = sorted({t[n_params] for t in todo})

    buffer = []
    n_done = 0
    t0 = time.time()
    with ctx.Pool(
        processes=n_proc,
        initializer=_worker_init,
        initargs=(runner, unique_datasets, data_dir),
    ) as pool:
        for row in pool.imap_unordered(_worker_task, todo, chunksize=1):
            buffer.append(row)
            n_done += 1
            if len(buffer) >= flush_every:
                pd.DataFrame(buffer).to_csv(csv_path, mode='a', header=False, index=False)
                buffer = []
                if n_done % (flush_every * 10) == 0:
                    elapsed = time.time() - t0
                    rate = n_done / elapsed if elapsed > 0 else 0
                    eta = (len(todo) - n_done) / rate if rate > 0 else 0
                    print(f"[{runner.name}] {n_done}/{len(todo)} done, "
                          f"{rate:.2f} task/s, ETA={eta:.0f}s")

    # flush 残留
    if buffer:
        pd.DataFrame(buffer).to_csv(csv_path, mode='a', header=False, index=False)

    print(f"[{runner.name}] 完成, 用时 {time.time() - t0:.1f}s → {csv_path}")
    return csv_path
