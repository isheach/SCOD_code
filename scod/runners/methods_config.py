# -*- coding: utf-8 -*-
"""
所有方法的注册表。

每个方法的 param_grid 都尽量与原项目中独立入口文件 (CBLOF.py / KNN.py / SCOD_gpu.py 等)
的 grid search 设置完全一致, 避免与已有实验数据对不上.

数值范围 (start, end, step) 的语义与 isheach.manage.generate_parameter_combinations 一致:
    (2, 100, 1)        -> [2, 3, 4, ..., 100]            共 99 个值
    (0.7, 0.95, 0.01)  -> [0.70, 0.71, ..., 0.95]        共 26 个值

主要原始来源 (边缘检测1.1 项目 + outlier_detection_1.6 项目):
    SCOD_gpu.py     -> n_neighbors=[2,100,1], alpha=[0.7,0.95,0.01], beta=[2,10,1]
    CBLOF.py        -> n_neighbors=[4,30,1], alpha=[0.8,0.95,0.01], beta=[3,10,1]
    COF.py          -> n_neighbors=range(2,101) (单参数)
    COPOD.py        -> 无参数
    ECOD.py         -> 无参数
    HBOS.py         -> n_neighbors=[10,11,1], alpha=[0.05,0.15,0.01], tol=[0.4,0.6,0.02]
    IForest.py      -> n_neighbors=[100,1000,1], max_features=[0.5,0.8,0.1]
    KNN.py          -> n_neighbors=[5,100,1], method=['largest','mean','median'], radius=[0.8,1.2,0.05]
    LOF.py          -> n_neighbors=range(20,101) (单参数)
    PCA.py          -> n_neighbors (n_components)=[0.6,0.95,0.05]
    Kmeans.py       -> cluster_num=[10,100,1]
    KMeans--.py     -> cluster_num=[3,100,1], l=[0.025,0.06,0.005]
    EMOutlier.py    -> cluster_num=[10,50,1]
    Silhouette.py   -> cluster_num=[10,100,1]
    RLOCI.py        -> n_neighbors=range(2,101) (单参数)

⚠️ 注意: 完整 grid 任务量非常大. 例如 IForest 的 (100,1000,1) × max_features 3 个值
= 2703 组参数 × 数据集数. 如果只是想跑通流程, 把 grid 改小即可.
"""

from .registry import MethodRunner, register
from .. import methods as M


# ==============================================================================
# 自研方法 (唯一)
# 与原 SCOD_gpu.py 的 grid 完全一致, 套到 MST_SCOD (NewMethod9) 上
# 参数语义与 NewMethod9.__init__ 签名匹配: n_neighbors, alpha, beta
# ==============================================================================
@register
class MSTSCODRunner(MethodRunner):
    """MST_SCOD: 基于最小生成树 + 树聚类的异常检测方法。"""
    name = 'MST_SCOD'
    device = 'cpu'
    # spawn 模式: 避免 numba JIT 在 fork 子进程里出现锁/状态问题
    use_spawn = True
    n_processes = None  # = os.cpu_count()
    param_grid = (
        ('n_neighbors', (2, 100, 1)),
        ('alpha',       (0.7, 0.95, 0.01)),
        ('beta',        (2, 10, 1)),
    )

    def build_clf(self, n_neighbors, alpha, beta, device):
        return M.MST_SCOD(
            n_neighbors=int(n_neighbors), alpha=alpha, beta=int(beta), device=device,
        )


# ==============================================================================
# Python / Pyod baseline
# build_clf 接收的关键字参数会原封不动传给底层类的 __init__,
# 所以 param_grid 里的参数名必须跟 Pyod 类的参数名一致.
# ==============================================================================
def _make_pyod_runner(name, cls, param_grid, int_params=('n_neighbors',)):
    """生成一个 Pyod baseline runner 并注册。

    int_params: 哪些参数需要从 float/numpy 转回 Python int (Pyod 内部有时要求严格 int).
    """

    def _build(device, **kw):
        for k in int_params:
            if k in kw and kw[k] is not None and not isinstance(kw[k], int):
                # 注意 PCA 的 n_neighbors 可能是 float (n_components), 不要强转
                if isinstance(kw[k], float) and not kw[k].is_integer():
                    continue
                kw[k] = int(kw[k])
        return cls(**kw)

    runner = MethodRunner(
        name=name, device='cpu', use_spawn=False, n_processes=None,
        param_grid=param_grid, build_clf=_build,
    )
    register(runner)
    return runner


# 与原 LOF.py 一致: 只扫 n_neighbors
# 原始 range(20, 101) 即 20..100, 这里写成 (20, 100, 1)
_make_pyod_runner('LOF',     M.PyodLOF,
                  (('n_neighbors', (20, 100, 1)),))

# 与原 COF.py 一致: range(2, 101) -> (2, 100, 1)
_make_pyod_runner('COF',     M.PyodCOF,
                  (('n_neighbors', (2, 100, 1)),))

# 与原 CBLOF.py 一致: n_neighbors / alpha / beta 三维 grid
_make_pyod_runner('CBLOF',   M.PyodCBLOF,
                  (('n_neighbors', (4, 30, 1)),
                   ('alpha',       (0.8, 0.95, 0.01)),
                   ('beta',        (3, 10, 1))))

# 与原 HBOS.py 一致: n_neighbors / alpha / tol 三维 (n_neighbors 实际不影响 HBOS 内部 n_bins='auto')
_make_pyod_runner('HBOS',    M.PyodHBOS,
                  (('n_neighbors', (10, 11, 1)),
                   ('alpha',       (0.05, 0.15, 0.01)),
                   ('tol',         (0.4, 0.6, 0.02))))

# 与原 KNN.py 一致: n_neighbors / method / radius 三维 grid
_make_pyod_runner('KNN',     M.PyodKNN,
                  (('n_neighbors', (5, 100, 1)),
                   ('method',      ['largest', 'mean', 'median']),
                   ('radius',      (0.8, 1.2, 0.05))))

# 与原 ECOD.py 一致: 无参数 (但 generate_parameter_combinations 至少要一个轴, 用占位)
# 这里只跑一次 contamination=0.1, 通过 contamination=None 占位让 grid 至少有一项
_make_pyod_runner('ECOD',    M.PyodECOD,
                  (('contamination', [0.1]),))

# 与原 IForest.py 一致: n_neighbors (即 n_estimators) + max_features
# ⚠ (100, 1000, 1) = 901 个值, 实际跑可以考虑收窄
_make_pyod_runner('IForest', M.PyodIForest,
                  (('n_neighbors',  (100, 1000, 1)),
                   ('max_features', (0.5, 0.8, 0.1))))

# 与原 PCA.py 一致: n_neighbors (即 n_components) 是 float, 不要 int 化
_make_pyod_runner('PCA',     M.PyodPCA,
                  (('n_neighbors', (0.6, 0.95, 0.05)),),
                  int_params=())  # 不转 int

# 与原 COPOD.py 一致: 无参数
_make_pyod_runner('COPOD',   M.PyodCOPOD,
                  (('contamination', [0.1]),))


# ==============================================================================
# R baseline (需要本机装 R + DDoutlier 包, 以及 Python 的 rpy2)
# 与原 RLOCI.py 一致: range(2, 101) -> (2, 100, 1)
# RINFLO / RNOF 原项目里没有独立入口文件, 套用 RLOCI 的 grid
# 用 spawn + 单进程: rpy2 + multiprocessing.fork 经常出 segfault
# ==============================================================================
def _make_r_runner(name, cls, param_grid):
    def _build(device, **kw):
        if 'n_neighbors' in kw and kw['n_neighbors'] is not None:
            kw['n_neighbors'] = int(kw['n_neighbors'])
        return cls(**kw)

    runner = MethodRunner(
        name=name, device='cpu', use_spawn=True, n_processes=1,
        param_grid=param_grid, build_clf=_build,
    )
    register(runner)
    return runner


_make_r_runner('RLOCI',  M.RLOCI,  (('n_neighbors', (2, 100, 1)),))
_make_r_runner('RINFLO', M.RINFLO, (('n_neighbors', (2, 100, 1)),))
_make_r_runner('RNOF',   M.RNOF,   (('n_neighbors', (2, 100, 1)),))


# ==============================================================================
# Java baseline (ELKI)
# 需要: 本机 java 命令 + scod/binaries/elki-0.8.0.jar
# 每个任务都要起 JVM 子进程, 并共用 temp_output.csv 临时文件 ->
# 默认单进程顺序执行避免冲突.
# ==============================================================================
def _make_java_runner(name, cls, param_grid):
    def _build(device, **kw):
        if 'cluster_num' in kw and kw['cluster_num'] is not None:
            kw['cluster_num'] = int(kw['cluster_num'])
        return cls(**kw)

    runner = MethodRunner(
        name=name, device='cpu', use_spawn=False, n_processes=1,
        param_grid=param_grid, build_clf=_build,
    )
    register(runner)
    return runner


# 与原 Kmeans.py 一致
_make_java_runner('Kmeans',     M.JavaKmeans,
                  (('cluster_num', (10, 100, 1)),))

# 与原 KMeans--.py 一致 (Kmeans-- 即 Kmeans Minus-Minus)
_make_java_runner('KMeansMM',   M.JavaKmeans__,
                  (('cluster_num', (3, 100, 1)),
                   ('l',           (0.025, 0.06, 0.005))))

# 与原 EMOutlier.py 一致
_make_java_runner('EMOutlier',  M.JavaEMOutlier,
                  (('cluster_num', (10, 50, 1)),))

# 与原 Silhouette.py 一致
_make_java_runner('Silhouette', M.JavaSilhouette,
                  (('cluster_num', (10, 100, 1)),))
