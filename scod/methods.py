# -*- coding: utf-8 -*-
"""
异常检测算法集合 (清理版)。

自研方法 (唯一):
    MST_SCOD: 基于最小生成树 + 树聚类的异常检测方法 (原 NewMethod9)。

Baseline (Python / Pyod 系列):
    PyodLOF, PyodCOF, PyodCBLOF, PyodHBOS, PyodKNN,
    PyodECOD, PyodIForest, PyodPCA, PyodCOPOD.

Baseline (R / rpy2 调用 DDoutlier):
    RLOCI, RINFLO, RNOF. 需要本机安装 R 和 DDoutlier 包, 参考 README。

Baseline (Java subprocess, ELKI):
    JavaKmeans, JavaKmeans__, JavaEMOutlier, JavaSilhouette. 需要本机 java 命令可用,
    并把对应的 .jar 文件放在 scod/binaries/ 下, 参考 README。

辅助类 / 函数:
    NeighborsBase (所有方法的基类),
    UnionFind / Cluster / find_root / union_sets / find_connected_components_cpu /
    build_initial_clusters / find_mutual_min_edges / should_merge /
    update_cluster_connections / tree_clustering / partition_sublists.

已删除:
    NewMethod5/6/7/8 (效果不如 NewMethod9, 或跑不出结果),
    MyLOF / MyCOF (被 Pyod 版本替代的早期手写实现),
    PyodLOCI / PyodSOD / PyodROD / PyodOCSVM / PyNomalyloop (未在最终实验中使用),
    build_complete_distance_graph_manual (调试残留).
"""

import os
import random
import subprocess
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from numba import jit
from scipy.spatial.distance import pdist, squareform

import pyod.models.cblof as cblof
import pyod.models.cof as cof
import pyod.models.copod as copod
import pyod.models.ecod as ecod
import pyod.models.hbos as hbos
import pyod.models.iforest as iforest
import pyod.models.knn as knn
import pyod.models.lof as lof
import pyod.models.pca as pca

# rpy2 仅在使用 R baseline 时才真正调用. 这里 try-import,
# 没装 R 的用户仍然能正常使用其它方法.
try:
    from rpy2.robjects import r
    import rpy2.robjects as robjects
    from rpy2.robjects import pandas2ri
    _RPY2_OK = True
    _RPY2_ERROR = None
except Exception as _e:
    _RPY2_OK = False
    _RPY2_ERROR = _e
    r = None
    robjects = None
    pandas2ri = None

from .isheach import torch_fun
from .isheach.torch_fun import distance_utils
from .isheach.torch_fun import batched_minkowski_distance, mst_from


def _require_rpy2():
    if not _RPY2_OK:
        raise RuntimeError(
            f"使用 R baseline (RLOCI/RINFLO/RNOF) 需要安装 rpy2 和 R + DDoutlier 包. "
            f"原始报错: {_RPY2_ERROR}"
        )



class NeighborsBase:
    def __init__(self, metric="minkowski", p=2):
        """
        :param metric: 计算距离的方法
        :param p: minkowski方法的参数
        """
        self.metric = metric
        self.p = p
        self.time_cost = 0.0

    def fit(self, x, y):
        pass

    # 获取运算时间
    def get_time_cost(self):
        return self.time_cost


class UnionFind:
    def __init__(self, vertices):
        self.parent = {}
        self.rank = {}
        for v in vertices:
            self.parent[v] = v
            self.rank[v] = 0

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        rootX = self.find(x)
        rootY = self.find(y)
        if rootX != rootY:
            if self.rank[rootX] < self.rank[rootY]:
                self.parent[rootX] = rootY
            elif self.rank[rootX] > self.rank[rootY]:
                self.parent[rootY] = rootX
            else:
                self.parent[rootY] = rootX
                self.rank[rootX] += 1


def find_connected_components_cpu(edges):
    # Extract all unique vertices
    vertices = set()
    for edge in edges:
        a, b, c = edge
        vertices.add(a)
        vertices.add(b)

    # Initialize UnionFind
    uf = UnionFind(vertices)

    # Process edges to union vertices
    for edge in edges:
        a, b, c = edge
        uf.union(a, b)

    # Group vertices by root
    comp_vertices = {}
    for v in vertices:
        root = uf.find(v)
        if root not in comp_vertices:
            comp_vertices[root] = []
        comp_vertices[root].append(v)

    # Group edges by root
    comp_edges = {}
    for root in comp_vertices:
        comp_edges[root] = []

    for edge in edges:
        a, b, c = edge
        rootA = uf.find(a)
        comp_edges[rootA].append(edge)

    return comp_edges


# 先计算最小生成树，然后聚类的算法


class PyodLOF(NeighborsBase):
    def __init__(self, n_neighbors=20, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.method = lof.LOF(n_neighbors=n_neighbors, contamination=contamination, metric=metric, p=p)

    def fit(self, x, y=None):
        start = time.perf_counter()
        self.method.fit(x)
        end = time.perf_counter()
        self.time_cost = end - start
        return self.method.labels_

    def get_score(self):
        return self.method.decision_scores_


# 我写的COF算法


class PyodCOF(NeighborsBase):
    def __init__(self, n_neighbors=20, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.method = cof.COF(n_neighbors=n_neighbors, contamination=contamination)
        self.time_cost = 0.0

    def fit(self, x, y=None):
        start = time.perf_counter()
        self.method.fit(x)
        end = time.perf_counter()
        self.time_cost = end - start
        return self.method.labels_

    def get_score(self):
        return self.method.decision_scores_


# pyod的CBLOF算法


class PyodCBLOF(NeighborsBase):
    def __init__(self, n_neighbors=15, contamination=0.1, metric="minkowski", p=2, alpha=0.9, beta=5):
        super().__init__(metric=metric, p=p)
        self.method = cblof.CBLOF(n_clusters=n_neighbors, contamination=contamination, alpha=alpha, beta=beta)

    def fit(self, x, y=None):
        start = time.perf_counter()
        self.method.fit(x)
        end = time.perf_counter()
        self.time_cost = end - start
        return self.method.labels_

    def get_score(self):
        return self.method.decision_scores_


# pyod的LOCI算法


class PyodHBOS(NeighborsBase):
    def __init__(self, n_neighbors=None, contamination=0.1, metric="minkowski", p=2, alpha=0.1, tol=0.5):
        super().__init__(metric=metric, p=p)
        self.method = hbos.HBOS(contamination=contamination, n_bins="auto", alpha=alpha, tol=tol)

    def fit(self, x, y=None):
        start = time.perf_counter()
        self.method.fit(x)
        end = time.perf_counter()
        self.time_cost = end - start
        return self.method.labels_

    def get_score(self):
        return self.method.decision_scores_


# pyod的KNN算法


class PyodKNN(NeighborsBase):
    def __init__(self, n_neighbors=20, contamination=0.1, metric="minkowski", p=2, method='largest',
                 radius=1.0):
        super().__init__(metric=metric, p=p)
        self.method = knn.KNN(contamination=contamination, n_neighbors=n_neighbors, method=method, radius=radius)

    def fit(self, x, y=None):
        start = time.perf_counter()
        self.method.fit(x)
        end = time.perf_counter()
        self.time_cost = end - start
        return self.method.labels_

    def get_score(self):
        return self.method.decision_scores_


# pyod的SOD算法


class RLOCI(NeighborsBase):
    def __init__(self, n_neighbors=20, contamination=0.1, metric="minkowski", p=2, device=None):
        super().__init__(metric=metric, p=p)
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.score = None

    def fit(self, x, y=None):
        _require_rpy2()
        pandas2ri.activate()
        r('library("DDoutlier")')
        r_data = pandas2ri.py2rpy(pd.DataFrame(x.numpy()))
        start = time.perf_counter()
        robjects.globalenv["r_data"] = r_data
        self.score = torch.tensor(r('LOCI(dataset = r_data, alpha = 0.5, nn = 20, k = {n_neighbors})$MDEF'.format(
            n_neighbors=self.n_neighbors)))
        end = time.perf_counter()
        cls_value = torch.zeros(x.size(0))
        cls_value[torch.topk(self.score, k=round(x.size(0) * self.contamination))[1]] = 1
        self.time_cost = end - start
        return cls_value

    def get_score(self):
        return self.score


# R语言的INFLO算法


class RINFLO(NeighborsBase):
    def __init__(self, n_neighbors=20, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.score = None

    def fit(self, x, y=None):
        _require_rpy2()
        pandas2ri.activate()
        r('library("DDoutlier")')
        r_data = pandas2ri.py2rpy(pd.DataFrame(x.numpy()))
        start = time.perf_counter()
        robjects.globalenv["r_data"] = r_data
        self.score = torch.tensor(r('INFLO(dataset = r_data, k = {n_neighbors})'.format(n_neighbors=self.n_neighbors)))
        end = time.perf_counter()
        cls_value = torch.zeros(x.size(0))
        cls_value[torch.topk(self.score, k=round(x.size(0) * self.contamination))[1]] = 1
        self.time_cost = end - start
        return cls_value

    def get_score(self):
        return self.score


# R语言的NOF算法


class RNOF(NeighborsBase):
    def __init__(self, n_neighbors=20, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.score = None

    def fit(self, x, y=None):
        _require_rpy2()
        pandas2ri.activate()
        r('library("DDoutlier")')
        r_data = pandas2ri.py2rpy(pd.DataFrame(x.numpy()))
        start = time.perf_counter()
        robjects.globalenv["r_data"] = r_data
        self.score = torch.tensor(r('''
                sink("NUL")
                result <- NOF(dataset = r_data)$NOF
                sink()
                result
            '''))
        end = time.perf_counter()
        cls_value = torch.zeros(x.size(0))
        cls_value[torch.topk(self.score, k=round(x.size(0) * self.contamination))[1]] = 1
        self.time_cost = end - start
        return cls_value

    def get_score(self):
        return self.score


# pyod的ECOD算法


class PyodECOD(NeighborsBase):
    def __init__(self, n_neighbors=None, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.method = ecod.ECOD(contamination=contamination)

    def fit(self, x, y=None):
        start = time.perf_counter()
        self.method.fit(x)
        end = time.perf_counter()
        self.time_cost = end - start
        return self.method.labels_

    def get_score(self):
        return self.method.decision_scores_


class PyodIForest(NeighborsBase):
    def __init__(self, n_neighbors=100, contamination=0.1, metric="minkowski", p=2, max_features=1.0):
        super().__init__(metric=metric, p=p)
        self.method = iforest.IForest(contamination=contamination, n_estimators=n_neighbors, max_features=max_features)

    def fit(self, x, y=None):
        start = time.perf_counter()
        self.method.fit(x)
        end = time.perf_counter()
        self.time_cost = end - start
        return self.method.labels_

    def get_score(self):
        return self.method.decision_scores_


class PyodPCA(NeighborsBase):
    def __init__(self, n_neighbors=0.95, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.method = pca.PCA(contamination=contamination, n_components=n_neighbors)

    def fit(self, x, y=None):
        start = time.perf_counter()
        self.method.fit(x)
        end = time.perf_counter()
        self.time_cost = end - start
        return self.method.labels_

    def get_score(self):
        return self.method.decision_scores_


class PyodCOPOD(NeighborsBase):
    def __init__(self, n_neighbors=None, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.method = copod.COPOD(contamination=contamination)

    def fit(self, x, y=None):
        start = time.perf_counter()
        self.method.fit(x)
        end = time.perf_counter()
        self.time_cost = end - start
        return self.method.labels_

    def get_score(self):
        return self.method.decision_scores_


def save_tensor_to_csv(tensor_data, filename='temp_output.csv'):
    if tensor_data.is_cuda:
        numpy_data = tensor_data.cpu().numpy()
    else:
        numpy_data = tensor_data.numpy()
    # 获取数据的行数和列数
    n, m = numpy_data.shape

    # 创建表头
    headers = [f'att{i + 1}' for i in range(m)]

    current_dir = os.path.dirname(__file__)

    # 创建DataFrame并保存
    df = pd.DataFrame(numpy_data, columns=headers)
    df.to_csv(os.path.join(current_dir, filename), index=False)


class JavaKmeans(NeighborsBase):
    def __init__(self, cluster_num=10, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.cluster_num = cluster_num
        self.current_dir = os.path.dirname(__file__)
        self.len = None
        self.score = None
        self.contamination = contamination

    def fit(self,  x, y=None):
        save_tensor_to_csv(x)
        output_path = os.path.join(self.current_dir, "temp_output"+str(len(x))+str(self.cluster_num)+str(random.random()))
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        jar_path = os.path.join(self.current_dir, "binaries", "elki-0.8.0.jar")  # 替换为实际路径
        elki_args = [
            "KDDCLIApplication",
            "-algorithm", "outlier.clustering.KMeansOutlierDetection",  # 示例：调用DBSCAN算法
            "-dbc.in", os.path.join(self.current_dir, "temp_output.csv"),  # 输入文件
            "-kmeans.k", str(self.cluster_num),
            "-resulthandler", "ResultWriter",
            "-out", output_path  # 输出目录
        ]
        command = ["java", "-jar", jar_path] + elki_args
        start = time.perf_counter()
        result = subprocess.run(command, capture_output=True, text=True)

        with open(os.path.join(output_path, "cluster.txt"), "r", encoding="utf-8") as file:
            content = file.read()
            lof_values = re.findall(r"KMeans outlier scores=(-?[\d.]+)", content)
        self.score = torch.tensor(np.array([float(value) for value in lof_values]))
        cls_value = torch.zeros(x.size(0))
        cls_value[torch.topk(self.score, k=round(x.size(0) * self.contamination))[1]] = 1
        for file_name in os.listdir(output_path):
            os.remove(os.path.join(output_path, file_name))
        os.rmdir(output_path)
        os.remove(os.path.join(self.current_dir, 'temp_output.csv'))
        end = time.perf_counter()
        self.time_cost = end - start

        return cls_value

    def get_score(self):
        return self.score


class JavaKmeans__(NeighborsBase):
    def __init__(self, cluster_num=10, l=0.005, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.cluster_num = cluster_num
        self.current_dir = os.path.dirname(__file__)
        self.len = None
        self.score = None
        self.contamination = contamination
        self.l = l

    def fit(self,  x, y=None):
        save_tensor_to_csv(x)
        output_path = os.path.join(self.current_dir, "temp_output"+str(len(x))+str(self.cluster_num)+str(random.random()))
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        jar_path = os.path.join(self.current_dir, "binaries", "elki-0.8.0.jar")  # 替换为实际路径
        elki_args = [
            "KDDCLIApplication",
            "-algorithm", "outlier.clustering.KMeansMinusMinusOutlierDetection",  # 示例：调用DBSCAN算法
            "-dbc.in", os.path.join(self.current_dir, "temp_output.csv"),  # 输入文件
            "-kmeans.k", str(self.cluster_num),
            "-kmeansmm.l", str(self.l),
            "-resulthandler", "ResultWriter",
            "-out", output_path  # 输出目录
        ]
        command = ["java", "-jar", jar_path] + elki_args
        start = time.perf_counter()
        result = subprocess.run(command, capture_output=True, text=True)

        with open(os.path.join(output_path, "cluster.txt"), "r", encoding="utf-8") as file:
            content = file.read()
            lof_values = re.findall(r"Noise as outliers=(-?[\d.]+)", content)
        self.score = torch.tensor(np.array([float(value) for value in lof_values]))
        cls_value = torch.zeros(x.size(0))
        cls_value[torch.topk(self.score, k=round(x.size(0) * self.contamination))[1]] = 1
        for file_name in os.listdir(output_path):
            os.remove(os.path.join(output_path, file_name))
        os.rmdir(output_path)
        os.remove(os.path.join(self.current_dir, 'temp_output.csv'))
        end = time.perf_counter()
        self.time_cost = end - start

        return cls_value

    def get_score(self):
        return self.score


class JavaEMOutlier(NeighborsBase):
    def __init__(self, cluster_num=10, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.cluster_num = cluster_num
        self.current_dir = os.path.dirname(__file__)
        self.len = None
        self.score = None
        self.contamination = contamination

    def fit(self,  x, y=None):
        save_tensor_to_csv(x)
        output_path = os.path.join(self.current_dir, "temp_output"+str(len(x))+str(self.cluster_num)+str(random.random()))
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        jar_path = os.path.join(self.current_dir, "binaries", "elki-0.8.0.jar")  # 替换为实际路径
        elki_args = [
            "KDDCLIApplication",
            "-algorithm", "outlier.clustering.EMOutlier",  # 示例：调用DBSCAN算法
            "-dbc.in", os.path.join(self.current_dir, "temp_output.csv"),  # 输入文件
            "-em.k", str(self.cluster_num),
            "-resulthandler", "ResultWriter",
            "-out", output_path  # 输出目录
        ]
        command = ["java", "-jar", jar_path] + elki_args
        start = time.perf_counter()
        result = subprocess.run(command, capture_output=True, text=True)

        with open(os.path.join(output_path, "cluster.txt"), "r", encoding="utf-8") as file:
            content = file.read()
            lof_values = re.findall(r"EM Loglikelihoods=(-?[\d.]+)", content)
        self.score = torch.tensor(np.array([float(value) for value in lof_values]))
        cls_value = torch.zeros(x.size(0))
        cls_value[torch.topk(self.score, k=round(x.size(0) * self.contamination))[1]] = 1
        for file_name in os.listdir(output_path):
            os.remove(os.path.join(output_path, file_name))
        os.rmdir(output_path)
        os.remove(os.path.join(self.current_dir, 'temp_output.csv'))
        end = time.perf_counter()
        self.time_cost = end - start

        return cls_value

    def get_score(self):
        return self.score


class JavaSilhouette(NeighborsBase):
    def __init__(self, cluster_num=10, contamination=0.1, metric="minkowski", p=2):
        super().__init__(metric=metric, p=p)
        self.cluster_num = cluster_num
        self.current_dir = os.path.dirname(__file__)
        self.len = None
        self.score = None
        self.contamination = contamination

    def fit(self,  x, y=None):
        save_tensor_to_csv(x)
        output_path = os.path.join(self.current_dir, "temp_output"+str(len(x))+str(self.cluster_num)+str(random.random()))
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        jar_path = os.path.join(self.current_dir, "binaries", "elki-0.8.0.jar")  # 替换为实际路径
        elki_args = [
            "KDDCLIApplication",
            "-algorithm", "outlier.clustering.SilhouetteOutlierDetection",  # 示例：调用DBSCAN算法
            "-dbc.in", os.path.join(self.current_dir, "temp_output.csv"),  # 输入文件
            "-silhouette.clustering", "kmeans.HamerlyKMeans",
            "-kmeans.k", str(self.cluster_num),
            "-resulthandler", "ResultWriter",
            "-out", output_path  # 输出目录
        ]
        command = ["java", "-jar", jar_path] + elki_args
        start = time.perf_counter()
        result = subprocess.run(command, capture_output=True, text=True)

        with open(os.path.join(output_path, "cluster.txt"), "r", encoding="utf-8") as file:
            content = file.read()
            lof_values = re.findall(r"Silhouette scores=(-?[\d.]+)", content)
        self.score = torch.tensor(np.array([float(value) for value in lof_values]))
        cls_value = torch.zeros(x.size(0))
        cls_value[torch.topk(self.score, k=round(x.size(0) * self.contamination))[1]] = 1
        for file_name in os.listdir(output_path):
            os.remove(os.path.join(output_path, file_name))
        os.rmdir(output_path)
        os.remove(os.path.join(self.current_dir, 'temp_output.csv'))
        end = time.perf_counter()
        self.time_cost = end - start

        return cls_value

    def get_score(self):
        return self.score


class MST_SCOD(NeighborsBase):
    def __init__(self, n_neighbors=20, contamination=0.1, metric="minkowski", p=2, device='cpu', alpha=0.9, beta=3):
        """
        :param n_neighbors:int格式，用于说明有多少个邻近点
        :param contamination: 所有数据中异常值的比例
        :param metric: 计算距离的方法
        :param p: minkowski方法的参数
        :param device: 计算设备
        """
        super().__init__(metric, p)
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.alpha = alpha
        self.beta = beta
        self.method_value = None
        self.cluster_belong = None
        self.device = device
        self.x = None
        self.n_directions = None
        self.cluster_par_list = None
        self.cluster_num_list = None
        self.sign_index = None
        self.cluster_dis_list = None
        self.sample_num = None
        self.max_cluster_num = None
        self.cluster_belong_list = list()

    @torch.no_grad()
    def fit(self, x, y=None):
        """

        :param x:  输入数据，其中每一行为一组数据，输入格式为n*m,n为数据数量，m为特征维数
        :param y: 占位，保持api一致
        :return: 1*n的矩阵，-1表示为异常点，1表示为内点
        """
        start = time.perf_counter()

        self.sample_num = len(x)
        self.max_cluster_num = int(self.alpha * self.sample_num)

        # 计算最小生成树
        mst_edges = mst_from(x)

        # mst_edges = build_complete_distance_graph(x)

        # 检查，确定有几棵连通树
        mst_trees = find_connected_components_cpu(mst_edges)

        self.cluster_belong = list()

        # 遍历每一棵树u，聚类其中的簇
        for tree in mst_trees.values():
            cluster_rel = tree_clustering(tree, neighbour=self.n_neighbors, beta=self.beta, max_cluster_num=self.max_cluster_num)
            self.cluster_belong.extend(cluster_rel)

        large_cluster, small_cluster = partition_sublists(self.cluster_belong, self.alpha * self.sample_num)


        large_cluster = torch.tensor([item for sublist in large_cluster for item in sublist], device=self.device)
        small_cluster = torch.tensor([item for sublist in small_cluster for item in sublist], device=self.device)

        self.method_value = torch.zeros(self.sample_num, device=self.device)

        if len(small_cluster) != 0:
            self.method_value[small_cluster] = \
            torch_fun.row_wise_distance_topk(x[small_cluster], x[large_cluster], k=1, largest=False)[0][:, 0]
        self.method_value[large_cluster] = \
        torch_fun.row_wise_distance_topk(x[large_cluster], x[large_cluster], k=2, largest=False)[0][:, 1]

        cls_value = torch.zeros(self.sample_num, device=self.device)

        cls_value[torch.topk(self.method_value, k=round(self.sample_num * self.contamination))[1]] = 1
        end = time.perf_counter()
        self.time_cost = end - start
        return cls_value.to('cpu')

    def get_cluster(self):
        return self.cluster_belong

        # 获取method分数

    def get_score(self):
        return self.method_value.to('cpu')

    def get_clusters(self):
        return self.cluster_belong_list


@jit(nopython=True)
def find_root(parent, x):
    """查找元素的根节点（路径压缩）"""
    if parent[x] != x:
        parent[x] = find_root(parent, parent[x])
    return parent[x]


@jit(nopython=True)
def union_sets(parent, rank, x, y):
    """合并两个集合（按秩合并）"""
    root_x = find_root(parent, x)
    root_y = find_root(parent, y)

    if root_x != root_y:
        if rank[root_x] < rank[root_y]:
            parent[root_x] = root_y
        elif rank[root_x] > rank[root_y]:
            parent[root_y] = root_x
        else:
            parent[root_y] = root_x
            rank[root_x] += 1
        return True
    return False


class Cluster:
    """聚类类，存储聚类属性和边信息"""

    def __init__(self, root_id, nodes):
        self.root_id = root_id
        self.nodes = set(nodes)
        self.size = len(nodes)
        self.edges = []  # 聚类内部的边
        self.external_edges = {}  # 连接到其他聚类的边 {target_cluster: min_weight}

    def update_properties(self):
        """更新聚类的均值和标准差"""
        if self.edges:
            weights = [w for _, _, w in self.edges]
            self.mean = np.mean(weights)
            self.std = np.std(weights) if len(weights) > 1 else 0.0
        else:
            self.mean = 0.0
            self.std = 0.0

    def merge(self, other_cluster, connecting_edge_weight):
        """合并另一个聚类"""
        # 合并节点
        self.nodes.update(other_cluster.nodes)
        self.size = len(self.nodes)

        # 合并内部边
        self.edges.extend(other_cluster.edges)
        self.edges.append(('internal', 'internal', connecting_edge_weight))

        # 合并外部边，更新最小权重
        for target, weight in other_cluster.external_edges.items():
            if target != self.root_id and target != other_cluster.root_id:
                if target in self.external_edges:
                    self.external_edges[target] = min(self.external_edges[target], weight)
                else:
                    self.external_edges[target] = weight

        # 移除指向被合并聚类的边
        if other_cluster.root_id in self.external_edges:
            del self.external_edges[other_cluster.root_id]

        # 更新属性
        self.update_properties()


def build_initial_clusters(n, edges, node_to_idx, idx_to_node):
    """构建初始聚类"""
    clusters = {}
    for i in range(n):
        clusters[i] = Cluster(i, [idx_to_node[i]])

    # 为每个聚类添加内部边（初始为空）
    for cluster in clusters.values():
        cluster.update_properties()

    # 构建聚类间的连接
    for u, v, w in edges:
        u_idx, v_idx = node_to_idx[int(u)], node_to_idx[int(v)]
        cluster_u = u_idx
        cluster_v = v_idx

        if cluster_u != cluster_v:
            # 更新聚类间的最小边权重
            if cluster_v in clusters[cluster_u].external_edges:
                clusters[cluster_u].external_edges[cluster_v] = min(
                    clusters[cluster_u].external_edges[cluster_v], w)
            else:
                clusters[cluster_u].external_edges[cluster_v] = w

            if cluster_u in clusters[cluster_v].external_edges:
                clusters[cluster_v].external_edges[cluster_u] = min(
                    clusters[cluster_v].external_edges[cluster_u], w)
            else:
                clusters[cluster_v].external_edges[cluster_u] = w

    return clusters


def find_mutual_min_edges(clusters):
    """找到互为最小边的边"""
    mutual_edges = []

    for cluster_id, cluster in clusters.items():
        if not cluster.external_edges:
            continue

        # 找到该聚类的最小外部边
        min_weight = min(cluster.external_edges.values())
        min_targets = [target for target, weight in cluster.external_edges.items()
                       if abs(weight - min_weight) < 1e-10]

        # 检查是否为双向最小
        for target in min_targets:
            if target in clusters and cluster_id in clusters[target].external_edges:
                target_min_weight = min(clusters[target].external_edges.values())
                if abs(clusters[target].external_edges[cluster_id] - target_min_weight) < 1e-10:
                    # 避免重复添加
                    if cluster_id < target:
                        mutual_edges.append((cluster_id, target, cluster.external_edges[target]))

    return mutual_edges


def should_merge(cluster1, cluster2, edge_weight, neighbour, beta, max_cluster_num):
    """判断两个聚类是否应该合并"""
    if cluster1.size + cluster2.size > max_cluster_num:
        return False
    # 条件1: 都是单元素集合
    if cluster1.size < neighbour and cluster2.size < neighbour:
        return True

    # 条件2: 单元素集合和多元素集合
    elif (cluster2.size >= neighbour > cluster1.size) or (cluster1.size >= neighbour > cluster2.size):
        single_cluster = cluster1 if cluster1.size < neighbour else cluster2
        multi_cluster = cluster2 if cluster1.size < neighbour else cluster1

        # 检查是否在均值alpha*标准差范围内
        upper_bound = multi_cluster.mean + beta * multi_cluster.std
        if edge_weight <= upper_bound:
            return True

    # 条件3: 两个多元素集合
    elif cluster1.size >= neighbour and cluster2.size >= neighbour:
        # 检查是否都在对方的均值±alpha*标准差范围内
        in_range1 = (cluster1.mean - beta * cluster1.std <= cluster2.mean <=
                     cluster1.mean + beta * cluster1.std)
        in_range2 = (cluster2.mean - beta * cluster2.std <= cluster1.mean <=
                     cluster2.mean + beta * cluster2.std)
        in_range3 = edge_weight <= cluster1.mean + beta * cluster1.std
        in_range4 = edge_weight <= cluster2.mean + beta * cluster2.std

        if in_range1 and in_range2 and in_range3 and in_range4:
            return True

    return False


def update_cluster_connections(clusters, parent):
    """更新聚类间的连接关系"""
    # 重新构建聚类映射
    cluster_map = {}
    for old_id, cluster in clusters.items():
        new_root = find_root(parent, old_id)
        if new_root not in cluster_map:
            cluster_map[new_root] = clusters[new_root]
            cluster.root_id = new_root
        else:
            # 这个聚类已经被合并，跳过
            continue

    # 更新外部边连接
    for cluster in cluster_map.values():
        new_external_edges = {}
        for target, weight in cluster.external_edges.items():
            new_target = find_root(parent, target)
            if new_target != cluster.root_id:
                if new_target in new_external_edges:
                    new_external_edges[new_target] = min(new_external_edges[new_target], weight)
                else:
                    new_external_edges[new_target] = weight
        cluster.external_edges = new_external_edges

    return cluster_map


def tree_clustering(edges_list, neighbour, beta, max_cluster_num):
    """
    树聚类算法

    参数:
    edges_list: 树的边列表，格式 [[u, v, w], ...]
    neighbour: 邻居阈值
    alpha: 标准差系数

    返回:
    聚类结果，每个聚类包含的节点集合
    """
    # 转换输入为numpy数组以便处理
    edges = np.array(edges_list, dtype=np.float64)

    # 找到所有节点
    all_nodes = set()
    for u, v, w in edges:
        all_nodes.add(int(u))
        all_nodes.add(int(v))
    n = len(all_nodes)
    nodes_list = sorted(all_nodes)
    node_to_idx = {node: idx for idx, node in enumerate(nodes_list)}
    idx_to_node = {idx: node for idx, node in enumerate(nodes_list)}

    # 初始化并查集
    parent = np.arange(n)
    rank = np.zeros(n, dtype=np.int32)

    # 构建初始聚类
    clusters = build_initial_clusters(n, edges, node_to_idx, idx_to_node)

    changed = True
    iteration = 0
    temp = len(clusters)
    while changed:
        # print(f"迭代 {iteration}, 当前聚类数: {len(set(find_root(parent, i) for i in range(n)))}")
        changed = False

        # 找到互为最小边的边
        mutual_edges = find_mutual_min_edges(clusters)

        # 按权重排序，优先合并权重小的边
        mutual_edges.sort(key=lambda x: x[2])

        # 检查合并条件并合并
        for cluster1_id, cluster2_id, weight in mutual_edges:
            # 检查根节点是否相同（是否已经合并）
            root1 = find_root(parent, cluster1_id)
            root2 = find_root(parent, cluster2_id)

            if root1 == root2:
                continue

            cluster1 = clusters[root1]
            cluster2 = clusters[root2]

            # 检查合并条件
            if should_merge(cluster1, cluster2, weight, neighbour, beta, max_cluster_num):
                # 合并集合
                if union_sets(parent, rank, root1, root2):
                    new_root = find_root(parent, root1)
                    old_root = root2 if new_root == root1 else root1

                    # 合并聚类
                    if new_root == root1:
                        clusters[new_root].merge(clusters[old_root], weight)
                    else:
                        clusters[new_root].merge(clusters[old_root], weight)

                    # 标记变化
                    changed = True

        # 更新聚类连接关系
        if changed:
            clusters = update_cluster_connections(clusters, parent)

        iteration += 1

    # 构建最终结果
    final_clusters = defaultdict(set)
    for i in range(n):
        root = find_root(parent, i)
        final_clusters[root].add(idx_to_node[i])

    # 计算聚类统计信息
    cluster_stats = []
    for cluster_nodes in final_clusters.values():
        cluster_stats.append({
            'size': len(cluster_nodes),
            'nodes': sorted(cluster_nodes)
        })

    # 按聚类大小排序
    cluster_stats.sort(key=lambda x: x['size'], reverse=True)

    return [stat['nodes'] for stat in cluster_stats]


def partition_sublists(sublists, threshold):
    """
    将子列表划分为大集合和小集合

    参数:
    sublists: 列表的列表，每个子列表包含若干元素

    返回:
    large_sets: 大集合的子列表列表
    small_sets: 小集合的子列表列表
    """

    threshold = int(threshold)

    # 计算每个子列表的元素数量
    sublist_sizes = [(i, len(sublist)) for i, sublist in enumerate(sublists)]

    # 按元素数量从大到小排序
    sublist_sizes.sort(key=lambda x: x[1], reverse=True)

    total_elements = 0
    selected_indices = set()

    # 选择尽可能少的子列表，使元素总数超过阈值
    for idx, size in sublist_sizes:
        if total_elements >= threshold:
            break
        total_elements += size
        selected_indices.add(idx)

    # 分离大集合和小集合
    large_sets = [sublists[i] for i in selected_indices]
    small_sets = [sublists[i] for i in range(len(sublists)) if i not in selected_indices]

    return large_sets, small_sets


