import torch
from .distance_utils import row_wise_distance_topk
import numpy as np


class UnionFind:
    """并查集数据结构，支持路径压缩和按秩合并"""

    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n
        self.components_count = n

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # 路径压缩
        return self.parent[x]

    def union(self, x, y):
        root_x = self.find(x)
        root_y = self.find(y)

        if root_x == root_y:
            return False

        # 按秩合并
        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        elif self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1

        self.components_count -= 1
        return True

    def components_count(self):
        return self.components_count


def mst_from(points, k='auto', p=2, chunk_size='auto', info=False, set_n=10000):
    """
    真正GPU加速的K近邻图MST计算

    参数:
        points: [n, d] n个d维的数据
        k: 计算最邻近的k个元素,如果是‘auto’则指定一个值
        p: 欧式距离的系数
        chunk_size: 怎么划分，进行区域计算
    返回:
        mst_edges: 最小生成树的边列表以及权重
    """
    n = points.shape[0]

    if k == 'auto':
        if n <= set_n:
            if info:
                print(f"本次计算，计算 {n} 邻近。")
            knn_distances, knn_indices = row_wise_distance_topk(points, points, k=n, p=p, largest=False,
                                                                chunk_size=chunk_size, info_show=info)
        else:
            k = max(int(np.sqrt(n)), int(set_n**0.5))
            if info:
                print(f"本次计算，计算 {k} 邻近。")
            knn_distances, knn_indices = row_wise_distance_topk(points, points, k=k + 1, p=p, largest=False,
                                                                chunk_size=chunk_size, info_show=info)
    else:
        if info:
            print(f"本次计算，计算 {k} 邻近。")
        knn_distances, knn_indices = row_wise_distance_topk(points, points, k=k+1, p=p, largest=False,
                                                            chunk_size=chunk_size, info_show=info)
    return mst_from_knn(knn_indices[:, 1:], knn_distances[:, 1:])


def mst_from_knn(knn_indices, knn_distances):
    """
    真正GPU加速的K近邻图MST计算

    参数:
        knn_indices: [n, k] 每个点的k个最近邻的索引 (GPU张量)
        knn_distances: [n, k] 每个点的k个最近邻的距离 (GPU张量)

    返回:
        mst_edges: 最小生成树的边列表以及权重
    """
    knn_n, knn_k = knn_indices.shape
    device = knn_indices.device

    # 提取所有边
    i_indices = torch.arange(knn_n, device=device).unsqueeze(1).expand(knn_n, knn_k)
    j_indices = knn_indices

    # 展平所有边
    edges_u = i_indices.flatten()
    edges_v = j_indices.flatten()
    edges_w = knn_distances.flatten()

    # 移除自环边 (i == j)
    non_self_mask = edges_u != edges_v
    edges_u = edges_u[non_self_mask]
    edges_v = edges_v[non_self_mask]
    edges_w = edges_w[non_self_mask]

    # 标准化边表示：确保(u, v)中u < v
    u = torch.min(edges_u, edges_v)
    v = torch.max(edges_u, edges_v)

    # 创建唯一的边标识符
    edge_ids = u * knn_n + v

    # 找到唯一的边并保留最小权重
    unique_edge_ids, inverse_indices = torch.unique(edge_ids, return_inverse=True)

    # 为每个唯一边找到最小权重
    min_weights = torch.zeros_like(unique_edge_ids, dtype=edges_w.dtype)
    min_weights = torch.scatter_reduce(
        min_weights, 0, inverse_indices, edges_w, reduce='amin', include_self=False
    )

    # 从唯一标识符恢复节点索引
    u_unique = unique_edge_ids // knn_n
    v_unique = unique_edge_ids % knn_n

    # 在GPU上对边按权重排序
    sorted_indices = torch.argsort(min_weights)
    edges_u_sorted = u_unique[sorted_indices]
    edges_v_sorted = v_unique[sorted_indices]
    edges_w_sorted = min_weights[sorted_indices]

    # 将排序后的边移动到CPU进行并查集操作
    edges_u_cpu = edges_u_sorted.cpu().numpy()
    edges_v_cpu = edges_v_sorted.cpu().numpy()
    edges_w_cpu = edges_w_sorted.cpu().numpy()

    # 使用并查集构建MST
    uf = UnionFind(knn_n)
    mst_edges = []

    for i in range(len(edges_u_cpu)):
        u = edges_u_cpu[i]
        v = edges_v_cpu[i]
        weight = edges_w_cpu[i]
        if uf.find(u) != uf.find(v):
            uf.union(u, v)
            mst_edges.append((u, v, weight))

        if len(mst_edges) >= knn_n - 1:
            break

    return mst_edges


