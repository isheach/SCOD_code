import time
import numpy as np
import pandas as pd
import os
import torch
import matplotlib.pyplot as plt
import isheach
import warnings
import copy


# 邻居类方法的父类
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


class NewMethod6(NeighborsBase):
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
        self.cal_dis = torch.cdist if self.metric == "minkowski" and self.p == 2 else (
            isheach.torch_fun.distance_utils.batched_minkowski_distance)
        self.method_value = None
        self.cluster_belong = None
        self.device = device
        self.x = None
        self.n_directions = None
        self.cluster_par_list = None
        self.cluster_num_list = None
        self.flag = 1
        self.sign_index = None
        self.cluster_dis_list = None

    @torch.no_grad()
    def fit(self, x, y=None):
        """

        :param x:  输入数据，其中每一行为一组数据，输入格式为n*m,n为数据数量，m为特征维数
        :param y: 占位，保持api一致
        :return: 1*n的矩阵，-1表示为异常点，1表示为内点
        """
        # 获取计算相邻点的数量
        start = time.perf_counter()
        n_samples = len(x)
        if self.n_neighbors > n_samples:
            warnings.warn(
                "n_neighbors (%s) is greater than the "
                "total number of samples (%s). n_neighbors "
                "will be set to (n_samples - 1) for estimation."
                % (self.n_neighbors, n_samples)
            )
        self.n_neighbors = max(1, min(self.n_neighbors, n_samples - 1))

        # 将数据存储于对应的device上
        self.x = x.to(self.device)

        # 计算两两点之间的距离
        self.n_directions = self.cal_dis(self.x, self.x, self.p)

        # 数据准备
        # print("1已分配显存:", torch.cuda.memory_allocated())
        self.cluster_par_list = torch.zeros((n_samples, 2), device=self.device)
        # print("2已分配显存:", torch.cuda.memory_allocated())
        self.cluster_num_list = torch.ones(n_samples, dtype=torch.int, device=self.device)
        self.flag = 1
        # print("3已分配显存:", torch.cuda.memory_allocated())
        self.cluster_belong = torch.eye(n_samples, dtype=torch.int, device='cpu')

        # print("4已分配显存:", torch.cuda.memory_allocated())
        self.sign_index = torch.arange(n_samples, device='cpu')
        # print("5已分配显存:", torch.cuda.memory_allocated())
        self.cluster_dis_list = torch.zeros((n_samples, n_samples), device='cpu')

        # print("6已分配显存:", torch.cuda.memory_allocated())

        allow_num = 30000

        while self.flag and self.cluster_belong.size(0) > 1:
            if self.n_directions.size(0) > allow_num and self.n_directions.is_cuda:
                cpu_cuda = 1
                self.cluster_dis_list = self.cluster_dis_list.to('cpu')
                self.cluster_belong = self.cluster_belong.to('cpu')
                self.sign_index = self.sign_index.to('cpu')
                self.n_directions = self.n_directions.to('cpu')
            elif self.n_directions.size(0) > allow_num:
                cpu_cuda = 1
            elif self.n_directions.is_cpu:
                cpu_cuda = 0
                self.cluster_dis_list = self.cluster_dis_list.to('cuda')
                self.cluster_belong = self.cluster_belong.to('cuda')
                self.sign_index = self.sign_index.to('cuda')
                self.n_directions = self.n_directions.to('cuda')
            else:
                cpu_cuda = 0

            self.flag = 0
            # 两两匹配，要求最近的集合是彼此，则加入集合
            if cpu_cuda:
                self.n_directions = self.n_directions.to('cuda')

            nearest_neighbors = torch.topk(self.n_directions, k=2, dim=1, largest=False)[1][:, 1]
            reciprocal_mask = torch.arange(len(nearest_neighbors), device=self.device) == nearest_neighbors[
                nearest_neighbors]
            valid_pairs = torch.stack([torch.where(reciprocal_mask)[0], nearest_neighbors[reciprocal_mask]], dim=1)
            match_set = {tuple(sorted(pair)) for pair in valid_pairs.tolist()}

            # 如果集合不为空
            if match_set:
                x_indices, y_indices = zip(*match_set)
                x_indices, y_indices = torch.tensor(x_indices).to(self.device), torch.tensor(y_indices).to(self.device)
                x_means, x_stds, x_sizes = self.cluster_par_list[x_indices, 0], self.cluster_par_list[x_indices, 1], \
                    self.cluster_num_list[x_indices]
                y_means, y_stds, y_sizes = self.cluster_par_list[y_indices, 0], self.cluster_par_list[y_indices, 1], \
                    self.cluster_num_list[y_indices]
                pair_distances = self.n_directions[x_indices, y_indices]

                condition_a = x_sizes <= self.n_neighbors
                condition_b = (x_means + self.beta * x_stds >= pair_distances) & (y_sizes == 1)
                condition_c = (y_means >= x_means - self.beta * x_stds) & (y_means <= x_means + self.beta * x_stds)
                condition_d = x_sizes + y_sizes <= self.alpha * n_samples

                cond_x = condition_a | condition_b | condition_c & condition_d

                condition_a = y_sizes <= self.n_neighbors
                condition_b = (y_means + self.beta * y_stds >= pair_distances) & (x_sizes == 1)
                condition_c = (x_means >= y_means - self.beta * y_stds) & (x_means <= y_means + self.beta * y_stds)

                cond_y = condition_a | condition_b | condition_c

                valid_merge_mask = (cond_x & cond_y)
                valid_merge_pairs = torch.stack((x_indices[valid_merge_mask], y_indices[valid_merge_mask]), dim=1)

                # print("已分配显存:", torch.cuda.memory_allocated())
                if cpu_cuda:
                    self.n_directions = self.n_directions.to('cpu')
                # print("已分配显存:", torch.cuda.memory_allocated())

                # 清除不使用的参数，腾出空间
                del x_indices, y_indices, x_means, x_stds, x_sizes, y_means, y_stds, y_sizes, pair_distances, cond_x, cond_y, valid_merge_mask, match_set, valid_pairs, nearest_neighbors, reciprocal_mask, condition_a, condition_b, condition_c, condition_d
                # print("已分配显存:", torch.cuda.memory_allocated())

                if valid_merge_pairs.size(0) > 0:
                    merge_x = valid_merge_pairs[:, 0]
                    merge_y = valid_merge_pairs[:, 1]
                    self.cluster_num_list[merge_x] += self.cluster_num_list[merge_y]
                    if cpu_cuda:
                        self.cluster_belong = self.cluster_belong.to('cuda')
                    self.cluster_belong[merge_x] += self.cluster_belong[merge_y]
                    if cpu_cuda:
                        self.cluster_belong = self.cluster_belong.to('cpu')

                    # print("已分配显存:", torch.cuda.memory_allocated())
                    if cpu_cuda:
                        self.cluster_dis_list = self.cluster_dis_list.to('cuda')
                    # print("已分配显存:", torch.cuda.memory_allocated())
                    result = torch.empty_like(self.cluster_dis_list[merge_x], device=self.device)
                    for i in range(0, self.cluster_dis_list[merge_x].size(0), 32):
                        # 处理当前块
                        end = min(i + self.cluster_dis_list[merge_x].size(0), 32)

                        # 获取当前块的数据
                        chunk_x = self.cluster_dis_list[merge_x][i:end]
                        chunk_y = self.cluster_dis_list[merge_y][i:end]

                        # 对x块降序排序
                        sorted_x = torch.sort(chunk_x, descending=True, dim=1).values

                        # 对y块升序排序
                        sorted_y = torch.sort(chunk_y, descending=False, dim=1).values

                        # 相加并排序
                        summed = sorted_x + sorted_y
                        sorted_sum = torch.sort(summed, descending=True, dim=1).values

                        # 存储结果
                        result[i:end] = sorted_sum
                    # 将最终结果赋回原变量
                    self.cluster_dis_list[merge_x] = result
                    # self.cluster_dis_list[merge_x] = torch.sort(torch.sort(self.cluster_dis_list[merge_x], descending=True, dim=1).values+torch.sort(self.cluster_dis_list[merge_y], descending=False, dim=1).values, dim=1, descending=True).values

                    if cpu_cuda:
                        self.n_directions = self.n_directions.to('cuda')
                    self.cluster_dis_list[merge_x, -1] = self.n_directions[merge_x, merge_y]
                    if cpu_cuda:
                        self.n_directions = self.n_directions.to('cpu')
                        self.cluster_dis_list = self.cluster_dis_list.to('cpu')

                    # 批量计算有效数据掩码
                    if cpu_cuda:
                        self.cluster_dis_list = self.cluster_dis_list.to('cuda')
                    valid_data_mask = self.cluster_dis_list[merge_x] > 0
                    valid_data = self.cluster_dis_list[merge_x] * valid_data_mask.float()
                    if cpu_cuda:
                        self.cluster_dis_list = self.cluster_dis_list.to('cpu')
                    # print("5已分配显存:", torch.cuda.memory_allocated())

                    # 计算均值
                    sum_valid = valid_data.sum(dim=1)
                    count_valid = valid_data_mask.sum(dim=1).float()
                    means = sum_valid / count_valid.clamp(min=1)  # 避免除零
                    self.cluster_par_list[merge_x, 0] = torch.where(self.cluster_num_list[merge_x] > 1, means, 0.0)

                    # 计算标准差（有偏）
                    squared_diff = (valid_data - means.unsqueeze(1)) ** 2
                    variances = (squared_diff * valid_data_mask.float()).sum(dim=1) / count_valid.clamp(min=1)
                    stds = torch.sqrt(variances)
                    self.cluster_par_list[merge_x, 1] = torch.where(self.cluster_num_list[merge_x] > 2, stds, 0.0)

                    del valid_data_mask, valid_data, sum_valid, count_valid, means, squared_diff, variances, stds
                    # print("4已分配显存:", torch.cuda.memory_allocated())

                    if cpu_cuda:
                        self.n_directions = self.n_directions.to('cuda')
                    x_rows = self.n_directions[merge_x]
                    y_rows = self.n_directions[merge_y]
                    min_rows = torch.min(x_rows, y_rows)
                    self.n_directions[merge_x] = min_rows
                    del merge_x, x_rows, y_rows, min_rows

                    # self.n_directions = torch.min(self.n_directions, self.n_directions.T)
                    # print("3已分配显存:", torch.cuda.memory_allocated())
                    self.n_directions = isheach.torch_fun.symmetric_min(self.n_directions, 64)

                    if cpu_cuda:
                        self.sign_index = self.sign_index.to('cuda')
                    sign = ~torch.isin(self.sign_index, merge_y)
                    self.sign_index = self.sign_index[:self.sign_index.size(0) - merge_y.size(0)]
                    if cpu_cuda:
                        self.sign_index = self.sign_index.to('cpu')
                    self.n_directions = self.n_directions[sign, :]
                    self.n_directions = self.n_directions[:, sign]
                    if cpu_cuda:
                        self.n_directions = self.n_directions.to('cpu')
                        self.cluster_belong = self.cluster_belong.to('cuda')
                    self.cluster_belong = self.cluster_belong[sign]
                    if cpu_cuda:
                        self.cluster_belong = self.cluster_belong.to('cpu')
                        self.cluster_dis_list = self.cluster_dis_list.to('cuda')
                    self.cluster_dis_list = self.cluster_dis_list[sign]
                    if cpu_cuda:
                        self.cluster_dis_list = self.cluster_dis_list.to('cpu')
                    self.cluster_num_list = self.cluster_num_list[sign]
                    self.cluster_par_list = self.cluster_par_list[sign]
                    self.flag = 1

                    del sign, merge_y

        self.method_value = torch.zeros(n_samples, device=self.device)
        cluster_sort = torch.sort(self.cluster_num_list)
        temp_count = 0
        small_clusters_mask = torch.zeros(self.cluster_num_list.size(0), dtype=torch.int, device=self.device)
        for i in range(self.cluster_num_list.size(0)):
            temp_count += cluster_sort[0][i]
            if temp_count <= n_samples * (1 - self.alpha):
                small_clusters_mask[cluster_sort[1][i]] = 1
            else:
                break

        self.n_directions = self.cal_dis(self.x, self.x, self.p)

        if cpu_cuda:
            self.cluster_belong = self.cluster_belong.to('cuda')
        if self.cluster_belong.size(0) > 0:
            small_clusters_mask = (self.cluster_num_list < self.n_neighbors) | (small_clusters_mask == 1)
            if torch.all(small_clusters_mask):
                small_clusters_mask[torch.argmax(self.cluster_num_list)] = False
            small_cluster_data = torch.any(self.cluster_belong[small_clusters_mask], dim=0)
            big_cluster_data = torch.logical_not(small_cluster_data)
            self.method_value[small_cluster_data] = \
                torch.min(self.n_directions[small_cluster_data][:, big_cluster_data], dim=1)[0]
            self.method_value[big_cluster_data] = \
                torch.topk(self.n_directions[big_cluster_data][:, big_cluster_data], dim=1, k=2, largest=False)[0][:, 1]

        cls_value = torch.zeros(n_samples, device=self.device)

        cls_value[torch.topk(self.method_value, k=round(n_samples * self.contamination))[1]] = 1
        end = time.perf_counter()
        self.time_cost = end - start
        return cls_value.to('cpu')

    def get_cluster(self):
        return self.cluster_belong.to('cpu')

    # 获取method分数
    def get_score(self):
        return self.method_value.to('cpu')
