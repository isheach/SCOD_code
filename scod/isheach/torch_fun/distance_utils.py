import torch
import time
import math
import numpy as np
import random
try:
    import pynvml
    _PYNVML_OK = True
except Exception:
    pynvml = None
    _PYNVML_OK = False


def batched_minkowski_distance(x, y, p=2, chunk_size='auto', info_show=False):
    """
    计算两个张量之间的分块Minkowski距离矩阵

    使用分块策略处理大规模数据，避免内存溢出。支持任意p范数（包括无穷范数），
    通过PyTorch内置函数优化计算效率。

    参数:
        x (Tensor): 形状为[M, D]的输入张量
        y (Tensor): 形状为[L, D]的输入张量
        p (float): Minkowski距离的范数参数
        chunk_size (int, str): 分块大小
        info_show (boolen): 是否显示一些信息，主要用于调试
    返回:
        Tensor: 形状为[M, L]的距离矩阵

    示例:
        >>> x = torch.randn(1000, 128)
        >>> y = torch.randn(500, 128)
        >>> dist = batched_minkowski_distance(x, y, p=2)
    """
    device = x.device
    x_rows = x.size(0)
    y_rows = y.size(0)
    D = x.size(1)  # 特征维度

    # 预分配结果张量
    distance_matrix = torch.empty((x_rows, y_rows), device=device, dtype=x.dtype)

    torch.cuda.empty_cache()
    # 自动计算chunk_size
    if chunk_size == 'auto':
        # 获取当前GPU的显存信息
        if device.type == 'cuda':
            # 优先用 pynvml 获取实际物理显存 (能感知到别的进程占用), 没装就退回到 torch
            if _PYNVML_OK:
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                total_memory = info.total
                allocated_memory = info.used
                pynvml.nvmlShutdown()
            else:
                total_memory = torch.cuda.get_device_properties(device).total_memory
                allocated_memory = torch.cuda.memory_allocated(device)

            max_chunk_size = cal_max_chunk(total_memory // 1024 // 1024 // 1024)

            # 计算可用显存（预留20%作为安全缓冲）
            available_memory = total_memory - allocated_memory - int(0.2 * total_memory)

            # 计算单次计算所需显存
            # 1. 输入块: x_block (chunk_size × D) 和 y_block (chunk_size × D)
            # 2. 中间结果: 差值矩阵 (chunk_size × chunk_size × D)
            # 3. 输出块: 结果矩阵 (chunk_size × chunk_size)
            element_size = x.element_size()  # 每个元素的字节大小

            initial_chunk_size = 64  # 初始假设值

            # 计算单个块所需显存
            block_memory = (2 * initial_chunk_size * D +  # 两个输入块
                            initial_chunk_size * initial_chunk_size * D +  # 差值矩阵
                            initial_chunk_size * initial_chunk_size) * element_size  # 结果矩阵

            # 计算最大可能的chunk_size
            if available_memory > block_memory:
                # 解二次方程: (D + 1) * chunk_size^2 + 2*D*chunk_size - available_memory/element_size = 0
                a = D + 1
                b = 2 * D
                c = -available_memory / element_size

                # 计算正根
                chunk_size = int((-b + math.sqrt(b * b - 4 * a * c)) / (2 * a))//64*64

                # 限制batch_size的范围
                chunk_size = min(chunk_size, max_chunk_size)  # 最大1024
                chunk_size = max(chunk_size, 1)  # 最小1
            else:
                # 如果可用显存不足，使用保守值
                chunk_size = 64
        else:
            chunk_size = 64

    if info_show:
        print(f"计算过程中使用的chunk_size为 {chunk_size}.")

    # 分块处理y轴
    for y_start in range(0, y_rows, chunk_size):
        y_end = min(y_start + chunk_size, y_rows)
        y_block = y[y_start:y_end]

        # 分块处理x轴
        for x_start in range(0, x_rows, chunk_size):
            x_end = min(x_start + chunk_size, x_rows)
            x_block = x[x_start:x_end]

            # 计算结果并填充结果矩阵
            if p == float('inf'):
                # 使用PyTorch优化函数计算距离，主要是为了计算切比雪夫距离（p=inf）
                distance_matrix[x_start:x_end, y_start:y_end] = torch.cdist(x_block, y_block, p=p)
            else:
                # 使用公式计算更快
                distance_matrix[x_start:x_end, y_start:y_end] = torch.cdist(x_block, y_block, p)

    # 在函数末尾添加清空缓存的代码
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return distance_matrix


def row_wise_distance_topk(x, y, k=10, p=2, largest=True, chunk_size='auto', info_show=False):
    """
    按行处理计算距离矩阵并返回每行的Top-K元素

    参数:
        x (Tensor): 形状为[M, D]的输入张量
        y (Tensor): 形状为[L, D]的输入张量
        k (int): 每行返回的Top-K元素数量
        p (float): Minkowski距离的范数参数
        largest (bool): 如果为True，返回最大的K个元素；否则返回最小的K个元素
        chunk_size (int, str): 分块大小
        info_show (boolen): 是否显示一些信息，主要用于调试
    返回:
        values (Tensor): 形状为[M, k]的Top-K值矩阵
        indices (Tensor): 形状为[M, k]的Top-K索引矩阵
    """
    device = x.device
    M, D = x.shape
    L = y.shape[0]

    # 预分配结果张量
    topk_values = torch.empty((M, k), device=device, dtype=x.dtype)
    topk_indices = torch.zeros((M, k), device=device, dtype=torch.long)

    torch.cuda.empty_cache()

    # 计算每次处理的行数
    if chunk_size == 'auto':
        if device.type == 'cuda':
            if _PYNVML_OK:
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                total_memory = info.total
                allocated_memory = info.used
                pynvml.nvmlShutdown()
            else:
                total_memory = torch.cuda.get_device_properties(device).total_memory
                allocated_memory = torch.cuda.memory_allocated(device)

            max_chunk_size = cal_max_chunk(total_memory//1024//1024//1024)

            # 计算可用显存（预留20%作为安全缓冲）
            available_memory = total_memory - allocated_memory - int(0.2 * total_memory)

            # 计算单次计算所需显存
            element_size = x.element_size()  # 每个元素的字节大小

            # 计算单行处理所需显存
            # 1. 输入: x_batch (batch_size × D) 和 y (L × D)
            # 2. 输出: 距离矩阵 (batch_size × L)
            # 3. Top-K中间结果: (batch_size × k) × 2 (值和索引)

            # 对于单行:
            #   x_row: 1 * D * element_size
            #   y: L * D * element_size (已加载)
            #   距离矩阵: 1 * L * element_size
            #   topk_values: 1 * k * element_size
            #   topk_indices: 1 * k * 8 (long类型)

            single_row_memory = (
                    D * element_size +  # x_row
                    L * element_size +  # 距离矩阵
                    k * element_size +  # topk_values
                    k * 8  # topk_indices
            )

            # 计算最大可能的batch_size
            chunk_size = max(1, int(available_memory / single_row_memory))//64*64

            # 限制batch_size的范围
            chunk_size = min(chunk_size, max_chunk_size)  # 最大1024
            chunk_size = max(chunk_size, 1)  # 最小1
        else:
            chunk_size = 64
    else:
        chunk_size = 64

    if info_show:
        print(f"本次计算一次性计算 {chunk_size} 行。")

    # 按批次处理
    for i in range(0, M, chunk_size):
        end_idx = min(i + chunk_size, M)
        x_batch = x[i:end_idx]

        # 计算当前批次与y的距离
        if p == float('inf'):
            # 切比雪夫距离
            dist_batch = torch.cdist(x_batch, y, p=float('inf'))
        else:
            # 其他p范数距离
            dist_batch = torch.cdist(x_batch, y, p=p)

        # 计算当前批次的Top-K
        topk_values[i:end_idx], topk_indices[i:end_idx] = torch.topk(dist_batch, k=min(k, L), dim=1, largest=largest)

        # 清理中间变量以节省内存
        del x_batch, dist_batch
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return topk_values, topk_indices


def cal_max_chunk(cuda_memory):
    temp = 1024/6*int(cuda_memory)//1024*1024
    if temp < 1024:
        return 1024
    else:
        return int(temp)


if __name__ == "__main__":
    seed = 42
    # 设置PyTorch随机种子
    torch.manual_seed(seed)

    # 创建测试数据
    x = torch.randn(10000, 256, device='cuda', dtype=torch.float64)
    y = torch.randn(10000, 256, device='cuda', dtype=torch.float64)

    # # 测试欧氏距离
    # print("===== 测试欧氏距离 (p=2) =====")
    # torch.cuda.empty_cache()
    # start = time.time()
    # euclidean_dist = batched_minkowski_distance(x, y, p=2, chunk_size=512)
    # end = time.time()
    # time1 = end - start
    # euclidean_dist = euclidean_dist.to('cpu')
    #
    # torch.cuda.empty_cache()
    # start = time.time()
    # # torch_dist = euclidean_dist
    # torch_dist = torch.cdist(x, y, p=2)
    # end = time.time()
    # time2 = end - start
    #
    # diff = torch.abs(euclidean_dist - torch_dist.to('cpu'))
    # print(f"最大差值: {diff.max().item():.4e}")
    # print(f"平均差值: {diff.mean().item():.4e}")
    # print(f"batched_minkowski_distance用时: {time1:.4f}秒")
    # print(f"torch.cdist用时: {time2:.4f}秒")
    # print(f"加速比: {time2 / max(time1, 1e-6):.2f}x\n")
    # del diff, euclidean_dist, torch_dist
    #
    # # 测试曼哈顿距离
    # print("===== 测试曼哈顿距离 (p=1) =====")
    # torch.cuda.empty_cache()
    # start = time.time()
    # manhattan_dist = batched_minkowski_distance(x, y, p=1)
    # end = time.time()
    # time1 = end - start
    # manhattan_dist = manhattan_dist.to('cpu')
    #
    # torch.cuda.empty_cache()
    # start = time.time()
    # torch_dist = torch.cdist(x, y, p=1)
    # end = time.time()
    # time2 = end - start
    #
    # diff = torch.abs(manhattan_dist - torch_dist.to('cpu'))
    # print(f"最大差值: {diff.max().item():.4e}")
    # print(f"平均差值: {diff.mean().item():.4e}")
    # print(f"batched_minkowski_distance用时: {time1:.4f}秒")
    # print(f"torch.cdist用时: {time2:.4f}秒")
    # print(f"加速比: {time2 / max(time1, 1e-6):.2f}x\n")
    # del diff, manhattan_dist, torch_dist
    #
    # # 测试切比雪夫距离
    # print("===== 测试切比雪夫距离 (p=inf) =====")
    # torch.cuda.empty_cache()
    # start = time.time()
    # chebyshev_dist = batched_minkowski_distance(x, y, p=float('inf'))
    # end = time.time()
    # time1 = end - start
    # chebyshev_dist = chebyshev_dist.to('cpu')
    #
    # torch.cuda.empty_cache()
    # start = time.time()
    # torch_dist = torch.cdist(x, y, p=float('inf'))
    # end = time.time()
    # time2 = end - start
    #
    # diff = torch.abs(chebyshev_dist - torch_dist.to('cpu'))
    # print(f"最大差值: {diff.max().item():.4e}")
    # print(f"平均差值: {diff.mean().item():.4e}")
    # print(f"batched_minkowski_distance用时: {time1:.4f}秒")
    # print(f"torch.cdist用时: {time2:.4f}秒")
    # print(f"加速比: {time2 / max(time1, 1e-6):.2f}x")

    # # 测试欧氏距离
    # print("===== 比较不同chunk_size下欧氏距离 (p=2) 的时间=====")
    # torch.cuda.empty_cache()
    # start = time.time()
    # batched_minkowski_distance(x, y, p=2)
    # end = time.time()
    # print(end - start)
    #
    #
    # torch.cuda.empty_cache()
    # start = time.time()
    # batched_minkowski_distance(x, y, p=2, chunk_size=512)
    # end = time.time()
    # print(end - start)
    #
    #
    # torch.cuda.empty_cache()
    # start = time.time()
    # batched_minkowski_distance(x, y, p=2, chunk_size=256)
    # end = time.time()
    # print(end - start)
    #
    #
    # torch.cuda.empty_cache()
    # start = time.time()
    # batched_minkowski_distance(x, y, p=2, chunk_size=128)
    # end = time.time()
    # print(end - start)

    # 测试欧氏距离topk
    # print("===== 比较不同chunk_size下欧氏距离 (p=2) 的时间=====")
    # torch.cuda.empty_cache()
    # start = time.time()
    # row_wise_distance_topk(x, y, k=50, p=2)
    # end = time.time()
    # print(end - start)
    #
    # torch.cuda.empty_cache()
    # start = time.time()
    # row_wise_distance_topk(x, y, k=50, p=2, chunk_size=512)
    # end = time.time()
    # print(end - start)
    #
    # torch.cuda.empty_cache()
    # start = time.time()
    # row_wise_distance_topk(x, y, k=50, p=2, chunk_size=256)
    # end = time.time()
    # print(end - start)
    #
    #
    # torch.cuda.empty_cache()
    # start = time.time()
    # row_wise_distance_topk(x, y, k=50, p=2, chunk_size=128)
    # end = time.time()
    # print(end - start)

    # 验证两种计算方法的结果是否一样，一样说明方法正确
    print("===== 比较两种方法的计算结果是否一致，以及计算时间=====")
    torch.cuda.empty_cache()
    start = time.time()
    result = batched_minkowski_distance(x, y, p=2, info_show=True)
    values, indexs = torch.topk(result, k=50, largest=False)
    end = time.time()
    values = values.to('cpu')
    indexs = indexs.to('cpu')
    del result
    print(end - start)

    torch.cuda.empty_cache()
    start = time.time()
    result_values, result_indexs = row_wise_distance_topk(x, y, k=50, p=2, largest=False, info_show=True)
    end = time.time()
    result_values = result_values.to('cpu')
    result_indexs = result_indexs.to('cpu')
    print(end - start)

    torch.cuda.empty_cache()
    relative_error = torch.abs(result_values - values) / (torch.abs(values) + 1e-15)
    print(f"最大相对误差: {relative_error.max().item():.4e}")
    print(f"平均相对误差: {relative_error.mean().item():.4e}")
    print(torch.sum(torch.abs(result_indexs - indexs)))



