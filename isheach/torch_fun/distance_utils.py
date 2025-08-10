import torch
import time


def batched_minkowski_distance(x, y, p=2, chunk_size=64):
    """
    计算两个张量之间的分块Minkowski距离矩阵

    使用分块策略处理大规模数据，避免内存溢出。支持任意p范数（包括无穷范数），
    通过PyTorch内置函数优化计算效率。

    参数:
        x (Tensor): 形状为[M, D]的输入张量
        y (Tensor): 形状为[L, D]的输入张量
        p (float): Minkowski距离的范数参数
        chunk_size (int): 分块大小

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

    # 预分配结果张量
    distance_matrix = torch.empty((x_rows, y_rows),
                                  device=device,
                                  dtype=x.dtype)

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
                distance_matrix[x_start:x_end, y_start:y_end] = torch.sum(
                    torch.abs(x_block[:, None, :] - y_block[None, :, :]) ** p, dim=2) ** (1.0 / p)

    return distance_matrix


if __name__ == "__main__":
    # 创建测试数据
    x = torch.randn(5000, 256, device='cuda', dtype=torch.float64)
    y = torch.randn(3000, 256, device='cuda', dtype=torch.float64)

    # 测试欧氏距离
    print("===== 测试欧氏距离 (p=2) =====")
    start = time.time()
    euclidean_dist = batched_minkowski_distance(x, y, p=2)
    end = time.time()
    time1 = end - start

    start = time.time()
    torch_dist = torch.cdist(x, y, p=2)
    end = time.time()
    time2 = end - start

    diff = torch.abs(euclidean_dist - torch_dist)
    print(f"最大差值: {diff.max().item():.4e}")
    print(f"平均差值: {diff.mean().item():.4e}")
    print(f"batched_minkowski_distance用时: {time1:.4f}秒")
    print(f"torch.cdist用时: {time2:.4f}秒")
    print(f"加速比: {time2 / max(time1, 1e-6):.2f}x\n")

    # 测试曼哈顿距离
    print("===== 测试曼哈顿距离 (p=1) =====")
    start = time.time()
    manhattan_dist = batched_minkowski_distance(x, y, p=1)
    end = time.time()
    time1 = end - start

    start = time.time()
    torch_dist = torch.cdist(x, y, p=1)
    end = time.time()
    time2 = end - start

    diff = torch.abs(manhattan_dist - torch_dist)
    print(f"最大差值: {diff.max().item():.4e}")
    print(f"平均差值: {diff.mean().item():.4e}")
    print(f"batched_minkowski_distance用时: {time1:.4f}秒")
    print(f"torch.cdist用时: {time2:.4f}秒")
    print(f"加速比: {time2 / max(time1, 1e-6):.2f}x\n")

    # 测试切比雪夫距离
    print("===== 测试切比雪夫距离 (p=inf) =====")
    start = time.time()
    chebyshev_dist = batched_minkowski_distance(x, y, p=float('inf'))
    end = time.time()
    time1 = end - start

    start = time.time()
    torch_dist = torch.cdist(x, y, p=float('inf'))
    end = time.time()
    time2 = end - start

    diff = torch.abs(chebyshev_dist - torch_dist)
    print(f"最大差值: {diff.max().item():.4e}")
    print(f"平均差值: {diff.mean().item():.4e}")
    print(f"batched_minkowski_distance用时: {time1:.4f}秒")
    print(f"torch.cdist用时: {time2:.4f}秒")
    print(f"加速比: {time2 / max(time1, 1e-6):.2f}x")
