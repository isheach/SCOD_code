import torch
import time


def symmetric_min(matrix: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    """
    对对称矩阵执行原地最小值操作：M[i,j] = min(M[i,j], M[j,i])

    使用分块策略处理大规模矩阵，避免内存溢出，特别适合GPU上的大矩阵操作。

    参数:
        matrix (Tensor): 输入矩阵，形状为 [n, n]
        block_size (int): 分块大小，用于控制内存使用

    返回:
        Tensor: 处理后的对称矩阵

    示例:
        >>> mat = torch.tensor([[1.0, 5.0], [3.0, 2.0]])
        >>> symmetric_min(mat)
        tensor([[1., 3.],
                [3., 2.]])
    """
    # 验证输入
    if matrix.dim() != 2:
        raise ValueError(f"输入矩阵必须是2维的，但得到的是 {matrix.dim()} 维")

    n = matrix.size(0)
    if matrix.size(1) != n:
        raise ValueError(f"输入矩阵必须是方阵，但得到的是 [{n}x{matrix.size(1)}]")

    if block_size <= 0:
        raise ValueError(f"分块大小必须为正整数，但得到 {block_size}")

    # 创建结果副本
    result = matrix.clone()

    with torch.no_grad():  # 禁用梯度计算
        # 仅处理上三角部分（包括对角线）
        for i in range(0, n, block_size):
            i_end = min(i + block_size, n)

            for j in range(i, n, block_size):  # j从i开始，只处理上三角
                j_end = min(j + block_size, n)

                # 获取当前块及其转置块
                block_ij = result[i:i_end, j:j_end]
                block_ji = result[j:j_end, i:i_end].t()  # 转置

                # 计算元素级最小值
                min_block = torch.min(block_ij, block_ji)

                # 更新当前块
                result[i:i_end, j:j_end] = min_block

                # 如果不是对角线块，更新对称块
                if i != j:
                    result[j:j_end, i:i_end] = min_block.t()

    return result


def _test():
    """主函数：验证对称最小值操作"""
    # 测试1: 小矩阵验证
    print("===== 测试1: 小矩阵验证 =====")
    small_mat = torch.tensor([[1.0, 5.0],
                              [3.0, 2.0]])

    # 直接方法
    direct_result = torch.min(small_mat, small_mat.t())

    # 分块方法
    block_result = symmetric_min(small_mat, block_size=1)

    print("原始矩阵:")
    print(small_mat)
    print("\n直接方法结果:")
    print(direct_result)
    print("\n分块方法结果:")
    print(block_result)

    # 验证一致性
    assert torch.allclose(direct_result, block_result), "小矩阵测试失败"
    print("\n✅ 小矩阵测试通过")

    # 测试2: 大矩阵性能测试
    print("\n===== 测试2: 大矩阵性能测试 =====")
    n = 5000  # 矩阵大小
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"在 {device.upper()} 上测试 {n}x{n} 矩阵")

    # 生成随机对称矩阵
    torch.manual_seed(42)
    if device == 'cuda':
        torch.cuda.manual_seed(42)

    # 创建随机矩阵并使其对称
    mat = torch.rand(n, n, device=device)
    sym_mat = (mat + mat.t()) / 2

    # 直接方法 (仅用于验证，内存消耗大)
    start = time.time()
    direct_result = torch.min(sym_mat, sym_mat.t())
    direct_time = time.time() - start
    print(f"直接方法用时: {direct_time:.4f}秒")

    # 分块方法
    start = time.time()
    block_result = symmetric_min(sym_mat, block_size=1024)
    block_time = time.time() - start
    print(f"分块方法用时: {block_time:.4f}秒")

    # 验证一致性
    assert torch.allclose(direct_result, block_result, atol=1e-6), "大矩阵结果不一致"
    print(f"\n✅ 大矩阵测试通过 (加速比: {direct_time / max(block_time, 1e-6):.2f}x)")

    # 测试3: 非对称矩阵处理
    print("\n===== 测试3: 非对称矩阵处理 =====")
    non_sym_mat = torch.tensor([[1.0, 5.0],
                                [2.0, 3.0]])

    print("原始矩阵:")
    print(non_sym_mat)

    result = symmetric_min(non_sym_mat)
    print("\n处理后矩阵:")
    print(result)

    # 验证结果
    expected = torch.min(non_sym_mat, non_sym_mat.t())
    assert torch.allclose(result, expected), "非对称矩阵测试失败"
    print("\n✅ 非对称矩阵测试通过")


if __name__ == "__main__":
    _test()
