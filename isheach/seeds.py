import random
import os
import numpy as np
import torch


def set_random_seeds(seed: int = 42, deterministic: bool = False) -> None:
    """
    设置全局随机数种子以确保实验可复现性。

    固定Python、NumPy、PyTorch（CPU和GPU）的随机种子，并可选地启用确定性模式。

    重要提示：应在程序开始时尽早调用此函数，特别是在导入任何可能使用随机数的库之前。

    参数:
        seed (int): 随机数种子值，默认为42
        deterministic (bool): 是否启用PyTorch的确定性模式，默认为True。
                              注意：启用确定性模式可能会降低性能，但确保完全可复现性。

    返回:
        None

    示例:
        >>> set_random_seeds(42)
        >>> set_random_seeds(2023, deterministic=True)
    """
    # 设置Python内置随机模块
    random.seed(seed)

    # 设置环境变量（需要在导入其他库之前设置）
    os.environ['PYTHONHASHSEED'] = str(seed)

    # 设置NumPy随机种子
    np.random.seed(seed)

    # 设置PyTorch随机种子
    torch.manual_seed(seed)

    # 设置CUDA随机种子（如果有GPU）
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 对于多GPU情况

        # 启用确定性模式（确保完全可复现性）
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    # 设置PyTorch的额外种子（针对多线程操作）
    torch.Generator().manual_seed(seed)

    # 记录设置（可选，便于调试）
    print(f"Random seeds set to {seed} with deterministic={deterministic}")


def _test_set_random_seeds():
    """测试随机种子设置功能"""
    original_state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state()
    }

    # 测试确定性
    set_random_seeds(42)
    state1 = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state()
    }

    set_random_seeds(42)
    state2 = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state()
    }

    # 恢复原始状态
    random.setstate(original_state['python'])
    np.random.set_state(original_state['numpy'])
    torch.set_rng_state(original_state['torch'])

    # 验证状态一致性 - 分别比较各部分
    # 1. 比较Python随机状态
    assert state1['python'] == state2['python'], "Python random states differ"

    # 2. 比较NumPy随机状态
    np_state1 = state1['numpy']
    np_state2 = state2['numpy']
    # 检查元组长度相同
    assert len(np_state1) == len(np_state2), "NumPy state tuple length mismatch"
    # 逐个元素比较
    for i in range(len(np_state1)):
        if isinstance(np_state1[i], np.ndarray):
            assert np.array_equal(np_state1[i], np_state2[i]), f"NumPy state array at index {i} differs"
        else:
            assert np_state1[i] == np_state2[i], f"NumPy state element at index {i} differs"

    # 3. 比较PyTorch随机状态
    assert torch.equal(state1['torch'], state2['torch']), "Torch random states differ"

    print("✅ set_random_seeds test passed")


# 当直接运行此脚本时执行测试
if __name__ == "__main__":
    _test_set_random_seeds()
