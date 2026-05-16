import itertools
from numbers import Number
from typing import Union, List, Tuple, Iterable, Any


def generate_parameter_combinations(*parameter_definitions: Union[Tuple[Number, Number, Number], Iterable[str], Any])\
        -> List[tuple]:
    """
    生成输入参数的所有可能组合（笛卡尔积）

    支持两种参数定义方式：
    1. 数值范围：(start, end, step) 元组/列表
    2. 离散值集合：字符串列表或元组
    3. 单个值：直接作为选项

    参数:
    parameter_definitions: 可变数量的参数定义，每个参数可以是：
        - (start, end, step) 形式的数值范围
        - 字符串列表/元组
        - 单个值（自动转换为单元素列表）

    返回:
    所有可能的参数组合列表，每个组合表示为一个元组

    异常:
    ValueError: 当数值范围参数无效时
    TypeError: 当输入类型不符合要求时
    """
    processed_parameters = []

    for param_def in parameter_definitions:
        # 处理数值范围参数 (start, end, step)
        if (isinstance(param_def, (tuple, list)) and
                len(param_def) == 3 and
                all(isinstance(x, Number) for x in param_def)):

            start, end, step = param_def

            # 验证参数有效性
            if step == 0:
                raise ValueError("步长(step)不能为零")
            if (start < end and step < 0) or (start > end and step > 0):
                raise ValueError(f"无效的步长方向: 范围({start}, {end})与步长{step}不匹配")

            # 生成数值序列
            sequence = []
            current = start

            # 添加保护机制防止无限循环
            max_iterations = 10_000
            iteration_count = 0

            while ((step > 0 and current <= end) or
                   (step < 0 and current >= end)) and iteration_count < max_iterations:
                sequence.append(round(current, 10))
                current += step
                iteration_count += 1

            if iteration_count >= max_iterations:
                raise RuntimeError(f"参数范围过大可能引起无限循环: {start}到{end}, 步长{step}")

            processed_parameters.append(sequence)

        # 处理离散值集合（字符串或其他类型）
        elif isinstance(param_def, (tuple, list)):
            # 确保是可迭代对象
            try:
                processed_parameters.append(list(param_def))
            except TypeError:
                raise TypeError(f"无法处理的参数类型: {type(param_def)}")

        # 处理单个值
        else:
            processed_parameters.append([param_def])

    # 计算所有参数的笛卡尔积
    return list(itertools.product(*processed_parameters))


if __name__ == "__main__":
    # 数值范围参数
    num_range = (1.1, 5, 1.2)

    # 字符串选项
    str_options = ["linear", "sigmoid", "relu"]

    # 混合参数
    combinations = generate_parameter_combinations(
        num_range,
        str_options,
        0.001  # 单个值参数（学习率）
    )

    # 输出结果
    for combo in combinations:
        print(combo)
