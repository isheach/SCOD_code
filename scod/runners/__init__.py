# -*- coding: utf-8 -*-
"""
runners: 把跑实验的并行逻辑统一封装。

这里替代了原项目中重复的 6 个入口文件:
- SCOD.py / MSCOD.py (旧的手工 chunk-runner 模式)
- SCOD_gpu.py / MSCOD_cpu.py / MSTSCOD_cpu.py / MSTSCOD_new_cpu.py (新的 TaskManager 模式)

统一抽象:
- MethodRunner 类: 描述一个方法该怎么实例化、用什么设备
- run_method(method_runner, ...): 用 TaskManager 把任务并行跑完, 直接把结果落到
  results/{method_name}.csv, 不再需要手动搬运中间文件

下游方法只需要向 METHOD_REGISTRY 注册一个 MethodRunner, 就能被 main.py 自动捡起来。
"""

from .registry import MethodRunner, METHOD_REGISTRY, register, get_runner
from .worker import run_method

# import methods_config 是必要的: 它的 import 副作用就是把所有方法注册进 METHOD_REGISTRY
from . import methods_config  # noqa: F401

__all__ = ['MethodRunner', 'METHOD_REGISTRY', 'register', 'get_runner', 'run_method']
