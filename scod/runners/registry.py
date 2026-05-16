# -*- coding: utf-8 -*-
"""
方法注册表: 用一个 dict 维护所有可用方法的元信息。

新增方法只需要:
    @register
    class MyMethod(MethodRunner):
        name = 'MyMethod'
        device = 'cpu'
        param_grid = (
            ('n_neighbors', (2, 70, 1)),
            ('alpha', (0.7, 0.95, 0.01)),
            ('beta', (2, 10, 1)),
        )
        def build_clf(self, n_neighbors, alpha, beta, device):
            from ..methods import NewMethod9
            return NewMethod9(n_neighbors=n_neighbors, alpha=alpha, beta=beta, device=device)

参数定义有两种格式 (兼容 isheach.generate_parameter_combinations):
- 数值区间: (start, end, step) 元组
- 离散值集合: list / tuple
"""

from dataclasses import dataclass, field
from typing import Callable, Sequence, Tuple, Union, Any, Optional

# 参数范围: 要么是数值范围 (start, end, step), 要么是离散值列表
ParamSpec = Union[Tuple[float, float, float], Sequence[Any]]


class MethodRunner:
    """单个方法的运行配置。可以子类化覆写 build_clf, 也可以直接传 build_clf 函数。"""
    name: str = ''
    device: str = 'cpu'
    use_spawn: bool = False
    n_processes: Optional[int] = None
    param_grid: Sequence[Tuple[str, ParamSpec]] = ()

    def __init__(self, name=None, device=None, use_spawn=None, n_processes=None,
                 param_grid=None, build_clf=None):
        """所有字段都可在实例化时覆盖, 默认走类属性。"""
        if name is not None:
            self.name = name
        if device is not None:
            self.device = device
        if use_spawn is not None:
            self.use_spawn = use_spawn
        if n_processes is not None:
            self.n_processes = n_processes
        if param_grid is not None:
            self.param_grid = param_grid
        if build_clf is not None:
            # 把函数绑定到实例上 (注意: 需要支持 device + 参数 kwargs)
            self._build_clf_fn = build_clf

    def build_clf(self, device, **params):
        """子类覆写: 根据一组参数实例化分类器。device 会被自动注入。"""
        if hasattr(self, '_build_clf_fn'):
            return self._build_clf_fn(device=device, **params)
        raise NotImplementedError(f"{self.name} 没有提供 build_clf")

    def __repr__(self):
        return f"<MethodRunner name={self.name} device={self.device}>"


METHOD_REGISTRY: dict = {}


def register(runner_or_cls):
    """注册一个 MethodRunner 实例或子类。

    用法 A (子类形式, 推荐):
        @register
        class MyRunner(MethodRunner):
            name = 'My'
            ...

    用法 B (直接传实例):
        register(MethodRunner(name='Foo', ...))
    """
    if isinstance(runner_or_cls, type):
        # 当作子类: 实例化一次
        runner = runner_or_cls()
    else:
        runner = runner_or_cls
    if not runner.name:
        raise ValueError(f"runner 必须有非空 name 字段: {runner_or_cls}")
    METHOD_REGISTRY[runner.name] = runner
    return runner_or_cls


def get_runner(name: str) -> MethodRunner:
    if name not in METHOD_REGISTRY:
        raise KeyError(f"未注册的方法: {name}. 已知: {list(METHOD_REGISTRY.keys())}")
    return METHOD_REGISTRY[name]
