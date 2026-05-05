import numpy as np


def sdm_optimizer(loss_fn, grad_func, x0, steps, max_iter=None):
    """
    次梯度下降法优化器

    参数:
    - loss_fn: 损失函数，用于记录历史
    - grad_func: 次梯度函数
    - x0: 初始点
    - steps: 步长序列，如果max_iter为None，则使用len(steps)作为迭代次数
    - max_iter: 最大迭代次数（可选，默认为steps的长度）

    返回:
    - x: 优化结果
    - history: 损失函数历史值列表
    """
    x = x0
    history = []

    if max_iter is None:
        max_iter = len(steps)

    # 确保steps长度足够
    if len(steps) < max_iter:
        raise ValueError(f"steps length ({len(steps)}) < max_iter ({max_iter})")

    for k in range(1, max_iter + 1):
        g = grad_func(x)
        alpha = steps[k - 1]  
        x = x - alpha * g
        history.append(loss_fn(x))

    return x, history
