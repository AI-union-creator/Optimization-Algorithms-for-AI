import numpy as np


def gdm_optimizer(loss_fn, grad_func, x0, max_iter, initial_lr=0.001, decay_rate=0.001):
    """
    梯度下降法优化器

    参数:
    - loss_fn: 损失函数，用于记录历史
    - grad_func: 梯度函数
    - x0: 初始点
    - max_iter: 最大迭代次数
    - initial_lr: 初始学习率
    - decay_rate: 学习率衰减率

    返回:
    - x: 优化结果
    - history: 损失函数历史值列表
    """
    x = x0
    history = []

    for k in range(1, max_iter + 1):
        g = grad_func(x)
        # 逆时间衰减学习率
        alpha = initial_lr / (1 + decay_rate * k)
        x = x - alpha * g
        history.append(loss_fn(x))

    return x, history
