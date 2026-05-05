import numpy as np


def lasso_obj(x, A, b, mu):
    return 0.5 * np.sum((A @ x - b) ** 2) + mu * np.linalg.norm(x, 1)


def lasso_subgradient(x, A, b, mu):
    # 返回 g = A.T(Ax - b) + lam * sign(x)
    return A.T @ (A @ x - b) + mu * np.sign(x)


def L(x, delta):
    # 向量化实现
    return np.sum(
        np.where(np.abs(x) < delta, x**2 / (2 * delta), np.abs(x) - delta / 2)
    )


def L_gradient(x, delta):
    grad = np.where(np.abs(x) > delta, np.sign(x), x / delta)
    return grad


def smooth_lasso_obj(x, A, b, mu, delta):
    return 0.5 * np.sum((A @ x - b) ** 2) + mu * L(x, delta)


def smooth_lasso_gradient(x, A, b, mu, delta):
    return A.T @ (A @ x - b) + mu * L_gradient(x, delta)


def generate_synthetic_data(
    n_samples=100, n_features=200, n_relevant=10, noise_std=0.05, seed=42
):
    """
    生成用于 Lasso 问题的合成数据
    模型: b = Ax + noise，其中 x 是稀疏的

    参数:
    - n_samples: 样本数量 (m)
    - n_features: 特征维度 (n)
    - n_relevant: 真正起作用的特征数量 (x 中非 0 项的个数)
    - noise_std: 观测噪声的标准差
    - seed: 随机种子，确保结果可重复

    返回:
    - A: 特征矩阵 (n_samples, n_features)
    - b: 观测向量 (n_samples,)
    - x_true: 真实的稀疏解向量 (n_features,)
    """
    np.random.seed(seed)

    # 1. 生成特征矩阵 A (通常从标准正态分布中采样)
    A = np.random.randn(n_samples, n_features)

    # 2. 生成真实的稀疏向量 x_true
    x_true = np.zeros(n_features)
    # 随机选择 n_relevant 个位置赋予非零值
    relevant_indices = np.random.choice(n_features, n_relevant, replace=False)
    # 赋予服从 N(0, 1) 的随机权重
    x_true[relevant_indices] = np.random.randn(n_relevant)

    # 3. 生成观测向量 b = Ax + noise
    noise = noise_std * np.random.randn(n_samples)
    b = A @ x_true + noise

    return x_true, A, b
