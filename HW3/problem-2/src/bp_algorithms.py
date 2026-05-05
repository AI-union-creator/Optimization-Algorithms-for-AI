
import numpy as np
import time


def l1_norm(x):
    """计算L1范数: ||x||_1 = \sum |x_i|"""
    return np.linalg.norm(x, 1)


def generate_problem(m, n, k, seed=42):
    """
    生成基追踪测试问题

    参数:
        m: 测量数
        n: 未知变量数
        k: 稀疏度
        seed: 随机种子

    返回:
        A: 测量矩阵 (m × n)
        b: 观测向量 (m,)
        x_true: 真实稀疏信号 (n,)
    """
    np.random.seed(seed)

    x_true = np.zeros(n)
    indices = np.random.permutation(n)[:k]
    x_true[indices] = np.random.randn(k)

    A = np.random.randn(m, n) / np.sqrt(m)
    b = A @ x_true

    return A, b, x_true


def bb_step_length(x_old, x_new, grad_old, grad_new):
    """
    计算BB步长

    参数:
        x_old: 上一次迭代点
        x_new: 当前迭代点
        grad_old: 上一次梯度
        grad_new: 当前梯度

    返回:
        alpha: BB步长
    """
    s = x_new - x_old
    y = grad_new - grad_old

    sy = np.dot(s, y)
    yy = np.dot(y, y)

    if yy > 1e-10:
        alpha = sy / yy
    else:
        alpha = 1.0

    # 限制步长范围
    alpha = np.clip(alpha, 1e-6, 1e6)

    return alpha


class PenaltyMethod:
    """
    罚函数法求解器

    求解: min ||x||_1 + (\frac{\mu}{2})||Ax - b||^2

    - 使用梯度下降法
    - $\mu$ 从 10 开始，$\gamma = 0.1$
    """

    def __init__(self, mu_init=10.0, gamma=0.1, max_iter=500, tol=1e-6):
        """
        初始化

        参数:
            mu_init: 初始惩罚参数
            gamma: 乘数因子
            max_iter: 最大迭代次数
            tol: 收敛容差
        """
        self.mu = mu_init
        self.gamma = gamma
        self.max_iter = max_iter
        self.tol = tol
        self.x = None
        self.history = {
            "iter": [],
            "objective": [],
            "constraint": [],
            "time": [],
            "mu": [],
        }

    def solve(self, A, b):
        """
        求解BP问题

        参数:
            A: 测量矩阵
            b: 观测向量

        返回:
            x: 稀疏解向量
        """
        m, n = A.shape
        self.x = np.zeros(n)
        mu = self.mu

        start_time = time.time()

        # 初始步长
        L = np.linalg.norm(A, ord=2) ** 2
        alpha = 1.0 / L

        for k in range(self.max_iter):
            # 计算梯度（只对约束部分求导）
            r = A @ self.x - b
            grad = mu * (A.T @ r)

            # 更新（使用次梯度下降）
            self.x = self.x - alpha * grad

            # 软阈值处理（L1范数的影响）
            # 注意：这里不是ISTA，而是在梯度下降后处理L1范数
            threshold = alpha * mu
            self.x = np.sign(self.x) * np.maximum(np.abs(self.x) - threshold, 0)

            # 计算指标
            constraint_violation = np.linalg.norm(r)
            objective = l1_norm(self.x) + (mu / 2) * (constraint_violation**2)

            # 记录历史
            self.history["iter"].append(k + 1)
            self.history["objective"].append(objective)
            self.history["constraint"].append(constraint_violation)
            self.history["mu"].append(mu)
            self.history["time"].append(time.time() - start_time)

            # 检查收敛
            if constraint_violation < self.tol and k > 0:
                break

            # 更新惩罚参数（每隔几次迭代）
            if (k + 1) % 10 == 0:
                mu = min(mu * self.gamma, 1e6)

        return self.x

    def get_result(self):
        """获取求解结果"""
        return {
            "x": self.x,
            "objective": self.history["objective"][-1]
            if self.history["objective"]
            else None,
            "constraint": self.history["constraint"][-1]
            if self.history["constraint"]
            else None,
            "iterations": len(self.history["iter"]),
        }


class ALMMethod:
    """
    增广拉格朗日法求解器

    求解: min ||x||_1 s.t. Ax = b

    增广拉格朗日函数:
    $$
    L_\sigma(x, \lambda) = ||x||_1 + \lambda^T(Ax - b) + \frac{\sigma}{2}||Ax - b||^2
    $$

    迭代更新:
    1. $x^{k+1} = \arg\min_x L_\sigma(x, \lambda^k)$
    2. $\lambda^{k+1} = \lambda^k + \sigma(Ax^{k+1} - b)$

    
    - 使用近似点梯度法作为求解器
    - 设置求解精度 $\eta_k = 10^{-k}$
    - 使用BB步长作为线搜索初始步长
    """

    def __init__(self, sigma=1.0, max_iter=100, tol=1e-6):
        """
        初始化

        参数:
            sigma: 固定罚因子
            max_iter: 最大迭代次数
            tol: 收敛容差
        """
        self.sigma = sigma
        self.max_iter = max_iter
        self.tol = tol
        self.x = None
        self.lam = None
        self.history = {
            "iter": [],
            "objective": [],
            "primal_residual": [],
            "dual_residual": [],
            "time": [],
            "distance": [],
            "lambda_norm": [],
        }
        self.x_true = None  # 存储真实解用于计算距离

    def solve(self, A, b, x_true=None):
        """
        求解BP问题

        使用近似点梯度法求解子问题
        设置求解精度 $\eta_k = 10^{-k}$，使用BB步长

        参数:
            A: 测量矩阵
            b: 观测向量
            x_true: 真实解（可选，用于计算距离）
        """
        self.x_true = x_true
        m, n = A.shape
        self.x = np.zeros(n)
        self.lam = np.zeros(m)

        L = np.linalg.norm(A, ord=2) ** 2
        alpha = 1.0 / L

        start_time = time.time()

        for k in range(self.max_iter):
            # 步骤1: 求解子问题
            # 子问题: min ||x||_1 + (\frac{\sigma}{2})||Ax - b_tilde||^2
            # 其中 b_tilde = b - \frac{\lambda}{\sigma}
            b_tilde = b - self.lam / self.sigma

            # 设置子问题求解精度
            eta = 10 ** (-k)

            # 使用近似点梯度法求解子问题
            x_inner_old = self.x.copy()
            grad_inner_old = self.sigma * (A.T @ (A @ self.x - b_tilde))

            for inner in range(50):  # 内迭代
                x_inner_new = self.x.copy()
                grad_inner_new = self.sigma * (A.T @ (A @ x_inner_new - b_tilde))

                # 计算BB步长（如果是第一次内迭代，使用固定步长）
                if inner == 0:
                    alpha_inner = alpha
                else:
                    alpha_inner = bb_step_length(
                        x_inner_old, x_inner_new, grad_inner_old, grad_inner_new
                    )

                # 近似点梯度更新
                x_inner_old = self.x.copy()
                grad_inner_old = self.sigma * (A.T @ (A @ self.x - b_tilde))

                # 梯度下降
                descent = self.x - alpha_inner * grad_inner_old

                # 软阈值（L1范数的proximal operator）
                self.x = np.sign(descent) * np.maximum(
                    np.abs(descent) - alpha_inner * self.sigma, 0
                )

                # 检查收敛
                r = A @ self.x - b_tilde
                grad_norm = np.linalg.norm(self.sigma * (A.T @ r))

                if grad_norm < eta or inner >= 10:
                    break

            # 步骤2: 更新乘子
            r_primal = A @ self.x - b
            lam_old = self.lam.copy()
            self.lam = self.lam + self.sigma * r_primal

            # 计算指标
            primal_residual = np.linalg.norm(r_primal)
            dual_residual = np.linalg.norm(self.lam - lam_old)
            objective = l1_norm(self.x)

            # 计算当前点到最优点的距离
            if x_true is not None:
                distance = np.linalg.norm(self.x - x_true)
            else:
                distance = 0.0

            # 记录历史
            self.history["iter"].append(k + 1)
            self.history["objective"].append(objective)
            self.history["primal_residual"].append(primal_residual)
            self.history["dual_residual"].append(dual_residual)
            self.history["time"].append(time.time() - start_time)
            self.history["distance"].append(distance)
            self.history["lambda_norm"].append(np.linalg.norm(self.lam))

            # 检查收敛
            if primal_residual < self.tol and dual_residual < self.tol:
                break

        return self.x

    def get_result(self):
        """获取求解结果"""
        return {
            "x": self.x,
            "objective": self.history["objective"][-1]
            if self.history["objective"]
            else None,
            "primal_residual": self.history["primal_residual"][-1]
            if self.history["primal_residual"]
            else None,
            "iterations": len(self.history["iter"]),
        }


if __name__ == "__main__":
    print("=" * 60)
    print("基追踪问题求解算法（严格遵循改进指引）")
    print("=" * 60)

    m, n, k = 50, 200, 10
    A, b, x_true = generate_problem(m, n, k)

    print("\n测试问题: m={}, n={}, k={}".format(m, n, k))
    print("真实信号: ||x*||_1 = {:.4f}".format(l1_norm(x_true)))

    # 测试罚函数法
    print("\n罚函数法:")
    solver = PenaltyMethod(mu_init=10.0, gamma=0.1)
    x = solver.solve(A, b)
    result = solver.get_result()
    print("  迭代次数: {}".format(result["iterations"]))
    print(
        "  恢复误差: {:.6f}".format(np.linalg.norm(x - x_true) / np.linalg.norm(x_true))
    )
    print("  最终 μ: {:.6f}".format(solver.history["mu"][-1]))

    # 测试ALM
    print("\n增广拉格朗日法:")
    solver = ALMMethod(sigma=1.0)
    x = solver.solve(A, b, x_true=x_true)
    result = solver.get_result()
    print("  迭代次数: {}".format(result["iterations"]))
    print(
        "  恢复误差: {:.6f}".format(np.linalg.norm(x - x_true) / np.linalg.norm(x_true))
    )

    print("\n测试完成！")
