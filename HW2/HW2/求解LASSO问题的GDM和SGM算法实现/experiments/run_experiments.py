import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# 确保导入路径正确
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 从 src 模块导入
from src.lasso import (
    generate_synthetic_data,
    lasso_obj,
    smooth_lasso_obj,
    lasso_subgradient,
    smooth_lasso_gradient,
)
from src.gradient_descent import gdm_optimizer
from src.subgradient_descent import sdm_optimizer

# 创建保存文件夹
os.makedirs("figures", exist_ok=True)

# --- 1. 数据准备 ---
# 生成符合 f(x) = ||Ax - b|| + mu||x||_1 形式的数据
# 注意：生成的 A 对应特征矩阵，b 对应响应变量
x_true, A, b = generate_synthetic_data(n_samples=100, n_features=200, n_relevant=10)

max_iter = 1000
delta_fixed = 0.1  # Huber 光滑化阈值固定

# --- 2. GDM 实验：变动 mu ---
# 目标：观察不同正则化强度对收敛的影响
print("Running GDM experiments (varying mu)...")
mu_list = [1e-3, 1e-2, 1e-1]
gdm_results = {}

for mu in mu_list:
    # 按照 (x, A, b, mu, delta) 的顺序封装
    # 注意：gdm_optimizer 内部会迭代调用这些函数
    loss_fn = lambda x: smooth_lasso_obj(x, A, b, mu, delta_fixed)
    grad_fn = lambda x: smooth_lasso_gradient(x, A, b, mu, delta_fixed)

    # 假设 gdm_optimizer 接收 (loss_fn, grad_fn, x0, max_iter)
    x0 = np.zeros(A.shape[1])
    _, history = gdm_optimizer(loss_fn, grad_fn, x0, max_iter)
    gdm_results[f"$\mu={mu}$"] = history

# --- 3. SDM 实验：变动步长策略 ---
# 目标：对比固定步长与消失步长
print("Running SDM experiments (varying steps)...")
mu_sdm = 0.1  # SDM 实验中固定正则化参数
sdm_results = {}

# 按照 (x, A, b, mu) 的顺序封装次梯度和原始目标函数
subgrad_fn = lambda x: lasso_subgradient(x, A, b, mu_sdm)
loss_fn_pure = lambda x: lasso_obj(x, A, b, mu_sdm)

# 策略 A: 固定步长
alpha_fixed = [0.0005] * max_iter
_, hist_fixed = sdm_optimizer(
    loss_fn_pure, subgrad_fn, x0=np.zeros(A.shape[1]), steps=alpha_fixed
)
sdm_results["Fixed Step (0.0005)"] = hist_fixed

# 策略 B: 消失步长 alpha_k = 0.002 / sqrt(k)
alpha_dim = [0.002 / np.sqrt(k) if k > 0 else 0.002 for k in range(max_iter)]
_, hist_dim = sdm_optimizer(
    loss_fn_pure, subgrad_fn, x0=np.zeros(A.shape[1]), steps=alpha_dim
)
sdm_results["Diminishing Step ($0.002/\sqrt{k}$)"] = hist_dim


# --- 4. 绘图逻辑 ---
def plot_experiment(results, title, filename):
    plt.figure(figsize=(10, 6))
    for label, hist in results.items():
        # 计算相对误差 (f(xk) - f*) / f*
        # 以序列中的最小值作为最优值的近似
        f_star = min(hist)
        rel_error = (np.array(hist) - f_star) / (f_star + 1e-12)
        plt.semilogy(rel_error, label=label)

    plt.title(title)
    plt.xlabel("Iteration Step (k)")
    plt.ylabel("Relative Error $(f(x^k) - f^*) / f^*$")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.savefig(f"figures/{filename}")


# 执行绘图
plot_experiment(gdm_results, "GDM Convergence: Effect of $\mu$", "gdm_mu.png")
plot_experiment(sdm_results, "SDM Convergence: Step Size Strategies", "sdm_steps.png")
