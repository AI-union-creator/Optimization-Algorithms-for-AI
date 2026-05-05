"""
改进算法数值实验
生成数值结果和图表
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
import os

# 添加src目录到路径
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from bp_algorithms import generate_problem, PenaltyMethod, ALMMethod, l1_norm

# 设置字体
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def run_penalty_method_experiment():
    """罚函数法实验"""
    print("=" * 60)
    print("罚函数法实验")
    print("=" * 60)

    m, n, k = 50, 200, 10
    A, b, x_true = generate_problem(m, n, k)

    print("\n问题参数: m={}, n={}, k={}".format(m, n, k))

    solver = PenaltyMethod(mu_init=10.0, gamma=0.1, max_iter=500)
    x = solver.solve(A, b)
    result = solver.get_result()

    print("\n罚函数法结果:")
    print("  迭代次数: {}".format(result["iterations"]))
    print("  最终目标函数值: {:.6f}".format(result["objective"]))
    print("  最终约束违反: {:.6f}".format(result["constraint"]))

    # Plot 1: 函数值变化趋势
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(solver.history["iter"], solver.history["objective"], "b-", linewidth=2)
    ax.set_xlabel("迭代步数")
    ax.set_ylabel("函数值")
    ax.set_title("罚函数法：函数值变化趋势")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save
    figures_dir = os.path.join(os.path.dirname(__file__), "..", "figures")
    if not os.path.exists(figures_dir):
        os.makedirs(figures_dir)
    output_path = os.path.join(figures_dir, "penalty_objective.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print("\n图片保存: {}".format(output_path))
    plt.close()

    # Plot 2: 约束违反度变化趋势
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(solver.history["iter"], solver.history["constraint"], "r-", linewidth=2)
    ax.set_xlabel("迭代步数")
    ax.set_ylabel("约束违反度")
    ax.set_title("罚函数法：约束违反度变化趋势")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save
    output_path = os.path.join(figures_dir, "penalty_constraint.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print("图片保存: {}".format(output_path))
    plt.close()

    return solver


def run_alm_experiment():
    """ALM改进实验 - 生成两条曲线"""
    print("\n" + "=" * 60)
    print("增广拉格朗日法实验")
    print("=" * 60)

    # 基本参数
    m = 50
    n = 100  # 使用n=100以便r=0.1对应k=10, r=0.2对应k=20

    # r=0.1 (k=10)
    k1 = 10
    A1, b1, x_true1 = generate_problem(m, n, k1, seed=42)
    solver1 = ALMMethod(sigma=1.0, max_iter=100)
    x1 = solver1.solve(A1, b1, x_true=x_true1)

    # r=0.2 (k=20)
    k2 = 20
    A2, b2, x_true2 = generate_problem(m, n, k2, seed=42)
    solver2 = ALMMethod(sigma=1.0, max_iter=100)
    x2 = solver2.solve(A2, b2, x_true=x_true2)

    print("\n问题参数: m={}, n={}".format(m, n))
    print("  r=0.1: k={}".format(k1))
    print("  r=0.2: k={}".format(k2))

    # Plot 1: 约束违反度与迭代步数的关系
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(
        solver1.history["iter"],
        solver1.history["primal_residual"],
        "b-",
        linewidth=2,
        label="r=0.1",
    )
    ax.plot(
        solver2.history["iter"],
        solver2.history["primal_residual"],
        "r-",
        linewidth=2,
        label="r=0.2",
    )
    ax.set_xlabel("迭代步数")
    ax.set_ylabel("约束违反度")
    ax.set_title("增广拉格朗日法：约束违反度与迭代步数的关系")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save
    figures_dir = os.path.join(os.path.dirname(__file__), "..", "figures")
    if not os.path.exists(figures_dir):
        os.makedirs(figures_dir)
    output_path = os.path.join(figures_dir, "alm_constraint_violation.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print("\n图片保存: {}".format(output_path))
    plt.close()

    # Plot 2: 当前点到最优点距离与迭代步数的关系
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(
        solver1.history["iter"],
        solver1.history["distance"],
        "b-",
        linewidth=2,
        label="r=0.1",
    )
    ax.plot(
        solver2.history["iter"],
        solver2.history["distance"],
        "r-",
        linewidth=2,
        label="r=0.2",
    )
    ax.set_xlabel("迭代步数")
    ax.set_ylabel("距离")
    ax.set_title("增广拉格朗日法：当前点到最优点距离与迭代步数的关系")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save
    output_path = os.path.join(figures_dir, "alm_distance.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print("图片保存: {}".format(output_path))
    plt.close()

    return solver1, solver2


def main():
    """运行所有实验"""
    print("=" * 60)
    print("算法数值实验")
    print("=" * 60)

    # 1. 罚函数法改进实验
    print("\n" + "=" * 60)
    solver_p = run_penalty_method_experiment()

    # 2. ALM改进实验
    print("\n" + "=" * 60)
    solver1, solver2 = run_alm_experiment()

    print("\n" + "=" * 60)
    print("实验完成")
    print("=" * 60)
    print("\n图片保存到 figures/ 目录")
    print("  - penalty_objective.png: 罚函数法函数值变化趋势")
    print("  - penalty_constraint.png: 罚函数法约束违反度变化趋势")
    print("  - alm_constraint_violation.png: ALM约束违反度与迭代步数关系")
    print("  - alm_distance.png: ALM当前点到最优点距离与迭代步数关系")


if __name__ == "__main__":
    main()
