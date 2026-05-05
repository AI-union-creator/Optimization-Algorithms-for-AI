# 优化算法大作业：罚函数法与增广拉格朗日法求解基追踪问题

## 目录结构

```
homework_package/
├── README.md                 # 本文件
├── 实验报告.md                # 实验报告
├── figures                   #实验结果图
├── src/                      # 算法代码
│   └── bp_algorithms.py      # 核心算法实现
└── experiments/              # 实验代码
    └── run_experiments.py    # 数值实验脚本
```

## 文件说明

### 1. optimization_homework.md
实验报告文档，包含：
- 问题描述
- 算法原理
- 数值实验结果
- 结论与讨论

### 2. src/bp_algorithms.py
核心算法实现：
- `soft_threshold()`: 软阈值算子
- `PenaltyMethod`: 罚函数法求解器类
- `ALMMethod`: 增广拉格朗日法求解器类
- `generate_problem()`: 测试问题生成

### 3. experiments/run_experiments.py
数值实验脚本，包含：
- 参数敏感性实验
- 方法比较实验
- 收敛过程分析

## 运行方法

### 运行算法测试
```bash
cd homework_package
python src/bp_algorithms.py
```

### 运行完整实验
```bash
cd homework_package
python experiments/run_experiments.py
```

## 依赖

- Python 3.x
- NumPy

安装依赖：
```bash
pip install numpy
```

## 算法简介

### 罚函数法 (Penalty Method)

将约束优化问题转化为无约束问题：
$$
P(x; \mu) = \|x\|_1 + \frac{\mu}{2}\|Ax - b\|^2
$$

### 增广拉格朗日法 (ALM)

构造增广拉格朗日函数：
$$
L(x, \lambda; \mu) = \|x\|_1 + \lambda^T(Ax - b) + \frac{\mu}{2}\|Ax - b\|^2
$$
迭代更新：
1. $x_{k+1} = \arg\min_x L(x, \lambda_k; \mu)$
2. $\lambda_{k+1} = \lambda_k + \mu(Ax_{k+1} - b)$

## 实验结果

| 方法 | 恢复误差 | 稀疏度 | 约束违反 |
|------|----------|--------|----------|
| 罚函数法 | 0.860 | 5/10 | 2.18 |
| ALM | 0.003 | 10/10 | 0.006 |

结论：ALM在恢复精度和稀疏结构方面显著优于罚函数法。
