#### 1.3

(a) $x^k \to 0$. 对任意 $r > 1$, 有
$$
\f{\norm{x^{k+1}-0}}{\norm{x^{k}-0}^r} = \f{1}{k+1}(k!)^{r-1} \to \infty
$$
对 $r = 1$, 
$$
\f{\norm{x^{k+1}-0}}{\norm{x^{k}-0}} = \f{1}{k+1} \to 0
$$
则该点列是Q-超线性收敛的.

(b) 当 $k$ 为偶数, 则
$$
\f{\norm{x^{k+1}}}{\norm{x^k}} = \f{1}{k+1} \to 0
$$
任取 $r > 1$, 该比值总趋于无穷. 当 $k$ 为奇数, 则
$$
\f{\norm{x^{k+1}}}{\norm{x^k}} = k \qty(\f{1}{4})^{2^{k+1}-2^{k-1}} \to 0
$$
于是点列是Q-超线性收敛的.

#### 1.4

(a) $f(x^{k+1}) = (1 + 1/2^{k+1})^2 \to 1$.
$$
\f{\abs{f(x^{k+1})-1}}{\abs{f(x^k)-1}} = \f{1/2^k + 1/2^{2k+2}}{1/2^{k-1}+ 1/2^{2k}} = \f{1}{2} \f{1 + 1/2^{k+2}}{1 + 1 / 2^{k+1}} \to \f{1}{2}
$$
则 $f(x^{k+1}) $ 为Q-线性收敛.

(b) $x^{k+1}$ 不收敛. 



#### 3.3

1.模型(3.24)的目标函数为 $\min \f{1}{2}\norm{Ax - b}_2^2$, 正规方程为 $A^T A x = A^T b$, 由于 $A$ 对称且满秩, 解为
$$
x_{LS} = A^{-1}b = U \Lambda^{-1}U^T b
$$
 当 $b = (0,0,0)^T$, 则 $x_{LS} = (0,0,0)^T$.

当 $b = (10^{-4},0,0)^T$, 则 $x_{LS} = (100,0,0)^T$.

2.$\text{Tikhonov}$ 正则化: 模型(3,26)的目标函数为 $\min (\f{1}{2}\norm{Ax - b}_2^2 + \mu||x||_2^2)$, 解为
$$
x_\mu = (A^T A + 2\mu I)^{-1}A^T b \Longrightarrow x_\mu = U \text{diag}(\f{\l_i}{\l_i^2 + 2\mu})U^T b
$$
当 $b = (0,0,0)^T$, 则 $x_\mu = (0,0,0)^T$. 

当 $b = (10^{-4},0,0)^T$, 则
$$
x_\mu = \f{10^{-10}}{10^{-12}+2\mu}(1,0,0)^T
$$
代入一些$\mu$值, 得到如下表格

| **模型**                  | **b=0 时的解 ∥x** | **b=10−4 时的解 ∥x** | **放大倍数 (Sensitivity)** |
| ------------------------- | ----------------- | -------------------- | -------------------------- |
| **(3.2.4) OLS**           | $0$               | $100$                | $10^6$                     |
| **(3.2.6) $\mu=10^{-4}$** | $0$               | $\approx 10^{-6}$    | $10^{-2}$                  |
| **(3.2.6) $\mu=10^{-8}$** | $0$               | $\approx 0.01$       | $100$                      |

由于矩阵 $A$ 的条件数$\text{conv}(A) = 3 / 10^{-6} = 3 \times 10^6$ 极大, 于是解的数值不稳定. 通过加上正则项 $\mu||x||_2^2$, 提高了数值稳定性.

#### 3.7

设 $A = (a_1^T,\cdots,a_m^T)^T, b = (b_1,\cdots,b_m)^T, \epsilon = (\epsilon_1,\cdots,\epsilon_m)^T$.模型为 $b = Ax + \epsilon$

(a) 书中有提到, 相应的优化问题为 $\f{1}{2}\min \norm{b - Ax}_2^2$.

(b) 对数似然函数为
$$
l(x) = \ln \prod_{i = 1}^m p(b_i | a_i ; x) = \ln \prod_{i = 1}^m \f{1}{2a}\exp(- \frac{\abs{b_i - a_i^T x}}{a}) = -m \ln(2a) - \sum_{i = 1}^m \f{\abs{b_i - a_i^T x}}{a}
$$
则优化问题为
$$
\min \norm{b - Ax}_1
$$
(c) 似然函数为
$$
l(x) = \prod_{i = 1}^m p(b_i | a_i ; x) = \prod_{i = 1}^m U_{[-a,a]}(b_i - a_i^T x) \Rightarrow l(x) = \env{cases}{
(1/2a)^m, & \norm{Ax - b}_\infty \leq a \\
0, & \text{else}
}
$$
于是优化问题为
$$
\norm{Ax- b}_\infty \leq a
$$

#### 3.8

$p(1|a;x) = \theta(a^T x), p(-1|a;x) = 1 - p(1|a;x) = \theta(-a^T x)$. 则 $p(b|a;x) = \theta(b \cdot a^T x)$

给定独立同分布的数据对 $\qty{a_i,b_i}, i =1,\cdots,m$. 则
$$
p(b_1,\cdots,b_m | a_1,\cdots,a_m;x) = \prod_{i = 1}^m p(b_i | a_i;x) = \prod_{i = 1}^m \qty(\f{1}{2} + \f{b_i \cdot a_i^T x}{2(1 + \abs{b_i \cdot a_i^T x})})
$$
于是最大似然估计是求解如下最优化问题:
$$
\min_{ x \in \R^m} - \sum_{i = 1}^m \ln \qty(\f{1}{2} + \f{b_i \cdot a_i^T x}{2(1 + \abs{b_i \cdot a_i^T x})})
$$
令 $y_i = b_i \cdot a_i^T x$. 由于 $y_i$ 是关于 $x$ 的线性映射, 则如果 $g(y) = -\ln (\f{1}{2} + \f{y}{2(1+\abs{y})})$ 是凸函数, 则 $f(x) = \sum_{i = 1}^m g(y_i)$ 也是凸函数.

当 $y < 0$ 时, $g(y) = \ln 2 + \ln(1-y)$, 于是 $g''(y) = -\f{1}{(1-y)^2}<0$. 则 $g(y)$ 在 $(-\infty,0)$ 上严格凹. 则该优化问题是非凸优化.

#### 4.4

目标函数为最小二乘损失. 设 $g(X,y,z) = \sum_{i = 1}^m (f(a_i) - b_i)^2 $. 令 $L_i(X,y,z) = a_i^T Xa_i + y^T a_i + z-b_i$, 则 $L_i$ 为仿射函数. 于是 $L_i^2(X,y,z)$ 为凸函数. 则目标函数 $g(X,y,z) = \sum_{i = 1}^m L_i^2$ 为凸函数.

对于二次函数 $f(a) = a^T X a + y^T a + z$, 其 $\text{Hessian}$ 矩阵为 $\nabla^2 f(a) = 2X$. 则 $f$ 为凹函数当且仅当其 $\text{Hessian}$ 矩阵负定, 即 $X\in S^n_-$.

由于 $f$ 是凹函数, 而凹函数在闭凸集上的最小值一定在顶点处取得. 于是 $f$ 在 $\mathcal{B}$ 上非负等价于 $f(v_k ) \geq 0, \v v_k \in \text{vert}(\mathcal{B})$.

$f$ 在 $\mathcal{B}$ 上单调非减, 则 $\nabla f(a)= 2Xa + y \geq 0$ 对任意 $a \in \mathcal{B}$ 成立. 分量 $(2Xa + y)_i$ 为线性函数, 其最小值同样在边界取得. 于是要求
$$
\min_{l \leq a \leq u} (2X_j a + y_j) \geq 0, \quad \v j \in \qty{1,\cdots,n}
$$
这等价于
$$
2 \sum_{k = 1}^n \min (X_{jk}l_k, X_{jk}u_k)  + y_j \geq 0, \quad \v j \in \qty{1,\cdots,n}
$$
于是凸优化问题为
$$
\begin{aligned} \min_{X, y, z} \quad & \sum_{i=1}^m (a_i^T X a_i + y^T a_i + z - b_i)^2 \\ \text{subject to} \quad & X \preceq 0 \\ & f(v_k) \ge 0, \quad \forall v_k \in \text{vert}(\mathcal{B}) \\ & 2 \sum_{k=1}^n \min(X_{jk}l_k, X_{jk}u_k) + y_j \ge 0, \quad j=1, \dots, n \end{aligned}
$$


#### 4.5

目标函数是
$$
f(x) = \sum_{i = 1}^n (\abs{x_i} + (d_i x_i - a_i)^2)
$$
则只需对 $\phi_i(x_i) = \abs{x_i} + (d_i x_i - a_i)^2$ 求极小值. 当 $d_i = 0$ 时显然 $x_i^* = 0$. 当 $d_i \neq 0$, 问题等价于:
$$
\min_{x_i \in \R}\f{1}{2}(x_i - \f{a_i}{d_i})^2 + \f{1}{2d^2_i}\abs{x_i}
$$
对 $a_i / d_i$ 的符号分类讨论, 得到
$$
x_i^* = \text{sgn}\qty(\f{a_i}{d_i}) \max\qty(\abs{\f{a_i}{d_i}} - \f{1}{2d_i^2},0)
$$

#### 2.12(a)

$f(x) = \sum_{i = 1}^n x_i \ln x_i, x \in \R_+^n$. 由定义,
$$
f^*(y) = \sup_{ x\in \R_+^n} (y^T x - f(x)) = \sup_{x \in \R_+^n} (\sum_{i = 1}^n (y_i x_i - x_i \ln x_i))
$$
令 $g_i(x_i) := y_i x_i - x_i \ln x_i$. 则 $g_i'(x_i) = y_i - \ln x_i - 1$. $g_i'$ 单调递减且 $g_i'(e^{y_i - 1}) = 0$. 则
$$
\sup_{ x_i \in \R_+} g_i(x_i) = g_i(e^{y_i - 1}) = e^{y_i -1}
$$
于是
$$
f^*(y) = \sum_{i = 1}^n e^{y_i - 1}, \quad \text{dom} f^* = \R^n
$$

####  2.13(a)

对于函数 $f(x) = \|Ax - b\|_2 + \|x\|_2$，其由两个在原点处不可微的凸函数组成。求其次梯度可以分别计算两部分的次次梯度, 然后根据加法法则合并. 设 $f_1(x) = \|Ax - b\|_2$，$f_2(x) = \|x\|_2$。

对于 $f_1(x) = \norm{Ax - b}_2$. 当 $Ax - b \neq 0$, 则该点函数可微,
$$
\nabla f_1(x) = A^T \frac{Ax - b}{\|Ax - b\|_2}
$$
 当 $Ax - b = 0$, 次微分集合为
$$
\partial f_1(x) = \qty{A^T g| \norm{g}_2 \leq 1}
$$
对于 $f_2(x) = \|x\|_2$, 当 $x\neq 0$ 时该点可微, 梯度为 $\nabla f_2(x) = \f{x}{\| x\|_2}$, 当 $x = 0$ 时, 其次微分集合为 $\partial f_2(0) = \{ g \mid \|g\|_2 \le 1 \}$.

根据凸分析中的加法性质 $\partial (f_1 + f_2)(x) = \partial f_1(x) + \partial f_2(x)$，该函数在任意点 $x$ 的一个次梯度 $g \in \partial f(x)$ 可以表示为：

$$g =  \begin{cases}  A^T \frac{Ax - b}{\|Ax - b\|_2} + \frac{x}{\|x\|_2} & \text{if } Ax \neq b \text{ and } x \neq 0 \\ A^T v + \frac{x}{\|x\|_2} (\text{其中 } \|v\|_2 \le 1) & \text{if } Ax = b \text{ and } x \neq 0 \\ A^T \frac{Ax - b}{\|Ax - b\|_2} + u (\text{其中 } \|u\|_2 \le 1) & \text{if } Ax \neq b \text{ and } x = 0 \\ A^T v + u (\text{其中 } \|v\|_2 \le 1, \|u\|_2 \le 1) & \text{if } Ax = b \text{ and } x = 0 \end{cases}$$

#### 2.15
设 $f(y)$ 在点 $x$ 处的次微分集合为 $\partial f(x)$。根据 $m$-强凸性 的定义，对于任意 $x, y \in \text{dom } f$ 以及任意次梯度 $g \in \partial f(x)$，均成立：
$$
f(y) \ge f(x) + g^T(y - x) + \frac{m}{2} \|y - x\|^2
$$
为了求证原不等式，我们需要对上式右侧关于 $y$ 进行最小化。

**Step 1**

固定 $x$ 和 $g$，令右侧关于 $y$ 的二次函数为：$\phi(y) = f(x) + g^T(y - x) + \frac{m}{2} \|y - x\|^2$. 由于 $\phi(y)$ 是关于 $y$ 的强凸且可微函数，其极小值点 $y^*$ 满足 $\nabla_y \phi(y) = g + m(y - x) = 0 \implies y^* = x - \frac{1}{m}g$. 将 $y^*$ 代入 $\phi(y)$ 中，得到极小值为：

$$
\begin{aligned} \min_{y} \phi(y) &= f(x) + g^T \left( -\frac{1}{m}g \right) + \frac{m}{2} \left\| -\frac{1}{m}g \right\|^2 \\ &= f(x) - \frac{1}{m} \|g\|_2^2 + \frac{1}{2m} \|g\|_2^2 \\ &= f(x) - \frac{1}{2m} \|g\|_2^2 \end{aligned}
$$
**Step 2 **

根据强凸性定义，对所有 $y \in \textbf{dom } f$ 都有 $f(y) \ge \phi(y)$。因此：
$$
\inf_{y \in \textbf{dom } f} f(y) \ge \min_{y} \phi(y) = f(x) - \frac{1}{2m} \|g\|_2^2
$$
移项可得，对于任意 $g \in \partial f(x)$，成立：

$$
f(x) - \inf_{y \in \textbf{dom } f} f(y) \le \frac{1}{2m} \|g\|_2^2
$$
**Step 3**

上述不等式对于次微分集合 $\partial f(x)$ 中的每一个元素 $g$ 都成立。为了得到最紧的界，我们对右侧关于 $g \in \partial f(x)$ 取下确界：

$$
f(x) - \inf_{y \in \textbf{dom } f} f(y) \le \inf_{g \in \partial f(x)} \left\{ \frac{1}{2m} \|g\|_2^2 \right\} = \frac{1}{2m} \left( \inf_{g \in \partial f(x)} \|g\|_2 \right)^2
$$
根据点到集合的欧几里得距离定义, $\text{dist}(0, \partial f(x)) = \inf_{g \in \partial f(x)} \|g - 0\|_2$.

代入上式即得：

$$
f(x) - \inf_{y \in \textbf{dom } f} f(y) \le \frac{1}{2m} \text{dist}^2(0, \partial f(x))
$$

#### 5.1

$f(x) = x^T A x + 2 b^T x$.

若 $A$ 不是半正定矩阵, 则存在特征值 $\l < 0$. 设对应的特征方向为 $v$. 则 $f(tv) = t^2 \l \|v\|_2^2 + 2tb^Tv$. 令 $t \to \infty$, 则 $f(tv)\to -\infty$. 于是 $A$ 为半正定矩阵. $\nabla f(x) = 2Ax + 2b$, 则最小值点满足 $Ax^* + b = 0$. 于是要求 $b$ 在 $A$ 的列空间中.

综上, 为保证 $\min_{x \in \R^n} f(x)$ 最优解存在, 要求 $A$ 半正定且 $b\in \mathcal{R}(A)$.

#### 5.6(a)

若 $Ax = b$ 无解, 则优化问题无解. 

固定 $h$ 满足 $Ah = b$. 则 $x = z + h$, 其中 $z \in \ker A$. 于是 $c^T x = c^T z + c^T h$. 若存在 $z$ 使得 $c^T z \neq 0$, 则不妨设 $c^T z < 0$. 则 $c^T (tz) = tc^Tz \to -\infty ( t \to +\infty)$. 此时优化问题无解. 若 $c^Tz = 0, \v z \in \ker A$. 即 $c\in \mathcal{R}(A^T)$, 设 $c = A^T y$, 则 $c^T x = y^T Ah = y^Tb$. 此时每一个可行解 $x$ 都是最优解, 最优值为 $y^T b$.

#### 5.7(b)

令 $Ax - b = y$, 原问题等价于
$$
\env{aligned}{
\min & \quad \norm{y}_1 \\
\text{s.t.}&\quad Ax - y -b= 0
}
$$
引入 $\nu \in \R^m$, 则 $\text{Lagrange}$ 函数为 $L(x,y,\nu) = \norm{y}_1 + \nu^T (Ax - y -b)$. 对偶函数 $g(\nu) = \inf_{x,y}L(x,y,v)$. 我们分别求 $(A^T \nu)^T x$ 和 $\norm{y}_1 - \nu^T y$ 的下确界. 若 $g(\nu) > -\infty$, 必然有 $A^T \nu = 0$ 且 $\|\nu\|_\infty \leq 1$. 此时 $g(\nu) = -\nu^T b$. 则
$$
g(\nu) = \env{cases}{
-\nu^T b, & A^T \nu = 0, \|\nu\|_\infty \leq 1 \\
-\infty, & \text{else}
}
$$
于是对偶问题为
$$
\env{aligned}{
\max & \quad -\nu^T b \\
\text{s.t.}&\quad A^T \nu = 0 \\
&\quad \|\nu\|_\infty \leq 1
}
$$

#### 5.7(d)

引入对偶变量 $\l \geq 0$, 则
$$
L(x,\l) = x^T A x + 2b^Tx + \l(x^Tx - 1) = x^T(A+\l I)x+ 2b^Tx - \l
$$
 对偶函数 $g(\l) = \inf_{x \in \R^n}L(x,\l)$. 由于 $\nabla_x L(x,\l) = 2(A+\l I)x + 2b$, 则最小值点为 $x^* = -(A + \l I)^{-1}b$. 则
$$
g(\l) = -b^T (A+\l I)^{-1} b -\l
$$
则对偶问题为
$$
\env{aligned}{
\max & \quad -b^T(A+ \l I)^{-1}b - \l \\
\text{s.t.} & \quad \l \geq 0
}
$$

#### 5.16

$$\begin{aligned} \min_{x, \xi} & \quad \frac{1}{2} \|x\|_2^2 + \mu \sum_{i=1}^m \xi_i \\ \text{s.t.} & \quad b_i a_i^T x \ge 1 - \xi_i, \quad i=1, \dots, m \\ & \quad \xi_i \ge 0, \quad i=1, \dots, m \end{aligned}$$

引入对偶变量 $\alpha_i \ge 0$ 和 $\beta_i \ge 0$, $i = 1,\cdots,m$. 
$$
L(x, \xi, \alpha, \beta) = \frac{1}{2} \|x\|_2^2 + \mu \sum_{i=1}^m \xi_i + \sum_{i=1}^m \alpha_i (1 - \xi_i - b_i a_i^T x) - \sum_{i=1}^m \beta_i \xi_i
$$
整理得
$$
L(x, \xi, \alpha, \beta) = \frac{1}{2} \|x\|_2^2 - \left( \sum_{i=1}^m \alpha_i b_i a_i \right)^T x + \sum_{i=1}^m (\mu - \alpha_i - \beta_i) \xi_i + \sum_{i=1}^m \alpha_i = f(x) + g(\xi) + \sum_{i = 1}^m\a_i
$$
我们分别求 $f(x),g(\xi)$ 的下确界.
$$
\nabla_x f(x) = x - \sum_{i = 1}^m \a_i b_i a_i = 0 \Longrightarrow x^* = \sum_{i = 1}^m \a_i b_ia_i
$$

$$
\nabla_\xi g(\xi) = (\mu - \a_1 - \b_1,\cdots, \mu - \a_m - \b_m) = 0 \implies \beta_i = \mu - \a_i
$$

由于 $\b_i \geq 0$, 则 $0\leq \a_i\leq \mu$. 代入 $x^*$ 得到
$$
\begin{aligned} g(\alpha) &= \frac{1}{2} \left\| \sum_{i=1}^m \alpha_i b_i a_i \right\|_2^2 - \left\| \sum_{i=1}^m \alpha_i b_i a_i \right\|_2^2 + \sum_{i=1}^m \alpha_i \\ &= -\frac{1}{2} \sum_{i=1}^m \sum_{j=1}^m \alpha_i \alpha_j b_i b_j a_i^T a_j + \sum_{i=1}^m \alpha_i \end{aligned}
$$
则对偶问题为
$$
\begin{aligned} \max & \quad \sum_{i=1}^m \alpha_i - \frac{1}{2} \sum_{i=1}^m \sum_{j=1}^m \alpha_i \alpha_j b_i b_j a_i^T a_j \\ \text{s.t.} & \quad 0 \le \alpha_i \le \mu, \quad i=1, \dots, m \end{aligned}
$$
