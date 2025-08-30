import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt

# 定义函数和基函数
f = lambda x: np.exp(x)
phi = [lambda x: 1, lambda x: x, lambda x: x**2]

# 计算 Gram 矩阵 G 和 右侧向量 b
G = np.zeros((3, 3))
b = np.zeros(3)
for i in range(3):
    for j in range(3):
        G[i, j], _ = quad(lambda x: phi[i](x) * phi[j](x), 0, 1)
    b[i], _ = quad(lambda x: f(x) * phi[i](x), 0, 1)

# 解正规方程
a = np.linalg.solve(G, b)

# 构造逼近函数
f_hat = lambda x: a[0] + a[1]*x + a[2]*x**2

# 作图
x_vals = np.linspace(0, 1, 200)
plt.plot(x_vals, f(x_vals), label='f(x) = exp(x)', color='blue')
plt.plot(x_vals, f_hat(x_vals), label='Best quadratic approx', color='orange')
plt.plot(x_vals, f(x_vals) - f_hat(x_vals), label='Error f(x) - f̂(x)', color='red', linestyle='--')
plt.legend()
plt.title("Best Approximation of $f(x) = e^x$ by Quadratic Polynomial")
plt.grid(True)
plt.show()

