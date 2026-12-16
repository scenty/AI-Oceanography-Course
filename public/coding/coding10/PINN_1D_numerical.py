import numpy as np
import matplotlib.pyplot as plt

# 定义热传导方程的初始条件和参数
l_max = 1.0  # 空间长度
t_max = 10.0  # 最大时间
lm = 100  # 空间网格点数
tm = 5000  # 时间步数
alpha = 0.01  # 热扩散系数: m²/s

# 空间和时间的离散化
dl = l_max / (lm - 1)
dt = t_max / tm
l = np.linspace(0, l_max, lm)
t = np.linspace(0, t_max, tm)

# 初始化温度场
T = np.zeros((lm, tm))

# 设置初始条件
T[:, 0] = np.sin(np.pi * l / l_max)  # 修正初始条件

# 使用显式差分法求解热传导方程
for n in range(0, tm - 1):
    # 应用边界条件 (Dirichlet边界条件，两端温度为0)
    T[0, n+1] = 0
    T[-1, n+1] = 0
    
    #矢量化
    T[1:-1, n+1] = T[1:-1, n] + dt*alpha/dl**2 * (T[:-2, n] - 2 * T[1:-1, n] + T[2:, n])
        
    #非矢量化
    for i in range(1, lm - 1):
        T[i, n + 1] = T[i, n] + alpha * dt / dl**2 * (T[i + 1, n] - 2 * T[i, n] + T[i - 1, n])

# 可视化结果
plt.figure(figsize=(12, 6))

# 绘制热图
plt.subplot(1, 2, 1)
plt.pcolormesh(t, l, T, shading='auto', cmap='hot')
plt.colorbar(label='Temperature')
plt.xlabel('Time')
plt.ylabel('Position')
plt.title('Temperature Distribution')

# 绘制几个时间点的温度分布
plt.subplot(1, 2, 2)
time_indices = [0, tm//4, tm//2, 3*tm//4, tm-1]
for ti in time_indices:
    plt.plot(l, T[:, ti], label=f't={t[ti]:.2f}')
plt.xlabel('Position')
plt.ylabel('Temperature')
plt.title('Temperature at Different Times')
plt.legend()

plt.tight_layout()
plt.show()