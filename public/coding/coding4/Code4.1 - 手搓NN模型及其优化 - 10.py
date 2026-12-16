# -*- coding: utf-8 -*-
"""
Created on Sun Sep 24 14:13:39 2023

@author: Scenty
"""
import numpy as np
import time
import netCDF4 as nc
from matplotlib.pyplot import *

# 生成数据集的函数
def get_data():
    #read dataset 1
    Dataset=nc.Dataset(r'../Data/ERA5_bulk_wave.nc')
    swh=Dataset['swh'][:]
    lon=Dataset['longitude'][:]
    lat=Dataset['latitude'][:]
    Dataset.close()
    gswh=np.ma.mean(swh,axis=(1,2)).filled(np.nan)
    year=np.arange(1940+1/24,2026+5/24,1/12)
    map_aspect = 1/np.cos(np.deg2rad(np.mean(lat)))
    #read dataset 2
    Dataset=nc.Dataset(r'../Data/ERA5_bulk_wind.nc')
    u10=Dataset['u10'][:]
    v10=Dataset['v10'][:]
    ws=np.sqrt(u10**2+v10**2)
    ws=ws[:,::2,::2]
    ws=np.ma.masked_where(np.ma.getmaskarray(swh), ws)
    Dataset.close()
    gws=np.ma.mean(ws,axis=(1,2)).filled(np.nan)
    
    #Hint: 到这一步，将数据准备完毕
    x=(gws-np.mean(gws))/4
    y=gswh-np.mean(gswh)
    # mapminmax：将 y 线性映射到 [0, 1]
    mn, mx = y.min(), y.max()
    y = (y - mn) / (mx - mn)
    plot(x,y,'b.')
    title('dSWH vs dWS')
    ylabel('dSWH (mapminmax 0–1)')
    xlabel('dWS (m s^-1)')
    show()

    return x,y


# Q1: 完善 Sigmoid 激活函数
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Q2: 完善 ReLU 激活函数
def ReLU(x):
    return np.maximum(0, x)

x = np.arange(-1,1,.01)
w = 100
b = -50
plot(x,sigmoid(x * w + b))

# 生成数据集
x_all, y_all = get_data()

# 分配数据集
X, Y = x_all[100:],y_all[100:]  # 训练数据集
X_test, Y_test = x_all[:100],y_all[:100]  # 测试数据集

# 初始化神经网络参数
# 第一层（隐藏层，10 个神经元）
w1_1 = np.random.rand()
b1_1 = np.random.rand()
w1_2 = np.random.rand()
b1_2 = np.random.rand()
w1_3 = np.random.rand()
b1_3 = np.random.rand()
w1_4 = np.random.rand()
b1_4 = np.random.rand()
w1_5 = np.random.rand()
b1_5 = np.random.rand()
w1_6 = np.random.rand()
b1_6 = np.random.rand()
w1_7 = np.random.rand()
b1_7 = np.random.rand()
w1_8 = np.random.rand()
b1_8 = np.random.rand()
w1_9 = np.random.rand()
b1_9 = np.random.rand()
w1_10 = np.random.rand()
b1_10 = np.random.rand()
# 第二层（输出层）
w2_1 = np.random.rand()
w2_2 = np.random.rand()
w2_3 = np.random.rand()
w2_4 = np.random.rand()
w2_5 = np.random.rand()
w2_6 = np.random.rand()
w2_7 = np.random.rand()
w2_8 = np.random.rand()
w2_9 = np.random.rand()
w2_10 = np.random.rand()
b2_1 = np.random.rand()


#Q3: 完成前向传播代码
def forward_propagation(X):
    # 隐藏层
    z1_1 = w1_1 * X + b1_1
    g1_1 = sigmoid(z1_1)
    z1_2 = w1_2 * X + b1_2
    g1_2 = sigmoid(z1_2)
    z1_3 = w1_3 * X + b1_3
    g1_3 = sigmoid(z1_3)
    z1_4 = w1_4 * X + b1_4
    g1_4 = sigmoid(z1_4)
    z1_5 = w1_5 * X + b1_5
    g1_5 = sigmoid(z1_5)
    z1_6 = w1_6 * X + b1_6
    g1_6 = sigmoid(z1_6)
    z1_7 = w1_7 * X + b1_7
    g1_7 = sigmoid(z1_7)
    z1_8 = w1_8 * X + b1_8
    g1_8 = sigmoid(z1_8)
    z1_9 = w1_9 * X + b1_9
    g1_9 = sigmoid(z1_9)
    z1_10 = w1_10 * X + b1_10
    g1_10 = sigmoid(z1_10)
    # 输出层
    z2_1 = (w2_1 * g1_1 + w2_2 * g1_2 + w2_3 * g1_3 + w2_4 * g1_4 + w2_5 * g1_5
            + w2_6 * g1_6 + w2_7 * g1_7 + w2_8 * g1_8 + w2_9 * g1_9 + w2_10 * g1_10 + b2_1)
    yhat = sigmoid(z2_1)

    return (yhat, z2_1, g1_10, z1_10, g1_9, z1_9, g1_8, z1_8, g1_7, z1_7, g1_6, z1_6,
            g1_5, z1_5, g1_4, z1_4, g1_3, z1_3, g1_2, z1_2, g1_1, z1_1)


# 设置超参数：学习率
n = len(X)
alpha = 0.1
beta  = 0.01/n
# 设置超参数：迭代次数
epochs = 200
J_all = []
# 迭代训练模型
start_time = time.time()  # 记录训练开始时间
for m in range(epochs):
    # 遍历数据集中的每个样本
    for i in range(n):
        x = X[i]
        y = Y[i]

        # 向前传播
        (yhat, z2_1, g1_10, z1_10, g1_9, z1_9, g1_8, z1_8, g1_7, z1_7, g1_6, z1_6,
         g1_5, z1_5, g1_4, z1_4, g1_3, z1_3, g1_2, z1_2, g1_1, z1_1) = forward_propagation(x)

        # Q4，完成以下反向传播代码

        # 计算误差对各个参数的偏导数
        dJdyhat = -2 * (y - yhat)
        dyhatdz2_1 = yhat * (1 - yhat)
        dz2_1dw2_1 = g1_1
        dz2_1dw2_2 = g1_2
        dz2_1dw2_3 = g1_3
        dz2_1dw2_4 = g1_4
        dz2_1dw2_5 = g1_5
        dz2_1dw2_6 = g1_6
        dz2_1dw2_7 = g1_7
        dz2_1dw2_8 = g1_8
        dz2_1dw2_9 = g1_9
        dz2_1dw2_10 = g1_10

        dJdw2_1 = dJdyhat * dyhatdz2_1 * dz2_1dw2_1
        dJdw2_2 = dJdyhat * dyhatdz2_1 * dz2_1dw2_2
        dJdw2_3 = dJdyhat * dyhatdz2_1 * dz2_1dw2_3
        dJdw2_4 = dJdyhat * dyhatdz2_1 * dz2_1dw2_4
        dJdw2_5 = dJdyhat * dyhatdz2_1 * dz2_1dw2_5
        dJdw2_6 = dJdyhat * dyhatdz2_1 * dz2_1dw2_6
        dJdw2_7 = dJdyhat * dyhatdz2_1 * dz2_1dw2_7
        dJdw2_8 = dJdyhat * dyhatdz2_1 * dz2_1dw2_8
        dJdw2_9 = dJdyhat * dyhatdz2_1 * dz2_1dw2_9
        dJdw2_10 = dJdyhat * dyhatdz2_1 * dz2_1dw2_10

        dz2_1db2_1 = 1
        dJdb2_1 = dJdyhat * dyhatdz2_1 * dz2_1db2_1

        dz2_1dg1_1 = w2_1
        dz2_1dg1_2 = w2_2
        dz2_1dg1_3 = w2_3
        dz2_1dg1_4 = w2_4
        dz2_1dg1_5 = w2_5
        dz2_1dg1_6 = w2_6
        dz2_1dg1_7 = w2_7
        dz2_1dg1_8 = w2_8
        dz2_1dg1_9 = w2_9
        dz2_1dg1_10 = w2_10

        # 隐藏层为 sigmoid：dg/dz = g * (1 - g)
        dg1_1dz1_1 = g1_1 * (1 - g1_1)
        dg1_2dz1_2 = g1_2 * (1 - g1_2)
        dg1_3dz1_3 = g1_3 * (1 - g1_3)
        dg1_4dz1_4 = g1_4 * (1 - g1_4)
        dg1_5dz1_5 = g1_5 * (1 - g1_5)
        dg1_6dz1_6 = g1_6 * (1 - g1_6)
        dg1_7dz1_7 = g1_7 * (1 - g1_7)
        dg1_8dz1_8 = g1_8 * (1 - g1_8)
        dg1_9dz1_9 = g1_9 * (1 - g1_9)
        dg1_10dz1_10 = g1_10 * (1 - g1_10)
        dz1_1dw1_1 = x
        dz1_2dw1_2 = x
        dz1_3dw1_3 = x
        dz1_4dw1_4 = x
        dz1_5dw1_5 = x
        dz1_6dw1_6 = x
        dz1_7dw1_7 = x
        dz1_8dw1_8 = x
        dz1_9dw1_9 = x
        dz1_10dw1_10 = x

        dJdw1_1 = dJdyhat * dyhatdz2_1 * dz2_1dg1_1 * dg1_1dz1_1 * dz1_1dw1_1
        dJdw1_2 = dJdyhat * dyhatdz2_1 * dz2_1dg1_2 * dg1_2dz1_2 * dz1_2dw1_2
        dJdw1_3 = dJdyhat * dyhatdz2_1 * dz2_1dg1_3 * dg1_3dz1_3 * dz1_3dw1_3
        dJdw1_4 = dJdyhat * dyhatdz2_1 * dz2_1dg1_4 * dg1_4dz1_4 * dz1_4dw1_4
        dJdw1_5 = dJdyhat * dyhatdz2_1 * dz2_1dg1_5 * dg1_5dz1_5 * dz1_5dw1_5
        dJdw1_6 = dJdyhat * dyhatdz2_1 * dz2_1dg1_6 * dg1_6dz1_6 * dz1_6dw1_6
        dJdw1_7 = dJdyhat * dyhatdz2_1 * dz2_1dg1_7 * dg1_7dz1_7 * dz1_7dw1_7
        dJdw1_8 = dJdyhat * dyhatdz2_1 * dz2_1dg1_8 * dg1_8dz1_8 * dz1_8dw1_8
        dJdw1_9 = dJdyhat * dyhatdz2_1 * dz2_1dg1_9 * dg1_9dz1_9 * dz1_9dw1_9
        dJdw1_10 = dJdyhat * dyhatdz2_1 * dz2_1dg1_10 * dg1_10dz1_10 * dz1_10dw1_10

        dz1_1db1_1 = 1
        dJdb1_1 = dJdyhat * dyhatdz2_1 * dz2_1dg1_1 * dg1_1dz1_1 * dz1_1db1_1

        dz1_2db1_2 = 1
        dJdb1_2 = dJdyhat * dyhatdz2_1 * dz2_1dg1_2 * dg1_2dz1_2 * dz1_2db1_2

        dz1_3db1_3 = 1
        dJdb1_3 = dJdyhat * dyhatdz2_1 * dz2_1dg1_3 * dg1_3dz1_3 * dz1_3db1_3

        dz1_4db1_4 = 1
        dJdb1_4 = dJdyhat * dyhatdz2_1 * dz2_1dg1_4 * dg1_4dz1_4 * dz1_4db1_4

        dz1_5db1_5 = 1
        dJdb1_5 = dJdyhat * dyhatdz2_1 * dz2_1dg1_5 * dg1_5dz1_5 * dz1_5db1_5

        dz1_6db1_6 = 1
        dJdb1_6 = dJdyhat * dyhatdz2_1 * dz2_1dg1_6 * dg1_6dz1_6 * dz1_6db1_6

        dz1_7db1_7 = 1
        dJdb1_7 = dJdyhat * dyhatdz2_1 * dz2_1dg1_7 * dg1_7dz1_7 * dz1_7db1_7

        dz1_8db1_8 = 1
        dJdb1_8 = dJdyhat * dyhatdz2_1 * dz2_1dg1_8 * dg1_8dz1_8 * dz1_8db1_8

        dz1_9db1_9 = 1
        dJdb1_9 = dJdyhat * dyhatdz2_1 * dz2_1dg1_9 * dg1_9dz1_9 * dz1_9db1_9

        dz1_10db1_10 = 1
        dJdb1_10 = dJdyhat * dyhatdz2_1 * dz2_1dg1_10 * dg1_10dz1_10 * dz1_10db1_10

        # 更新参数
        w2_1 -= alpha * dJdw2_1
        w2_2 -= alpha * dJdw2_2
        w2_3 -= alpha * dJdw2_3
        w2_4 -= alpha * dJdw2_4
        w2_5 -= alpha * dJdw2_5
        w2_6 -= alpha * dJdw2_6
        w2_7 -= alpha * dJdw2_7
        w2_8 -= alpha * dJdw2_8
        w2_9 -= alpha * dJdw2_9
        w2_10 -= alpha * dJdw2_10
        b2_1 -= alpha * dJdb2_1

        w1_1 -= alpha * dJdw1_1
        w1_2 -= alpha * dJdw1_2
        w1_3 -= alpha * dJdw1_3
        w1_4 -= alpha * dJdw1_4
        w1_5 -= alpha * dJdw1_5
        w1_6 -= alpha * dJdw1_6
        w1_7 -= alpha * dJdw1_7
        w1_8 -= alpha * dJdw1_8
        w1_9 -= alpha * dJdw1_9
        w1_10 -= alpha * dJdw1_10
        b1_1 -= alpha * dJdb1_1
        b1_2 -= alpha * dJdb1_2
        b1_3 -= alpha * dJdb1_3
        b1_4 -= alpha * dJdb1_4
        b1_5 -= alpha * dJdb1_5
        b1_6 -= alpha * dJdb1_6
        b1_7 -= alpha * dJdb1_7
        b1_8 -= alpha * dJdb1_8
        b1_9 -= alpha * dJdb1_9
        b1_10 -= alpha * dJdb1_10

    # 动态绘制（不要在JupyterLab中运行）    
    (yhat, z2_1, g1_10, z1_10, g1_9, z1_9, g1_8, z1_8, g1_7, z1_7, g1_6, z1_6,
     g1_5, z1_5, g1_4, z1_4, g1_3, z1_3, g1_2, z1_2, g1_1, z1_1) = forward_propagation(x_all)
    J = np.mean((yhat - y_all) ** 2)
    J_all.append(J)
    if m % 10 == 0:
        (yhat, z2_1, g1_10, z1_10, g1_9, z1_9, g1_8, z1_8, g1_7, z1_7, g1_6, z1_6,
         g1_5, z1_5, g1_4, z1_4, g1_3, z1_3, g1_2, z1_2, g1_1, z1_1) = forward_propagation(X)
        clf()
        scatter(X, Y)
        plot(X, yhat, 'r-')
        pause(0.01)
# 显示训练耗时
end_time = time.time()  # 记录训练结束时间
train_time = end_time - start_time  # 计算训练耗时
print('Training time:', train_time, 'seconds')  # 输出训练耗时

# 输出训练结果
print("学习 {} 次结果 w1 = {}, b1 = {}, w2 = {}, b2 = {}".format(
    n * (m + 1),
    (w1_1, w1_2, w1_3, w1_4, w1_5, w1_6, w1_7, w1_8, w1_9, w1_10),
    (b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7, b1_8, b1_9, b1_10),
    (w2_1, w2_2, w2_3, w2_4, w2_5, w2_6, w2_7, w2_8, w2_9, w2_10),
    b2_1))

# 计算模型的预测结果并可视化

(yhat, z2_1, g1_10, z1_10, g1_9, z1_9, g1_8, z1_8, g1_7, z1_7, g1_6, z1_6,
 g1_5, z1_5, g1_4, z1_4, g1_3, z1_3, g1_2, z1_2, g1_1, z1_1) = forward_propagation(x_all)
plot(X, Y,'b.')
plot(X_test, Y_test,'r.')
plot(x_all, yhat,'k')
show()
