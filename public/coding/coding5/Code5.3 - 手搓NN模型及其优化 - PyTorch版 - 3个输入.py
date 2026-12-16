# -*- coding: utf-8 -*-
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import numpy as np
import netCDF4 as nc
from matplotlib.pyplot import *
import torch
import torch.nn as nn


def get_data():
    Dataset = nc.Dataset(r'../Data/ERA5_bulk_wave.nc')
    swh = Dataset['swh'][:]
    lon = Dataset['longitude'][:]
    lat = Dataset['latitude'][:]
    Dataset.close()
    gswh = np.ma.mean(swh, axis=(1, 2)).filled(np.nan)

    Dataset = nc.Dataset(r'../Data/ERA5_bulk_wind.nc')
    u10 = Dataset['u10'][:,::2,::2]
    v10 = Dataset['v10'][:,::2,::2]
    ws = np.sqrt(u10**2 + v10**2)
    u10 = np.ma.masked_where(np.ma.getmaskarray(swh), u10)
    v10 = np.ma.masked_where(np.ma.getmaskarray(swh), v10)
    ws = np.ma.masked_where(np.ma.getmaskarray(swh), ws)
    Dataset.close()
    #补充了其他输入特征
    gws = np.ma.mean(ws, axis=(1, 2)).filled(np.nan)
    gu10= np.ma.mean(u10, axis=(1, 2)).filled(np.nan)
    gv10= np.ma.mean(v10, axis=(1, 2)).filled(np.nan)
    #所有特征
    x1 = (gws - np.mean(gws))
    x2 = (gu10 - np.mean(gu10))
    x3 = (gv10 - np.mean(gv10))
    x = np.vstack( (x1,x2,x3) ).transpose()
    
    y = gswh - np.mean(gswh)
    y = y[:, None]
    mn, mx = y.min(), y.max()
    y = (y - mn) / (mx - mn)

    return x, y

#设置device
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#获取数据
x_all, y_all = get_data()
x_all_t = torch.tensor(x_all, dtype=torch.float32).to(device)
y_all_t = torch.tensor(y_all, dtype=torch.float32).to(device)

#划分数据集
X = x_all_t[100:]
Y = y_all_t[100:]
X_test = x_all_t[:100]
Y_test = y_all_t[:100]

#采用dataloader
#torch_dataset = TensorDataset(X,Y)
# 把 dataset 放入 DataLoader
#loader = DataLoader(
#    dataset=torch_dataset,      # torch TensorDataset format
#    batch_size=BATCH_SIZE,      # mini batch size
##    shuffle=True,               # 要不要打乱数据 (打乱比较好)
#    num_workers=2,              # 多线程来读数据,win = 0, Linux根据实际配置设置
#)
#train_loader = DataLoader(train_data, batch_size=batch_size, num_workers=4, shuffle=True, drop_last=True)
#val_loader   = DataLoader(val_data, batch_size=batch_size, num_workers=4, shuffle=False)
#x_batch, y_batch = next(iter(loader)) 
#print(x_batch,y_batch)

#定义模型：简便的方法,按顺序堆叠多个层
model = nn.Sequential(
    nn.Linear(3, 3),
    nn.Sigmoid(), #or ReLu
    nn.Linear(3, 1),
    nn.Sigmoid()
)

loss_fun = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

epochs = 20000

#训练模型
for epoch in range(epochs):
    model.train()
    y_pred = model(X)
    loss = loss_fun(y_pred, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    # 补充，early stopping代码
    # 即，连续100步误差无下降即停止训练

    if epoch % 100 ==0:
        model.eval()
        with torch.no_grad():
            yhat = model(X_test)
            val_loss = loss_fun(yhat,Y_test).item()
            print(f'Val Loss = {val_loss}')
        plot(Y.numpy(), y_pred.detach().numpy(),'r.')
        plot(Y_test.numpy(),yhat.numpy(),'b.')
        show()
        torch.save(model.state_dict(), 'model_weights.pth')

model.load_state_dict(torch.load('model_weights.pth', weights_only=True))
#https://docs.pytorch.ac.cn/docs/stable/notes/serialization.html#saving-and-loading-torch-nn-modules

#Q：补充误差下降图、时间序列情况