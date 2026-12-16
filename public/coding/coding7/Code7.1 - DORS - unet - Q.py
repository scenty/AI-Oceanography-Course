# -*- coding: utf-8 -*-
"""
Created on Mon Nov 27 08:28:00 2023

@author: Scenty
"""
from scipy.io import loadmat
import torch
import numpy as np
from matplotlib.pyplot import *
import torch.nn as nn
import torch.functional as F
  
# 生成数据集的函数
def get_data():
    nc = loadmat(r"Data\Argo_data2005-2018 2000 new.mat")
    print(nc.keys())
    #This is a dictionary, i.e.,
    #lon0=data['lon0']
    #lat0=data['lat0']
    #sst0=data['sst0']
    #ssh0=data['ssh0']
    #data['ssw0']
    #data['time0']
    Y = nc['argo'][:][:,np.newaxis]
    Y = np.swapaxes(Y, 3,0)/1e21
    
    lon= nc['lon'][:,:,0].transpose()
    lat= nc['lat'][:,:,0].transpose()
    x0 = nc['ssh'][:][:,np.newaxis]
    x1 = nc['sst'][:][:,np.newaxis]
    
    mask = np.isnan(x0).astype(float)
    X = np.concatenate((x0,x1,mask),axis=1)
    
    Y = np.swapaxes(Y,0,3)
    
    X[np.isnan(X)]=0
    Y[np.isnan(Y)]=0
    return X,Y

class SimpleUNet(nn.Module):
    def __init__(self):
        super(SimpleUNet, self).__init__()
        self.L1 = nn.Sequential( 
            nn.Conv2d(2, 1, 1),  # 2->1 channel
            nn.ReLU(), 
            )
        
        # 输出层
        self.L2 = nn.Conv2d(2, 1, 1)  # 2->1 channel
        self.L4 = nn.ConvTranspose2d(8, 4, 2, stride=2)  # 上采样，8->4 channels
         # 池化层
        self.pool = nn.MaxPool2d(2)
        
    def forward(self, x):

        return output

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x_all, y_all = get_data()
x_all = torch.from_numpy(x_all).to(torch.float).to(device)
y_all = torch.from_numpy(y_all).to(torch.float).to(device)
X_train, Y_train = x_all[24:],y_all[24:]
X_test, Y_test = x_all[:24],y_all[:24]
#%%
# Instantiate the network and define loss and optimizer
net = SimpleUNet().to(device)
#Q: 完成Unet代码

J = nn.MSELoss(reduction='sum').to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=0.002)
#
mm,tt=[],[]
#start_time=time.time()    # 记录训练结束时间
# Train the network
for m in range(500):
    net.train()         # 训练状态
    yhat = net(X_train).to(device)
    loss = J(yhat, Y_train)
    #graph_cal = make_dot(loss) 
    #graph_cal.render(filename = 'Unet', view = False, format = 'png')    
    optimizer.zero_grad() #清空所有参数的梯度值
    loss.backward()       #计算梯度
    optimizer.step()      #更新参数
    print(m)
    mm.append(loss.item())
    
    net.eval()
    yval = net(X_test).to(device)
    loss_test = J(yval, Y_test)
    tt.append(loss_test.item())
    
    
    if m%10 == 0:
        pcolor(yhat[10,0].cpu().detach().numpy(),vmin=-.2, vmax=1);colorbar()
        show()
        
        semilogy(mm)
        semilogy(tt)
        show()
    
    
    # if m % 1000 == 0:
    #     net.eval()   # 验证/测试状态
    #     yhat_all = net(x_all)
    #     clf()
    #     scatter(x_all, y_all)
    #     plot(x_all, yhat_all.detach())
    #     pause(0.01)

torch.save(net.state_dict(),'UNet_Q.pth')
pcolor(y_all[0,0].detach().cpu(),vmin=0,vmax=1);colorbar()
