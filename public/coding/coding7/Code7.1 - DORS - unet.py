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
    nc = loadmat(r"../Data/Argo_data2005-2018 2000 new.mat")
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
        
        # 下采样路径 (Encoder)
        self.down1 = nn.Sequential(
            nn.Conv2d(3, 2, 3, padding=1),  # 3->2 channels
            nn.ReLU(),
            nn.Conv2d(2, 2, 3, padding=1),
            nn.ReLU()
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(2, 4, 3, padding=1),  # 2->4 channels
            nn.ReLU(),
            nn.Conv2d(4, 4, 3, padding=1),
            nn.ReLU()
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(4, 8, 3, padding=1),  # 4->8 channels
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1),
            nn.ReLU()
        )
        
        # 上采样路径 (Decoder)
        self.up3 = nn.ConvTranspose2d(8, 8, 2, stride=2)  # 8->8 channels
        self.up2 = nn.ConvTranspose2d(8, 4, 2, stride=2)  # 8->4 channels
        
        # 跳接后的处理
        self.conv_after_up2 = nn.Sequential(
            nn.Conv2d(12, 8, 3, padding=1),  # 12->4 channels (4 from up + 4 from down)
            nn.ReLU()
        )
        self.conv_after_up1 = nn.Sequential(
            nn.Conv2d(6, 4, 3, padding=1),  # 4->2 channels (2 from up + 2 from down)
            nn.ReLU()
        )
        
        # 输出层：1x1 卷积，保持空间尺寸 [B, 1, 360, 180]
        self.output = nn.Conv2d(4, 1, 1)
        
        # 池化层
        self.pool = nn.MaxPool2d(2)
        
    def forward(self, x):
        x1 = self.down1(x)                   # [B, 2, 360, 180]
        x2 = self.pool(x1)                   # [B, 2, 180, 90]
        x2 = self.down2(x2)                # [B, 4, 180, 90]
        x3 = self.pool(x2)                   # [B, 4, 90, 45]
        x3 = self.down3(x3)                # [B, 8, 90, 45]

        u3 = self.up3(x3)                    # [B, 8, 180, 90]
        u2 = torch.cat([u3, x2], dim=1)      # [B, 12, 180, 90]
        u2 = self.conv_after_up2(u2)         # [B, 8, 180, 90]
        u2 = self.up2(u2)                    # [B, 4, 360, 180]

        u1 = torch.cat([u2, x1], dim=1)      # [B, 6, 360, 180]
        u1 = self.conv_after_up1(u1)         # [B, 4, 360, 180]
        output = self.output(u1)             # [B, 1, 360, 180]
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
    mm.append(loss.item())
    
    net.eval()
    yval = net(X_test).to(device)
    loss_test = J(yval, Y_test)
    tt.append(loss_test.item())
    
    
    if m%10 == 0:
        pcolor(yhat[10,0].cpu().detach().numpy());colorbar()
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

pcolor(y_all[0,0].t().detach().cpu(),vmin=0,vmax=1);colorbar()
