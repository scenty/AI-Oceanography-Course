# -*- coding: utf-8 -*-
"""
Created on Wed Nov 29 15:05:02 2023

@author: Scenty
"""

# -*- coding: utf-8 -*-
"""
Created on Mon Nov 27 08:28:00 2023

@author: Scenty
"""
import h5py
import torch
import numpy as np
from matplotlib.pyplot import *
import torch.nn as nn
import torch.functional as F
import scipy.io as sio


def rmse(predictions, targets):
    return np.sqrt( np.nanmean( (predictions - targets) ** 2))

# 生成数据集的函数
def get_data():
    nc = h5py.File(r"..\Data\Argo_data2005-2018 2000.mat")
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
    X = np.swapaxes(X, 3,0)
    
    X[np.isnan(X)]=0
    Y[np.isnan(Y)]=0
    return X,Y

# Define a simple neural network with one hidden layer
class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        self.down1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1), 
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, 1, 1),
            nn.ReLU())
        self.down2 = nn.Sequential(
            nn.Conv2d(16, 64, 3, 1, 1), 
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU())
        self.down3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1), 
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.ReLU())
        self.down4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1), 
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.ReLU())
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(256,256,2,2),
            nn.Conv2d(256, 128, 3, 1, 1), 
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, 1, 1), 
            nn.ReLU())
        self.up2 = nn.ConvTranspose2d(128,128,2,2)
        self.dd2 = nn.Sequential(
            nn.Conv2d(128+64, 64, 3, 1, 1), 
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1), 
            nn.ReLU())
        self.up1 = nn.ConvTranspose2d(64,32,2,2)
        self.dd1 = nn.Sequential(
            nn.Conv2d(32+16, 32, 3, 1, 1), 
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1), 
            nn.ReLU())
        self.output = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 1, 1, 1, 0),
            nn.ReLU())
        self.p = nn.MaxPool2d(2)
        
        
    def forward(self, x):
        x1 = self.down1(x) #[B, 16, 360, 180]
        x2 = self.down2(self.p(x1)) #[B, 64, 180, 90]
        x3 = self.down3(self.p(x2)) #[B, 128, 90 , 45]
        o1 = self.up2(x3)           #[B, 128, 180 , 90]
        o2 = self.up1(self.dd2(torch.cat((o1,x2),dim=1))) #o1+x2 = 128+64  channels -> [B, 64, 360, 180]
        o3 = self.output(self.dd1(torch.cat((o2,x1),dim=1))) #o2+x1 = 64+16 channels -> [B, 1, 360, 180]
        return o3

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x_all, y_all = get_data()
x_all = torch.from_numpy(x_all).to(torch.float).to(device)

net = torch.load('./UNet_1500.pth')
net.eval()
y_hat = net(x_all).detach().cpu().numpy()

v1 = y_hat.reshape(-1,1)
v0 = y_all.squeeze(1).reshape(-1,1)
v1[v0==0]=np.nan
v0[v0==0]=np.nan

import matplotlib as mpl
mpl.rcParams['agg.path.chunksize'] = 10000
plot(v0,v1,'k.')
print(rmse(v1,v0))


#sio.savemat('predict.mat', {'OHC': yhat})

