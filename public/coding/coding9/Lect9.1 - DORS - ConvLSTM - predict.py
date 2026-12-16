# -*- coding: utf-8 -*-
"""
Created on Wed Nov 29 15:05:02 2023

@author: Scenty
"""
import h5py
import torch
import numpy as np
from matplotlib.pyplot import *
import torch.nn as nn
import torch.functional as F
import scipy.io as sio
from tools import series_to_superised_out_4d
from density_plot import density_plot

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

input_win = 12
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x_all, y_all = get_data()
x_all = series_to_superised_out_4d(x_all,input_win)
y_all = y_all[input_win-1:]
y_all[y_all==0]=np.nan
x_all = torch.from_numpy(x_all).to(torch.float).to(device)

net = torch.load('./ConvLSTM2_1000.pth')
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

