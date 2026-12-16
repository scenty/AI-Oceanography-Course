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
#from convlstm import *
from UNet import *
#
from CL.Encode2Decode import Encode2Decode_convLSTM_MultiStep

def rmse(predictions, targets):
    return np.sqrt(( np.nanmean(predictions - targets) ** 2))

# 生成数据集的函数
def get_data():
    #nc = h5py.File(r"..\Data\Argo_data2005-2018 2000.mat")
    nc = loadmat(r"../Data/Argo_data2005-2018 2000 new.mat")
    #print(nc.keys())
    #This is a dictionary, i.e.,
    #lon0=data['lon0']
    #lat0=data['lat0']
    #sst0=data['sst0']
    #ssh0=data['ssh0']
    #data['ssw0']
    #data['time0']
    Y = nc['argo'][:][:,np.newaxis]/1e21
    #Y = np.swapaxes(Y, 3,0)
    
    lon= nc['lon'][:,:,0].transpose()
    lat= nc['lat'][:,:,0].transpose()
    x0 = nc['ssh'][:][:,np.newaxis]
    x1 = nc['sst'][:][:,np.newaxis]
    
    mask = np.isnan(x0).astype(float)
    X = np.concatenate((x0,x1,mask),axis=1)
    #X = np.swapaxes(X, 3, 0)
    
    X[np.isnan(X)]=0
    Y[np.isnan(Y)]=0
    return X,Y

def set_params():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    params = {'input_dim': 3, 'output_dim': 1, 'device': device,
              'padding': 1, 'kernel_size': 3, 'hidden_dim': 12,
              'n_layers': 3,
              'input_window_size': 12, 'output_window_size': 1,
              'add_BN': True}
    return params

input_win = 12
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x_all, y_all = get_data()

#Q1分析series_to_superised_out_4d的作用，合理地调用该程序，实现3天历史为输入
from tools import series_to_superised_out_4d
x_all = series_to_superised_out_4d(x_all,input_win)
y_all = y_all[input_win-1:,:, None]


x_all = torch.from_numpy(x_all).to(torch.float).to(device)
y_all = torch.from_numpy(y_all).to(torch.float).to(device)

X_train, Y_train = x_all[12:],y_all[12:]
X_test, Y_test = x_all[:12],y_all[:12]

# Instantiate the network and define loss and optimizer
#net = UNet().to(device)

params = set_params()
net = Encode2Decode_convLSTM_MultiStep(params).to(device)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 使用示例
print(f"可学习参数量: {count_params(net):,}")
print(f"如此巨大的参数量，难以直接将所有数据输入！需要采用dataset和dataloader方法！")
out = net(X_train[0:1])


#Q2: 此处利用TensorDataset方法，指定trainset
from torch.utils.data import DataLoader, TensorDataset
trainset = TensorDataset(X_train, Y_train)
loader = DataLoader(trainset, batch_size=15, shuffle=True)


J = nn.MSELoss(reduction='sum').to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=0.005)
#
mm,tt=[],[]
#start_time=time.time()    # 记录训练结束时间
# Train the network
for m in range(150):
    net.train()         # 训练状态
    #yhat = net(X_train)[0][:,-1].to(device) #if multiout
    #此处使用loader读入数据
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        outputs = net(inputs)
        loss = J(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        #print(m)
        mm.append(loss.item())

    net.eval()
    outputs = net(X_test)
    loss_test = J(outputs, Y_test)
    tt.append(loss_test.item())
    
    if m%10 == 0:
        pcolor(outputs[10,0,0].cpu().detach().numpy());colorbar()
        show()
        semilogy(mm)
        semilogy(tt)
        show()


#torch.save(net,'./ConvLSTM2_1000.pth')
