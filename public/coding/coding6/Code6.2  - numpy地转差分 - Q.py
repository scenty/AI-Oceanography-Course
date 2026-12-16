import numpy as np
import netCDF4 as nc
from matplotlib.pyplot import *
import torch
import torch.nn as nn
import torch.optim as optim

def calculate_geostrophic_current(SSH_height, lon, lat):
    # Assuming Earth's rotation rate (omega) and gravitational acceleration (g) are constants
    omega = 7.2921159 * 10**-5  # rad/s
    g = 9.81  # m/s^2

    # Convert lon and lat to radians
    lon = np.radians(lon)
    lat = np.radians(lat)

    # Calculate the Coriolis parameter (f)
    f = 2 * omega * np.sin(lat)

    # Calculate the distance between grid points in the x and y directions (dx and dy)
    R = 6371e3  # Earth's radius in meters
    lx = np.concatenate([ lon, lon[:,-1:]], axis=1)
    ly = np.concatenate([ lat, lat[-1:]], axis=0)
    dx = R * np.diff(lx, axis=1) * np.cos(lat)
    dy = R * np.diff(ly, axis=0)
    
    #dx = R * np.diff(lon, axis=1) * np.cos(lat)
    #dx = R * (lon[2] - lon[1]) * np.cos(lat)
    #dy = R * np.diff(lat, axis=0)

    # Calculate the gradient of SSH height
    grad_SSH_y, grad_SSH_x = np.gradient(SSH_height)
    grad_SSH_x = grad_SSH_x/dx
    grad_SSH_y = grad_SSH_y/dy

    # Calculate geostrophic currents (u and v) from SSH height gradient
    u = -g * grad_SSH_y / f
    v = g * grad_SSH_x / f
    return u, v

f=nc.Dataset('../Data/dt_global_allsat_phy_l4_20211209_20220422.nc')
ssh = f['adt'][:]
lon = f['longitude'][:]
lat = f['latitude'][:]
ug0 = f['ugos'][:]
vg0 = f['vgos'][:]
f.close()

ssh = np.squeeze(ssh)
ug0 = np.squeeze(ug0)
vg0 = np.squeeze(vg0)

xx,yy = np.meshgrid(lon,lat)
ug,vg=calculate_geostrophic_current(ssh,xx,yy)

pcolor(vg0[360:,720:],vmin=-.5,vmax=.5)
pcolor(vg[360:,720:],vmin=-.5,vmax=.5)
#%%
#Using gradient/other functions to generate data, particularly Y
#torch.from_numpy
X = ssh.data
X[X<-1000]=0
pcolor(X[360:,720:])
X = torch.from_numpy(X)

Y = torch.zeros(X.shape)
Y[:,1:] = X[:,1:] - X[:,:-1]
#    0 0 0
# [ -1 1 0 ]
#    0 0 0

Y[:,:-1] = X[:,1:] - X[:,:-1]
#    0  0 0
# [  0 -1 1 ]
#    0  0 0

Y[:,1:-1] = X[:,2:] - X[:,:-2]
#    0 0 0
# [ -1 0 1 ]
#    0 0 0

Y[:,1:-1] = X[:,2:] + X[:,:-2] -2*X[:,1:-1]
#    0 0 0
# [ 1 -2 1 ]
#    0 0 0

X=X.unsqueeze(0).to(torch.float)
X=X[np.newaxis,:,:]
Y=Y.unsqueeze(0)

#What kind of NN do we need?
#- Conv2d, right? 
#- How complex?
#- 
net = nn.Sequential(nn.Conv2d(1, 1, kernel_size=(3,3), padding=1))

max_epoch = 5000

criteria  = nn.MSELoss()
optimizer = torch.optim.AdamW(net.parameters(),lr=0.01)
J_all =[]
truth =np.array([ [0,0,0],[1,-2,1],[0,0,0]])
for epoch in range(max_epoch):
    net.train()
    optimizer.zero_grad()
    Yhat = net(X)
    loss =criteria(Y,Yhat)
    loss.backward()
    optimizer.step()
    #how to see parameters?
    print(list(net.parameters()))
    s = list(net.parameters())[0][0][0].detach().numpy()
    J_all.append(np.abs(s-truth).sum())
    




