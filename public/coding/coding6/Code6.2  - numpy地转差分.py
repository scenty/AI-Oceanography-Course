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
# Initialize LeNet model
model = nn.Sequential(
    nn.Conv2d(1,1,3,1,1))


X=torch.from_numpy(ssh.data).to(torch.float)
X[X<-1000]=0
Y, _ =np.gradient(X)
Y=torch.zeros(X.shape)
Y[:,1:-1]=X[:,2:]-X[:,:-2]


X=X[np.newaxis]
Y=Y[np.newaxis]
#Y=torch.from_numpy(Y).to(torch.float)[np.newaxis]


# Define loss function and optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Train the model
num_epochs = 10000
similarity = []
truth = np.array([[0,0,0],[-1,0,1], [0, 0, 0]])
for epoch in range(num_epochs):
    running_loss = 0.0
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, Y)
    loss.backward()
    optimizer.step()
    print(list(model.parameters()))
    data = list(model.parameters())[0][0,0]
    s = np.sum(np.abs(data.detach().numpy() - truth))
    similarity.append(s)
    