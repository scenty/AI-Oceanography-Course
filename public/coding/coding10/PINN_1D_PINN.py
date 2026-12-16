import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from random import sample

# Define neural network model
class NeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_layers, units_per_layer, output_size):
        super(NeuralNetwork, self).__init__()

        layers = []
        layers.append(nn.Linear(input_size, units_per_layer))
        
        if hidden_layers >= 2:            
            for _ in range(hidden_layers):
                layers.append(nn.Sigmoid())  # activation function
                layers.append(nn.Linear(units_per_layer, units_per_layer))
        layers.append(nn.Sigmoid())
        layers.append(nn.Linear(units_per_layer, output_size))      
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)     
        
# Define 1D heat equation
def Heat_equation(u, inputs):
    d1 = torch.autograd.grad(u, inputs, grad_outputs=torch.ones_like(u), create_graph=True, allow_unused=True)[0]
    d2 = torch.autograd.grad(d1, inputs, grad_outputs=torch.ones_like(d1), create_graph=True, allow_unused=True)[0]
    du_dt = d1[:, 0]
    du_dxx = alpha * d2[:, 1]
    return du_dt, du_dxx

# Train NN model
def train_NN(model, x_train_in, y_train_in, x_train_inib, y_train_inib, num_epochs, lr):    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_history = []
    for epoch in range(num_epochs):
        optimizer.zero_grad()  # clear gradient
        y_pred_in = model(x_train_in)  # model prediction               
        du_dt, du_dxx = Heat_equation(y_pred_in, x_train_in)         
        # loss_in = criterion(y_pred_in, y_train_in)  # cost function
        loss_in = torch.mean((y_pred_in - y_train_in)**2)  # cost function
                
        y_pred_inib = model(x_train_inib)
        loss_inib = criterion(y_pred_inib, y_train_inib)
        # loss = loss_in + loss_inib  # interial sample point + boundary + initial points
        loss = loss_inib  # boundary + initial points
        # loss = loss_in  # interial sample points
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
        if (epoch + 1) % 1000 == 0:
            print(f'NN Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4e}')
    return loss_history

def train_PINN(model, x_train_in, y_train_in, x_train_inib, y_train_inib, num_epochs, lr, weight_phys):    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_history = []
    for epoch in range(num_epochs):
        optimizer.zero_grad()  # clear gradient
        y_pred_in = model(x_train_in)  # model prediction               
        du_dt, du_dxx = Heat_equation(y_pred_in, x_train_in)         
        loss_in = torch.mean((du_dt - du_dxx)**2)  # residual term of physical equation
        # loss_in = criterion(y_pred_in, y_train_in)  # cost function
                
        y_pred_inib = model(x_train_inib)
        loss_inib = criterion(y_pred_inib, y_train_inib)
        
        loss = loss_in * weight_phys + loss_inib * (1 - weight_phys)
        # loss = loss_in + loss_inib
        # loss = loss_inib
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
        if (epoch + 1) % 1000 == 0:
            print(f'PINN Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4e}')
    return loss_history

def get_numerical_solution():
    # 空间和时间的离散化
    dl = l_max / (lm - 1)
    dt = t_max / tm
    l = np.linspace(0, l_max, lm)
    t = np.linspace(0, t_max, tm)

    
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

    t_grid, l_grid = np.meshgrid(t,l)
    return t_grid, l_grid, T

# Define initial conditions and parameters for heat equation
l_max = 1.0  # spatial length
t_max = 10.0  # maximum time
lm = 100  # number of spatial grid points
tm = 5000  # number of time steps
alpha = 0.01

# Define neural network model parameters    
input_size = 2  # input features (x, t)
output_size = 1  # output features
hidden_layers = 1  # number of hidden layer neurons
units_per_layer = 50
num_epochs = 10000
learning_rate = 0.003  # 0.003

#    
sample_from_realdata = 100
sample_lb = 20
sample_ub = 20
sample_ini = 20
weight_phys = 0.5
noise_rate = 2.0
#

t_test, l_test = np.meshgrid(np.linspace(0, t_max, tm), np.linspace(0, l_max, lm))
l_test1d = l_test.flatten().reshape(-1, 1)
t_test1d = t_test.flatten().reshape(-1, 1)
tl_test = torch.tensor(np.concatenate([t_test1d, l_test1d], axis=1), dtype=torch.float32)

#t_grid, l_grid, T_grid = np.load('pde_numerical_solution.npy')
t_grid, l_grid, T_grid = get_numerical_solution()
ind = np.where((t_grid < t_max) & (t_grid > 0) & (l_grid < l_max) & (l_grid > 0))
t_grid2 = t_grid[ind]
l_grid2 = l_grid[ind]
T_grid2 = T_grid[ind]
ind = np.random.randint(0, (len(t_grid2) + 1), size=sample_from_realdata)
t_train_in = t_grid2[ind].reshape(-1, 1)
l_train_in = l_grid2[ind].reshape(-1, 1)
T_train_in = T_grid2[ind].reshape(-1, 1)

data_mean = np.mean(T_train_in)
data_std = np.std(T_train_in)
noise = np.random.normal(data_mean, data_std, len(T_train_in))
T_train_in = T_train_in + noise * noise_rate

tl_train_in = torch.tensor(np.concatenate([t_train_in, l_train_in], axis=1), dtype=torch.float32, requires_grad=True)
T_train_in = torch.tensor(T_train_in, dtype=torch.float32)

ind = np.random.randint(0, lm, size=sample_ini)
t_train_ini = t_grid[ind, 0].reshape(-1, 1)
l_train_ini = l_grid[ind, 0].reshape(-1, 1)
T_train_ini = T_grid[ind, 0].reshape(-1, 1)

ind = np.random.randint(0, tm, size=sample_lb)
t_train_lb = t_grid[0, ind].reshape(-1, 1)
l_train_lb = l_grid[0, ind].reshape(-1, 1)
T_train_lb = T_grid[0, ind].reshape(-1, 1)

ind = np.random.randint(0, tm, size=sample_ub)
t_train_ub = t_grid[-1, ind].reshape(-1, 1)
l_train_ub = l_grid[-1, ind].reshape(-1, 1)
T_train_ub = T_grid[-1, ind].reshape(-1, 1)

t_train_inib = np.concatenate((t_train_ini, t_train_lb, t_train_ub), axis=0)
l_train_inib = np.concatenate((l_train_ini, l_train_lb, l_train_ub), axis=0)
T_train_inib = np.concatenate((T_train_ini, T_train_lb, T_train_ub), axis=0)

# Generate noise data of same length
data_mean = np.mean(T_train_inib)
data_std = np.std(T_train_inib)
noise = np.random.normal(data_mean, data_std, len(T_train_inib))
T_train_inib = T_train_inib + noise * 0
tl_train_inib = torch.tensor(np.concatenate([t_train_inib, l_train_inib], axis=1), dtype=torch.float32)
T_train_inib = torch.tensor(T_train_inib, dtype=torch.float32)


# Create NN and PINN models
model_NN = NeuralNetwork(input_size, hidden_layers, units_per_layer, output_size)
model_PINN = NeuralNetwork(input_size, hidden_layers, units_per_layer, output_size)
model_NN.load_state_dict(model_PINN.state_dict())
            
# Train models
loss_history_NN = train_NN(model_NN, tl_train_in, T_train_in, tl_train_inib, T_train_inib, num_epochs=num_epochs, lr=0.003)
loss_history_PINN = train_PINN(model_PINN, tl_train_in, T_train_in, tl_train_inib, T_train_inib, num_epochs=num_epochs, lr=0.001, weight_phys=weight_phys)

T_pred_NN = model_NN(tl_test).detach().numpy()
T_pred_NN = T_pred_NN.reshape(l_test.shape)
T_pred_PINN = model_PINN(tl_test).detach().numpy()
T_pred_PINN = T_pred_PINN.reshape(l_test.shape)
loss_str_NN = "{:.1e}".format(loss_history_NN[-1])
loss_str_PINN = "{:.1e}".format(loss_history_PINN[-1])
layers = str(hidden_layers + 2)
units = str(units_per_layer)
rmse_NN = np.sqrt(((T_pred_NN - T_grid) ** 2).mean())
rmse_NN = "{:.1e}".format(rmse_NN)
rmse_PINN = np.sqrt(((T_pred_PINN - T_grid) ** 2).mean())
rmse_PINN = "{:.1e}".format(rmse_PINN)
w_phys = "{:.2f}".format(weight_phys)

# Plot the results
levels = np.linspace(0, 1, 11)
title_NN = 'Pytorch NN ' + str(sample_from_realdata) + ' points' + '\nLoss=' + loss_str_NN + '\nLayers=' + layers + '  Units=' + units
title_PINN = 'Pytorch PINN ' + str(sample_from_realdata) + ' points' + '\nLoss=' + loss_str_PINN + '\nLayers=' + layers + '  Units=' + units
fig, ax = plt.subplots(2, 3)
fig.set_size_inches(12, 10)
ax[0, 0].contourf(t_grid, l_grid, T_grid, levels=levels, origin='lower', cmap='bwr')
ax[0, 0].plot(t_train_in[0:-1], l_train_in[0:-1], 'k.')
ax[0, 0].plot(t_train_inib[0:-1], l_train_inib[0:-1], '.', color='orange', markersize=15)
ax[0, 0].set_title('True')
ax[0, 0].set_xticks([])
ax[0, 0].set_ylabel('Space')

T_pred = np.clip(T_pred_NN, a_min=0, a_max=1)
a1 = ax[0, 1].contourf(t_test, l_test, T_pred, levels=levels, origin='lower', cmap='bwr')
fig.colorbar(a1, label='Temperature')
ax[0, 1].set_xticks([])
ax[0, 1].set_yticks([])
ax[0, 1].set_title(title_NN)

T_dif = T_pred_NN - T_grid
T_dif = np.clip(T_dif, a_min=-0.1, a_max=0.1)
a2 = ax[0, 2].contourf(t_test, l_test, T_dif, levels=np.linspace(-0.1, 0.1, 11), origin='lower', cmap='bwr')
fig.colorbar(a2, label='Temperature')
ax[0, 2].set_xticks([])
ax[0, 2].set_yticks([])
ax[0, 2].set_title('NN-True (RMSE=' + str(rmse_NN) + ')')

ax[1, 0].contourf(t_grid, l_grid, T_grid, levels=levels, origin='lower', cmap='bwr')
ax[1, 0].plot(t_train_in[0:-1], l_train_in[0:-1], 'k.')
ax[1, 0].plot(t_train_inib[0:-1], l_train_inib[0:-1], '.', color='orange', markersize=15)
ax[1, 0].set_title('True')
ax[1, 0].set_xlabel('Time')
ax[1, 0].set_ylabel('Space')

T_pred = np.clip(T_pred_PINN, a_min=0, a_max=1)
a1 = ax[1, 1].contourf(t_test, l_test, T_pred, levels=levels, origin='lower', cmap='bwr')
fig.colorbar(a1, label='Temperature')
ax[1, 1].set_yticks([])
ax[1, 1].set_title(title_PINN)
ax[1, 1].set_xlabel('Time')

T_dif = T_pred_PINN - T_grid
T_dif = np.clip(T_dif, a_min=-0.1, a_max=0.1)
title_dif = 'PINN-True (RMSE=' + str(rmse_PINN) + ')' + '\nweight_phys=' + w_phys
a2 = ax[1, 2].contourf(t_test, l_test, T_dif, levels=np.linspace(-0.1, 0.1, 11), origin='lower', cmap='bwr')
fig.colorbar(a2, label='Temperature')
ax[1, 2].set_yticks([])
ax[1, 2].set_title(title_dif)
ax[1, 2].set_xlabel('Time')