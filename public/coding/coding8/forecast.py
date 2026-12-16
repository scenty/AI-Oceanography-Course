import numpy as np
import pandas as pd
import torch
import datetime
from torch import nn
from torch.utils.data import DataLoader
from matplotlib.pyplot import *
import torch.utils.data.dataset as Dataset
import matplotlib.pyplot as plt

variation=[2470862.1754,40191672.7594,455072.3324]
mean=[1333.4245,6914.0042,712.2130]
forecastday=7
std=[1,1,697.7065]
index=2
class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, _x):
        # x, _ = self.lstm(_x)  # _x is input, size (seq_len, batch, input_size)
        # s, b, h = x.shape  # x is output, size (seq_len, batch, hidden_size)
        # x = x.view(s * b, h)
        # x = self.fc(x)
        # x = x.view(s, b, -1)
        # return x
        h0 = torch.zeros(self.num_layers, _x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, _x.size(0), self.hidden_size).to(device)
        out, _ = self.lstm(_x, (h0, c0))
        out = self.fc(out[:, :, :])
        return out
def gettrain(var):
    t1 = []
    # for i in range(0, len(var)- 1, 3):
    #     t1.append(var[i:i + 3])
    for i in range(0, len(var)-forecastday, 1):
        t1.append(var[i:i + forecastday])
    t1 = np.array(t1)
    return t1
def read(name,df):
    var1 = df[name].to_numpy()
    nans = np.isnan(var1)
    var1 = np.delete(var1, np.where(nans))
    return var1

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
my0402 = LSTM(input_size=1, hidden_size=64, num_layers=3, output_size=1).to(device)
my0402.load_state_dict(torch.load('0628_7_log_bolo.pth'))
# out0402=my0402(torch.tensor([[[6.5123],[7.1235],[9.5210]]]))
# out0402=out0402.detach().numpy().reshape(3,)var=np.append(var1,var2)
# fileName='note.txt'
# with open(fileName,'w',encoding='utf-8')as file:
#     file.write(str(out0402[0])+'\n')
#     file.write(str(out0402[1])+'\n')
#     file.write(str(out0402[2])+'\n')

# closeloop = LSTM(input_size=1, hidden_size=64, num_layers=3, output_size=1).to(device)
# closeloop.load_state_dict(torch.load('/home/wenjx/PycharmProjects/pythonProject/0406_stone_close.pth'))

# df = pd.read_excel('/home/wenjx/桌面/高要.xlsx', index_col=0)
# variation=0.6777
# mean=8.4995
# df = pd.read_excel('/home/wenjx/桌面/石角.xlsx', index_col=0)
# variation=0.8029
# mean=6.7593
df = pd.read_excel('博罗.xlsx', index_col=0)
# variation=0.4214
# mean=6.3707
# df2 = pd.read_excel('/home/wenjx/桌面/10-13.xlsx', index_col ="流域")

var1=read('s1',df)
var2=read('s2',df)
var3=read('s3',df)
var4=read('s4',df)
var5=read('s5',df)
# var6=read('s6',df)
# var7=read('s7',df)
# var8=read('s8',df)
# var9=read('s9',df)

var=np.append(var1,var2)
var=np.append(var,var3)
var=np.append(var,var4)
var=np.append(var,var5)
# var=np.append(var,var6)
# var=np.append(var,var7)
# var=np.append(var,var8)
# var=np.append(var,var9)

# var=var.reshape(s,1)
# zscore_scaler=preprocessing.StandardScaler()
# zscore_scaler=zscore_scaler.fit(var)
# var=zscore_scaler.transform(var)

dataset=gettrain(var)
s=dataset.shape[0]

# dataset=dataset.reshape(s*forecastday,1)
# # zscore_scaler=preprocessing.MinMaxScaler()
# zscore_scaler=preprocessing.StandardScaler()
# zscore_scaler=zscore_scaler.fit(dataset)
# dataset=zscore_scaler.transform(dataset)

dataset=np.log(dataset)
# dataset=(dataset-mean[index])/variation[index]
# dataset=(dataset-mean[index])/std[index]


dataset=dataset.reshape(s,1,forecastday,1) #gaoyao
dataset=torch.tensor(dataset,dtype=torch.float32)
outputs=[]
for i in range(len(dataset)):
    output=my0402(dataset[i].to(device))
    output=output.detach().cpu().numpy()
    # output=output*std[index]+mean[index]
    # slide
    output=output.reshape(forecastday,)

    # output_slide = np.zeros(7)
    # output_slide[0] = output[0]
    # output_slide[6] = output[6]
    # for j in range(5):
    #     output_slide[j + 1] = (output_slide[j] + output[j + 2]) / 2

    outputs.append(output)
    # outputs.append(output_slide)

outputs=np.array(outputs)
outputs=outputs.reshape(s*forecastday,1)
dataset=dataset.reshape(s*forecastday,1)

# outputs=zscore_scaler.inverse_transform(outputs)
# dataset=zscore_scaler.inverse_transform(dataset)
outputs=np.exp(outputs)
dataset=np.exp(dataset)

outputs=outputs.reshape(s,forecastday)
dataset=dataset.reshape(s,forecastday)
# dataset=dataset*std[index]+mean[index]
# outputs=outputs.reshape(x,7)#gaoyao
# outputs=outputs.reshape(x*7,)#gaoyao

# print(dataset[0])
# print(outputs[0:7])
# outputs=np.exp(outputs)


# outputs2=[]
# for j in range(len(dataset)):
#     output1=closeloop(dataset[j])
#     output1=output1.detach().numpy()
#     outputs2.append(output1)
#
# outputs2=np.array(outputs2)
# outputs2=outputs2.reshape(2092,3)
# outputs2=outputs2.reshape(6276,)
#
# outputs=np.exp(outputs)
# outputs2=np.exp(outputs2)
# var=np.log(var)
# x = np.linspace(0, len(var)-1, len(var)-1)
# # plt.plot(x, var[:-1],label='observe')
# # plt.plot(x,outputs,label='forecast')
# plt.xlabel('year')
# plt.ylabel('size')
# plt.title('runoff')
# plt.legend(loc='upper left')
# plt.show()

plt.rcParams["font.sans-serif"]=["SimHei"] #设置字体
plt.rcParams["axes.unicode_minus"]=False #该语句解决图像中的“-”负号的乱码问题


dataset=np.array(dataset).reshape(s,forecastday)
outputs=np.array(outputs).reshape(s,forecastday)
# x = np.linspace(1965, 2023, 20153)#shijiao
# x = np.linspace(1965, 2023, s-forecastday)#gaoyao
# # x = np.linspace(1965, 2023, 20153)#bolo
# # plt.figure(figsize=(16,10))
# # start=var.shape[0]-outputs.shape[0]
# plt.plot(x, dataset[forecastday:,0],label='观测值')
# plt.plot(x,outputs[:-forecastday,0],label='预测值')
# # plt.plot(x,outputs2,label='close-forecast')
# plt.xlabel('年份')
# plt.ylabel('径流量大小(m$^{3}$/s)')
# plt.title('1965-2023径流大小(石角)')
# plt.legend(loc='upper left')
# # plt.savefig('shijiao20.png')
# plt.show()




plot(dataset[forecastday:,0])
plot(outputs[:-forecastday,0])
xlim((200,250))
ylim((100,2000))
show()
x = np.linspace(1, 12, len(var[7:14]))
plt.plot(x, var[360:367],label='observe')
plt.plot(x,outputs[360:367],label='forecast')
plt.xlabel('mouth')
plt.ylabel('size')
plt.title('runoff-2021')
plt.legend(loc='upper left')
plt.show()


t2 = datetime.datetime.strptime('2023-03-01', "%Y-%m-%d")
t = []
for i in range(30):
    t.append((t2 + datetime.timedelta(days=(i))).strftime("%m-%d"))





# obs=dataset[-37:-7,0]
# out=outputs[-30:,0]


# x = np.linspace(1965, 2023, 20153)#bolo
# plt.figure(figsize=(16,10))
# start=var.shape[0]-outputs.shape[0]
plt.plot(t, dataset[-37:-7,0],label='观测值')
plt.plot(t, outputs[-30:,0],label='预测值')
# plt.plot(x,outputs2,label='close-forecast')
plt.xlabel('日期')
plt.ylabel('径流量大小(m$^{3}$/s)')
plt.title('2023年3月径流大小(高要)')
ax = plt.gca()
x_major_locator = MultipleLocator(4)
ax.xaxis.set_major_locator(x_major_locator)

plt.legend(loc='upper left')
# plt.savefig('shijiao20.png')
plt.show()