import numpy as np
import pandas as pd
import torch
#import torchsummary
# from torchvision import models
# from torchinfo import summary
from torch import nn
from torch.utils.data import DataLoader
import torch.utils.data.dataset as Dataset
from sklearn import preprocessing
from matplotlib.pyplot import *
rcParams["font.sans-serif"] = ["SimHei"]

# variation=[0.8029,0.6777,0.4214]
# mean=[862.038,4912.312,584.467]

in_win = 7
out_win = 1
seq_truncate = 1  # 长时序训练时 BPTT 截断步数


def read(name,df):
    var1 = df[name].to_numpy()
    nans = np.isnan(var1)
    var1 = np.delete(var1, np.where(nans))
    return var1

def gettrain(var, in_win=in_win, out_win=out_win):
    t1 = []
    l1 = []
    for i in range(0, len(var) - in_win - out_win + 1, 1):
        t1.append(var[i:i + in_win])
        l1.append(var[i + in_win:i + in_win + out_win])
    t1 = np.array(t1)
    l1 = np.array(l1)
    return t1, l1

df = pd.read_excel('博罗.xlsx', index_col=0)
var1=read('s1',df)
var2=read('s2',df)
var3=read('s3',df)
var4=read('s4',df)
var5=read('s5',df)
var=np.append(var1,var2,axis=0)
var=np.append(var,var3,axis=0)
var=np.append(var,var4,axis=0)
var=np.append(var,var5,axis=0)


inputset,lableset=gettrain(var, in_win=in_win, out_win=out_win)

inputset=np.log10(inputset)
lableset=np.log10(lableset)

plot(np.arange(-in_win, 0, 1), inputset[1])
plot(np.arange(0, out_win, 1), lableset[1])
show()

# 按原始序列分段，保留时间顺序（不打乱窗口），便于训练时传递隐含状态
segments_raw = [var1, var2, var3, var4, var5]
train_seg_inputs, train_seg_labels = [], []
test_seg_inputs, test_seg_labels = [], []
for seg in segments_raw:
    seg_log = np.log10(seg)
    inp, lab = gettrain(seg_log, in_win=in_win, out_win=out_win)
    c = int(len(inp) * 0.8)
    train_seg_inputs.append(inp[:c])
    train_seg_labels.append(lab[:c])
    test_seg_inputs.append(inp[c:])
    test_seg_labels.append(lab[c:])

testset = np.concatenate([inp[:, None, :] for inp in test_seg_inputs], axis=0)
testlable = np.concatenate([lab[:, None, :] for lab in test_seg_labels], axis=0)


# 创建子类
class subDataset(Dataset.Dataset):
    # 初始化，定义数据内容和标签
    def __init__(self, Data, Label):
        self.Data = Data
        self.Label = Label

    # 返回数据集大小
    def __len__(self):
        return len(self.Data)

    # 得到数据内容和标签
    def __getitem__(self, index):
        data = torch.Tensor(self.Data[index])
        label = torch.Tensor(self.Label[index])
        return data, label

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        # 可学习的初始隐含状态，训练时随 batch 扩展；推理时可传入上一段的 (h, c)
        self.h0 = nn.Parameter(torch.zeros(num_layers, 1, hidden_size))
        self.c0 = nn.Parameter(torch.zeros(num_layers, 1, hidden_size))

    def init_hidden(self, batch_size, device):
        h0 = self.h0.expand(self.num_layers, batch_size, self.hidden_size).contiguous()
        c0 = self.c0.expand(self.num_layers, batch_size, self.hidden_size).contiguous()
        return h0.to(device), c0.to(device)

    def forward(self, _x, hx=None):
        if hx is None:
            hx = self.init_hidden(_x.size(0), _x.device)
        out, hidden = self.lstm(_x, hx)
        out = self.fc(out)
        return out, hidden

def r2_loss(output, target):
    target_mean = torch.mean(target)
    ss_tot = torch.sum((target - target_mean) ** 2)
    ss_res = torch.sum((target - output) ** 2)
    r2 = 1 - ss_res / ss_tot
    return r2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LSTM(input_size=in_win, hidden_size=64, num_layers=3, output_size=out_win).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
train_loss = []
test_loss = []
trainloss=0
testloss=0

for epoch in range(num_epochs):
    model.train()
    train_steps = 0
    trainloss_sum = 0
    seg_order = np.arange(len(train_seg_inputs))
    np.random.shuffle(seg_order)
    for si in seg_order:
        inputs = train_seg_inputs[si]
        labels = train_seg_labels[si]
        hx = None
        chunk_loss = 0
        chunk_steps = 0
        optimizer.zero_grad()
        for t in range(len(inputs)):
            x = torch.tensor(inputs[t:t + 1, None, :], dtype=torch.float32, device=device)
            y = torch.tensor(labels[t:t + 1, None, :], dtype=torch.float32, device=device)
            outputs, hx = model(x, hx)
            chunk_loss = chunk_loss + criterion(outputs, y)
            chunk_steps += 1
            if chunk_steps >= seq_truncate or t == len(inputs) - 1:
                chunk_loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                hx = (hx[0].detach(), hx[1].detach())
                trainloss_sum += chunk_loss.item()
                train_steps += chunk_steps
                chunk_loss = 0
                chunk_steps = 0
    trainloss = trainloss_sum / max(train_steps, 1)
    train_loss.append(trainloss)

    model.eval()
    test_steps = 0
    testloss_sum = 0
    with torch.no_grad():
        for inputs, labels in zip(test_seg_inputs, test_seg_labels):
            hx = None
            for t in range(len(inputs)):
                x = torch.tensor(inputs[t:t + 1, None, :], dtype=torch.float32, device=device)
                y = torch.tensor(labels[t:t + 1, None, :], dtype=torch.float32, device=device)
                outputs, hx = model(x, hx)
                testloss_sum += criterion(outputs, y).item()
                test_steps += 1
    testloss = testloss_sum / max(test_steps, 1)
    test_loss.append(testloss)
    print(f'Epoch [{epoch + 1}/{num_epochs}], trainLoss: {trainloss:.4f}, testLoss: {testloss:.4f}')

train_loss=np.array(train_loss)
x=np.linspace(0,len(train_loss),epoch+1)

test_loss = np.array(test_loss)
x = np.linspace(0, len(test_loss), epoch+1)
# Test the model


semilogy(x, train_loss,label='train')
semilogy(x, test_loss,label='test')
xlabel('epoch')
ylabel('loss')
title('bolo-MSE')
legend(loc='upper right')
show()

#torchsummary.summary(model,input_size=(6,1),batch_size=1)
torch.save(model.state_dict(), '0628_7_log_bolo.pth')

# ---------- 推理：长时序传递隐含状态，生成时间序列并与原始数据比较 ----------
model.eval()
pred_log = []
true_log = []
with torch.no_grad():
    for inputs, labels in zip(test_seg_inputs, test_seg_labels):
        hx = None
        for t in range(len(inputs)):
            x = torch.tensor(inputs[t:t + 1, None, :], dtype=torch.float32, device=device)
            y = torch.tensor(labels[t:t + 1, None, :], dtype=torch.float32, device=device)
            outputs, hx = model(x, hx)
            pred_log.append(outputs.cpu().numpy())
            true_log.append(y.cpu().numpy())

pred_log = np.concatenate(pred_log, axis=0).reshape(-1, out_win)
true_log = np.concatenate(true_log, axis=0).reshape(-1, out_win)
pred_raw = np.power(10, pred_log)
true_raw = np.power(10, true_log)

# 单样本对比：输入7天 + 真实/预测 后7天
sample_idx = 5
sample_input = np.power(10, testset[sample_idx, 0, :])
x_in = np.arange(-in_win, 0)
x_out = np.arange(0, out_win)
figure(figsize=(10, 4))
plot(x_in, sample_input, 'o-', label='输入(观测)')
plot(x_out, true_raw[sample_idx], 'o-', label='真实(后7天)')
plot(x_out, pred_raw[sample_idx], 's--', label='预测(后7天)')
xlabel('相对天数')
ylabel('径流量')
title('单样本：输入-真实-预测对比')
legend()
show()

# 全测试集：逐步对比（取每个窗口预测的第1天）
figure(figsize=(12, 4))
plot(true_raw[:, 0], label='观测(第1天)')
plot(pred_raw[:, 0], label='预测(第1天)')
xlabel('测试样本序号')
ylabel('径流量')
title('测试集逐步预测对比')
legend()
show()

# 散点图：预测 vs 观测（全部7×样本数 个点）
figure(figsize=(5, 5))
plot(true_raw.flatten(), pred_raw.flatten(), '.', alpha=0.3)
lims = [min(true_raw.min(), pred_raw.min()), max(true_raw.max(), pred_raw.max())]
plot(lims, lims, 'r--')
xlabel('观测值')
ylabel('预测值')
title('预测-观测散点图')
axis('equal')
show()

test_r2 = r2_loss(torch.tensor(pred_log), torch.tensor(true_log)).item()
print(f'测试集 R2 (log10空间): {test_r2:.4f}')

# 连续序列推理：沿时间轴滑动，将上一窗口的 (h, c) 传入下一窗口
n_steps = 10
start_idx = len(var) - n_steps * out_win - in_win - out_win
window = np.log10(var[start_idx:start_idx + in_win])
gen_log = []
obs_log = []
hx = None
with torch.no_grad():
    for step in range(n_steps):
        x = torch.tensor(window.reshape(1, 1, in_win), dtype=torch.float32, device=device)
        out, hx = model(x, hx)
        out_np = out.cpu().numpy().reshape(out_win)
        gen_log.append(out_np)
        obs_start = start_idx + in_win + step * out_win
        obs_log.append(np.log10(var[obs_start:obs_start + out_win]))
        window = np.concatenate([window, out_np])[-in_win:]

gen_log = np.array(gen_log)
obs_log = np.array(obs_log)
gen_raw = np.power(10, gen_log[:, 0])
obs_raw = np.power(10, obs_log[:, 0])
figure(figsize=(12, 4))
plot(obs_raw, label='观测(每窗口第1天)')
plot(gen_raw, label='连续推理预测(传递隐含状态)')
xlabel('滑动窗口序号')
ylabel('径流量')
title('连续序列推理（隐含状态传递）')
legend()
show()

