import torch
import torch.nn as nn
import math

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_size=1, d_model=64, nhead=4, num_layers=3, forecast_steps=1):
        super().__init__()
        self.d_model = d_model
        self.forecast_steps = forecast_steps
        
        # 输入嵌入层（将标量值映射到高维空间）
        self.value_embedding = nn.Linear(input_size, d_model)
        
        # 位置编码（正弦版本）
        self.positional_encoding = PositionalEncoding(d_model)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 输出层
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.ReLU(),
            nn.Linear(d_model//2, forecast_steps)
        )

    def forward(self, x):
        # x形状: [seq_len, batch_size, input_size]
        
        # 值嵌入 + 放大sqrt(d_model)
        x = self.value_embedding(x) * math.sqrt(self.d_model)
        
        # 添加位置编码
        x = self.positional_encoding(x)
        
        # Transformer处理
        x = self.transformer(x)
        
        # 只取最后一个时间步作为预测起点
        last_step = x[-1:, :, :]  # [1, batch_size, d_model]
        
        # 解码为预测结果
        return self.decoder(last_step).squeeze(0)  # [batch_size, forecast_steps]

# 正弦位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # [max_len, 1, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x形状: [seq_len, batch_size, d_model]
        return x + self.pe[:x.size(0), :]

# 使用示例
if __name__ == "__main__":
    # 超参数设置
    seq_len = 100      # 输入序列长度
    batch_size = 16     # 批大小
    forecast_steps = 5  # 预测未来5个时间点
    
    # 创建模型
    model = TimeSeriesTransformer(
        input_size=1,          # 单变量时间序列
        d_model=64,             # 模型维度
        nhead=4,                # 注意力头数
        num_layers=3,           # Transformer层数
        forecast_steps=forecast_steps
    )
    
    # 测试输入
    x = torch.randn(seq_len, batch_size, 1)  # 随机生成输入序列
    output = model(x)
    
    print("输入形状:", x.shape)
    print("输出形状:", output.shape)  # 应为 [batch_size, forecast_steps]