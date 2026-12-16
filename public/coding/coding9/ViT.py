import torch
import torch.nn as nn
from einops import rearrange

class ViTForForecasting(nn.Module):
    def __init__(self, image_size=(32, 32), patch_size=8, in_channels=3, dim=64, forecast_steps=1):
        super().__init__()
        # 图像分块
        self.patch_size = patch_size
        num_patches = (image_size[0] // patch_size) * (image_size[1] // patch_size)
        patch_dim = in_channels * patch_size * patch_size
        
        # 线性投影层
        self.to_patch_embedding = nn.Sequential(
            nn.Unfold(kernel_size=patch_size, stride=patch_size),
            nn.Linear(patch_dim, dim)
        )
        
        # 位置编码和回归token（替代原来的cls_token）
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.reg_token = nn.Parameter(torch.randn(1, 1, dim))  # 用于回归的特殊token
        
        # Transformer编码器
        self.transformer = nn.TransformerEncoderLayer(d_model=dim, nhead=8)
        
        # 回归输出层
        self.regression_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim//2),
            nn.ReLU(),
            nn.Linear(dim//2, forecast_steps)  # 输出预测步长
        )

    def forward(self, x):
        # 输入x形状: [B, C, H, W]
        x = self.to_patch_embedding(x)  # [B, num_patches, dim]
        x = rearrange(x, 'b n d -> n b d')  # [seq_len, batch, dim]
        
        # 添加回归token
        reg_tokens = self.reg_token.expand(-1, x.shape[1], -1)
        x = torch.cat((reg_tokens, x), dim=0)
        
        # 添加位置编码并应用Transformer
        x += self.pos_embedding
        x = self.transformer(x)
        
        # 取回归token对应的输出
        reg_output = x[0]
        return self.regression_head(reg_output)  # 输出形状: [B, forecast_steps]

# 使用示例
if __name__ == "__main__":
    # 预测未来5个时间步的值
    model = ViTForForecasting(image_size=(32, 32), in_channels=3, forecast_steps=5)
    x = torch.randn(2, 3, 32, 32)  # 2个样本
    print(model(x).shape)  # 输出: torch.Size([2, 5])