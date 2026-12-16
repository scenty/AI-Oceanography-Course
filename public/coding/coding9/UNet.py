import torch.nn as nn
import torch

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