import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
from torchsummary import summary

# Define LeNet model
class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5,padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16*4*4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        self.fc01 = nn.LazyLinear(120)
        self.fc02 = nn.LazyLinear(84)
        self.fc03 = nn.LazyLinear(10)

    def forward(self, x):
        print('input shape:\t', x.shape)
        x = nn.functional.relu(self.conv1(x)); 
        x = nn.functional.max_pool2d(x, 2 ,stride=2); print('Conv1 output shape:\t', x.shape)
        x = nn.functional.relu(self.conv2(x)); 
        x = nn.functional.max_pool2d(x, 2 ,stride=2); print('Conv2 output shape:\t', x.shape)
        x = x.view(x.size(0), -1); print('Flatten output shape:\t', x.shape)
        x = nn.functional.relu(self.fc01(x)); print('Dense1 output shape:\t', x.shape)
        x = nn.functional.relu(self.fc02(x)); print('Dense2 output shape:\t', x.shape)
        x = self.fc03(x); print('Dense3 output shape:\t', x.shape)
        return x

# Load MNIST dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Initialize LeNet model
model = LeNet()

#summary(model,(1,1,28,28))

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Train the model
num_epochs = 10
for epoch in range(num_epochs):
    running_loss = 0.0
    for i, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if (i+1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {running_loss/100:.4f}")
            running_loss = 0.0

# Test the model
model.eval()
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print(f"Test Accuracy: {100 * correct / total:.2f}%")
