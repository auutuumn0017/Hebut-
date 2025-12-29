import torch
import torch.nn as nn
import torch.nn.functional as F

# --- 模型 1: 全连接网络 (MLP) ---
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        feature = F.relu(self.fc2(x)) # 提取倒数第二层特征用于 t-SNE
        out = self.fc3(feature)
        return out, feature 

# --- 模型 2: 卷积神经网络 (CNN) ---
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.out = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1) # 展平
        output = self.out(x)
        return output, x # 返回 logits 和 特征向量

# --- 模型 3: 循环神经网络 (RNN) ---
class RNN(nn.Module):
    def __init__(self):
        super(RNN, self).__init__()
        self.rnn = nn.LSTM(input_size=28, hidden_size=64, num_layers=1, batch_first=True)
        self.out = nn.Linear(64, 10)

    def forward(self, x):
        # RNN 输入需要是 (batch, time_step, input_size)
        # 所以我们需要把图片 (batch, 1, 28, 28) 压缩为 (batch, 28, 28)
        if x.dim() == 4:
            x = x.squeeze(1)
            
        r_out, _ = self.rnn(x)
        final_feature = r_out[:, -1, :] # 取最后一个时间步
        output = self.out(final_feature)
        return output, final_feature