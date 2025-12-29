import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os 
from models import MLP, CNN, RNN
import visualizer

# 1. 配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
LR = 0.001
EPOCHS = 20
SAVE_DIR = 'checkpoints' 

def get_data():
    """准备数据加载器"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    # 为了避免重复下载，root尽量保持一致
    train_ds = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=1000, shuffle=False)
    return train_dl, test_dl

def train_engine(model, train_loader, test_loader, model_name):
    """核心训练逻辑"""
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    
    # 记录数据用于画图
    history = {'train_loss': [], 'test_loss': [], 'train_acc': [], 'test_acc': []}
    
    print(f"\n>>> 开始训练模型: {model_name} | 设备: {DEVICE}")
    
    for epoch in range(EPOCHS):
        # --- 训练 ---
        model.train()
        train_loss = 0; correct = 0; total = 0
        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            output, _ = model(data) 
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            
        # --- 测试 ---
        model.eval()
        test_loss = 0; test_correct = 0; test_total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(DEVICE), target.to(DEVICE)
                output, _ = model(data)
                test_loss += criterion(output, target).item()
                pred = output.argmax(dim=1)
                test_correct += pred.eq(target).sum().item()
                test_total += target.size(0)
        
        # 计算指标
        avg_train_loss = train_loss / len(train_loader)
        avg_test_loss = test_loss / len(test_loader)
        train_acc = 100. * correct / total
        test_acc = 100. * test_correct / test_total
        
        history['train_loss'].append(avg_train_loss)
        history['test_loss'].append(avg_test_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        
        print(f"[{model_name}] Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} | Test Acc: {test_acc:.2f}%")
        
    return model, history

if __name__ == '__main__':
    # 1. 创建保存文件夹
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)
        print(f"创建文件夹: {SAVE_DIR}")

    # 2. 加载数据
    train_loader, test_loader = get_data()
    
    # 3. 定义要训练的所有模型列表
    models_to_train = [
        ("MLP", MLP()),
        ("CNN", CNN()),
        ("RNN", RNN())
    ]
    
    # 4. 循环训练并保存
    for name, model_instance in models_to_train:
        # 训练
        trained_model, history = train_engine(model_instance, train_loader, test_loader, name)
        
        # 保存
        save_path = os.path.join(SAVE_DIR, f"{name}_mnist.pth")
        torch.save(trained_model.state_dict(), save_path)
        print(f"*** 模型 {name} 已保存至: {save_path} ***")
        
        # (可选) 如果你想看每个模型的可视化，可以在这里取消注释
        visualizer.plot_history(history)
    
