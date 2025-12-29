import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE

# 解决 Matplotlib 中文乱码问题 (可选，如果报错可注释掉)
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

def plot_history(history):
    """绘制训练 Loss 和 Accuracy 曲线"""
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['test_loss'], 'r--', label='Test Loss')
    plt.title('训练与测试 Loss')
    plt.xlabel('Epochs')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    plt.plot(epochs, history['test_acc'], 'r--', label='Test Acc')
    plt.title('训练与测试 Accuracy')
    plt.xlabel('Epochs')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(model, loader, device):
    """绘制混淆矩阵"""
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output, _ = model(data)
            pred = output.argmax(dim=1).cpu().numpy()
            all_preds.extend(pred)
            all_targets.extend(target.cpu().numpy())
            
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵 (Confusion Matrix)')
    plt.show()

def plot_tsne(model, loader, device, max_samples=1000):
    """t-SNE 特征降维可视化"""
    print(f"正在计算 t-SNE (使用前 {max_samples} 个样本，请稍候)...")
    model.eval()
    features = []
    targets = []
    
    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            _, feature = model(data)
            features.append(feature.cpu().numpy())
            targets.append(target.numpy())
            # 限制样本数量，否则计算太慢
            if len(np.concatenate(targets)) >= max_samples:
                break
                
    features = np.concatenate(features)[:max_samples]
    targets = np.concatenate(targets)[:max_samples]
    
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    features_2d = tsne.fit_transform(features)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=targets, cmap='tab10', alpha=0.7)
    plt.legend(*scatter.legend_elements(), title="Digits")
    plt.title("t-SNE 特征分布可视化")
    plt.show()