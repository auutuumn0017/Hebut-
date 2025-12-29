import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import os
import matplotlib.pyplot as plt

# --- 关键修改：直接从你的 models.py 导入模型类 ---
# 这样能保证"大脑结构"和训练时完全一致，不会报 Missing key 错误
try:
    from models import CNN
except ImportError:
    print("错误：找不到 models.py 文件，请确保 sever.py 和 models.py 在同一个文件夹下。")
    exit(1)

app = Flask(__name__)
# 允许跨域请求
CORS(app) 

# ==========================================
# 1. 初始化模型与加载权重
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 实例化模型 (使用你定义的 CNN 类)
model = CNN().to(device)

# 权重文件路径
checkpoint_path = 'checkpoints/CNN_mnist.pth'

try:
    if os.path.exists(checkpoint_path):
        # map_location 确保即使在没有 GPU 的电脑上也能加载 GPU 训练的模型
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        print(f"成功加载模型权重：{checkpoint_path}")
    else:
        print(f"警告：文件 {checkpoint_path} 不存在！预测结果将是随机的。")
except Exception as e:
    print(f"严重错误：加载权重失败 ({e})。请检查 models.py 中的 CNN 结构是否被修改过。")

# 切换到评估模式 (这很重要，会关闭 Dropout，保证预测稳定)
model.eval()

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        pixels = data.get('pixels')
        
        if not pixels:
            return jsonify({'error': 'No pixel data'}), 400

        # 1. 转为 Tensor
        tensor_data = torch.FloatTensor(pixels).reshape(1, 1, 28, 28).to(device)
        
        # =======================================================
        # ★★★ 调试核心：把模型看到的图片保存下来 ★★★
        # =======================================================
        # 在这里保存一张 debug.png，你去文件夹里打开看看它长什么样
        debug_img = tensor_data.cpu().numpy().reshape(28, 28)
        plt.imsave('debug_input.png', debug_img, cmap='gray')
        print(">>> 已保存调试图片: debug_input.png (请检查它是否是黑底白字)")
        # =======================================================

        # --- 2. 常见问题的修正逻辑 (你可以尝试取消注释下面这行) ---
        # 如果你打开 debug_input.png 发现是【白底黑字】，请取消下面这行的注释：
        # tensor_data = 1.0 - tensor_data  
        
        # --- 3. 标准化 (保持你之前的逻辑) ---
        tensor_data = (tensor_data - 0.1307) / 0.3081

        with torch.no_grad():
            output, _ = model(tensor_data)
            probs = torch.exp(output)
            probs_list = probs.cpu().numpy().tolist()[0]
            prediction = int(torch.argmax(probs, dim=1).item())
            confidence = float(probs[0][prediction])

        print(f"预测结果: {prediction} (置信度: {confidence:.2f})")

        return jsonify({
            'digit': prediction,
            'confidence': confidence,
            'probabilities': probs_list,
            'featureMaps': []
        })

    except Exception as e:
        print(f"出错: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print(f"服务正在启动... 设备: {device}")
    print("请打开前端网页 (index.html) 进行测试")
    app.run(port=5000, debug=True)