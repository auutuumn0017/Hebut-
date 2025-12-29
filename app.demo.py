import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import torch
from torchvision import transforms
from models import CNN  # 假设我们要演示效果最好的 CNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_type = "CNN"  
# model_type = "MLP" 
# model_type = "RNN"

if model_type == "CNN":
    model = CNN().to(device)
elif model_type == "MLP":
    from models import MLP # 确保导入
    model = MLP().to(device)
elif model_type == "RNN":
    from models import RNN # 确保导入
    model = RNN().to(device)

# 加载对应的参数文件
model_path = f"checkpoints/{model_type}_mnist.pth"

try:
    print(f"正在加载模型: {model_path} ...")
    # map_location 确保在没有 GPU 的电脑上也能加载 GPU 训练的模型
    model.load_state_dict(torch.load(model_path, map_location=device))
    print("模型加载成功！")
except FileNotFoundError:
    print(f"错误：找不到文件 {model_path}。请先运行 main.py 进行训练！")
    exit() # 退出程序

model.eval()

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("手写数字识别演示系统")
        
        # 画布
        self.canvas = tk.Canvas(root, width=280, height=280, bg='black') # MNIST背景是黑的
        self.canvas.pack()
        
        # 绑定鼠标画图
        self.canvas.bind("<B1-Motion>", self.paint)
        
        # 按钮
        btn_frame = tk.Frame(root)
        btn_frame.pack()
        tk.Button(btn_frame, text="识别", command=self.predict).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="清除", command=self.clear).pack(side=tk.LEFT)
        
        self.label = tk.Label(root, text="请写一个数字", font=("Helvetica", 20))
        self.label.pack()
        
        # 用于保存图像处理
        self.image = Image.new("L", (280, 280), 0)
        self.draw = ImageDraw.Draw(self.image)

    def paint(self, event):
        x1, y1 = (event.x - 10), (event.y - 10)
        x2, y2 = (event.x + 10), (event.y + 10)
        # 屏幕上画白线 (模拟MNIST风格: 黑底白字)
        self.canvas.create_oval(x1, y1, x2, y2, fill='white', outline='white')
        self.draw.ellipse([x1, y1, x2, y2], fill=255, outline=255)

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (280, 280), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.label.config(text="请写一个数字")

    def predict(self):
        # 1. 缩放图片到 28x28
        img = self.image.resize((28, 28))
        
        # 2. 预处理
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        img_tensor = transform(img).unsqueeze(0).to(device) # 增加batch维度
        
        # 3. 预测
        with torch.no_grad():
            output, _ = model(img_tensor)
            pred = output.argmax(dim=1).item()
            prob = torch.softmax(output, dim=1).max().item()
            
        self.label.config(text=f"预测结果: {pred} (置信度: {prob:.2%})")

if __name__ == "__main__":
    # 友情提示：要想演示效果好，请先在 main.py 里把模型训练好并保存为 cnn_mnist.pth
    # 然后解开上面 load_state_dict 的注释
    root = tk.Tk()
    app = App(root)
    root.mainloop()