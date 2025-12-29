import { ModelType } from './types';

export const CANVAS_SIZE = 280;
export const MNIST_SIZE = 28;

export const MODELS = [
  { id: ModelType.CNN, name: 'Convolutional Neural Network', description: '准确率极高。利用卷积层提取图像的空间特征，是视觉任务的首选。' },
  { id: ModelType.MLP, name: 'Multi-Layer Perceptron', description: '经典的全连接神经网络。结构简单，但对图像平移和变形较为敏感。' },
  { id: ModelType.RNN, name: 'Recurrent Neural Network', description: '循环神经网络。将图像视为像素序列逐行处理，捕捉序列依赖关系。' },
];