export enum ModelType {
  CNN = 'CNN',
  MLP = 'MLP',
  RNN = 'RNN',
}

export interface PredictionResult {
  digit: number;
  confidence: number;
  probabilities: number[]; // Array of 10 probabilities
  featureMaps: number[][][]; // Mock feature maps for visualization
}

export interface DrawingData {
  pixelData: Uint8ClampedArray;
  width: number;
  height: number;
}