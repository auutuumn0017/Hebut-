import { PredictionResult, ModelType } from '../types';
import { MNIST_SIZE } from '../constants';

const API_URL = 'http://127.0.0.1:5000/predict';

// Helper to generate a noisy heatmap (Fallback for mock mode)
const generateHeatmap = (seed: number, size: number = 14): number[][] => {
  const map: number[][] = [];
  for (let y = 0; y < size; y++) {
    const row: number[] = [];
    for (let x = 0; x < size; x++) {
      const val = Math.sin((x + seed) * 0.5) * Math.cos((y + seed) * 0.5);
      row.push(Math.abs(val));
    }
    map.push(row);
  }
  return map;
};

export const runInference = async (
  tensorData: number[], 
  modelType: ModelType
): Promise<PredictionResult> => {
  
  try {
    // 1. Try to call the real Python backend
    const response = await fetch(API_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        pixels: tensorData,
        model: modelType
      }),
    });

    if (!response.ok) {
      throw new Error(`Backend error: ${response.statusText}`);
    }

    const data = await response.json();
    
    // Validate response structure
    if (typeof data.digit !== 'number' || !Array.isArray(data.probabilities)) {
       throw new Error("Invalid response format from backend");
    }

    return {
      digit: data.digit,
      confidence: data.confidence,
      probabilities: data.probabilities,
      // Use backend feature maps if provided, otherwise fallback to empty/mock
      featureMaps: data.featureMaps || [] 
    };

  } catch (error) {
    console.warn("Connection to Python backend failed, falling back to Simulation Mode.", error);
    
    // --- FALLBACK: MOCK SIMULATION (OLD LOGIC) ---
    // This allows the UI to still function if the user hasn't started the python server yet.
    
    await new Promise((resolve) => setTimeout(resolve, 600));

    // Simple heuristic 
    const totalPixels = tensorData.reduce((a, b) => a + b, 0);
    let likelyDigit = Math.floor(totalPixels / 50) % 10; 
    
    const probabilities = Array(10).fill(0).map((_, i) => {
      if (i === likelyDigit) return 0.8 + Math.random() * 0.1;
      return Math.random() * 0.1;
    });
    
    const sum = probabilities.reduce((a, b) => a + b, 0);
    const normalizedProbs = probabilities.map(p => p / sum);
    const maxProb = Math.max(...normalizedProbs);
    const prediction = normalizedProbs.indexOf(maxProb);

    let featureMaps: number[][][] = [];
    if (modelType === ModelType.CNN) {
      featureMaps = [generateHeatmap(1, 14), generateHeatmap(2, 14), generateHeatmap(3, 14), generateHeatmap(4, 14)];
    } else if (modelType === ModelType.RNN) {
       featureMaps = [generateHeatmap(5, 28)];
    } else {
      featureMaps = [generateHeatmap(6, 10)];
    }

    return {
      digit: prediction,
      confidence: maxProb,
      probabilities: normalizedProbs,
      featureMaps: featureMaps
    };
  }
};

export const downsampleToMnist = (
  ctx: CanvasRenderingContext2D, 
  width: number, 
  height: number
): number[] => {
  const imgData = ctx.getImageData(0, 0, width, height);
  const data = imgData.data;
  const mnistData: number[] = [];
  
  const scale = width / MNIST_SIZE; 

  for (let y = 0; y < MNIST_SIZE; y++) {
    for (let x = 0; x < MNIST_SIZE; x++) {
      let sum = 0;
      for (let dy = 0; dy < scale; dy++) {
        for (let dx = 0; dx < scale; dx++) {
          const px = Math.floor(x * scale + dx);
          const py = Math.floor(y * scale + dy);
          const i = (py * width + px) * 4;
          sum += data[i]; 
        }
      }
      const avg = sum / (scale * scale);
      mnistData.push(avg / 255); 
    }
  }
  return mnistData;
};