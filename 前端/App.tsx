import React, { useState, useRef, useCallback } from 'react';
import DrawingBoard, { DrawingBoardHandle } from './components/DrawingBoard';
import ProbabilityChart from './components/ProbabilityChart';
import { InputGrid } from './components/Visualizations';
import { runInference, downsampleToMnist } from './services/mockInferenceService';
import { MODELS } from './constants';
import { ModelType, PredictionResult } from './types';
import { Loader2, Trash2, Play, Activity, Zap, Box, BarChart3, Settings2 } from 'lucide-react';

const App: React.FC = () => {
  const boardRef = useRef<DrawingBoardHandle>(null);
  const [selectedModel, setSelectedModel] = useState<ModelType>(ModelType.CNN);
  const [isProcessing, setIsProcessing] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [inputTensor, setInputTensor] = useState<number[]>([]);

  const handleDrawEnd = useCallback(() => {
    const canvas = boardRef.current?.getCanvas();
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const tensor = downsampleToMnist(ctx, canvas.width, canvas.height);
        setInputTensor(tensor);
      }
    }
  }, []);

  const handlePredict = async () => {
    if (!inputTensor.length || inputTensor.every(v => v === 0)) return;

    setIsProcessing(true);
    try {
      const prediction = await runInference(inputTensor, selectedModel);
      setResult(prediction);
    } catch (e) {
      console.error(e);
    } finally {
      setIsProcessing(false);
    }
  };

  const handleClear = () => {
    boardRef.current?.clearCanvas();
    setResult(null);
    setInputTensor([]);
  };

  return (
    <div className="min-h-screen bg-black text-zinc-100 font-sans selection:bg-blue-500/30 overflow-x-hidden">
      {/* Top Bar */}
      <nav className="fixed top-0 w-full z-50 bg-black/80 backdrop-blur-md border-b border-white/5">
        <div className="w-full px-6 h-14 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Activity className="text-white w-5 h-5" />
            <span className="font-semibold tracking-tight text-sm">Neural Lab</span>
          </div>
          <div className="flex items-center gap-4">
             <span className="text-[10px] uppercase tracking-widest text-zinc-500">v2.1 Pro / Wide</span>
          </div>
        </div>
      </nav>

      {/* Main Layout */}
      <div className="pt-24 pb-10 px-6 w-full max-w-[1800px] mx-auto">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start h-full">
          
          {/* COLUMN 1: Sidebar / Controls (3 cols) */}
          <div className="lg:col-span-3 flex flex-col gap-6 lg:h-[calc(100vh-8rem)] lg:sticky lg:top-24">
            
            {/* Header / Intro */}
            <div className="space-y-4 mb-2">
                <h1 className="text-4xl font-semibold tracking-tight bg-gradient-to-br from-white to-zinc-500 bg-clip-text text-transparent">
                  数字识别
                </h1>
                <p className="text-zinc-400 text-sm leading-relaxed">
                  选择神经网络架构，绘制数字，观察模型实时推理过程。
                </p>
            </div>

            {/* Model Selector */}
            <div className="bg-zinc-900/40 backdrop-blur-xl border border-white/5 rounded-3xl p-5 flex-1 flex flex-col">
              <div className="flex items-center gap-2 mb-4 text-zinc-300">
                 <Settings2 size={16} />
                 <h2 className="text-sm font-semibold uppercase tracking-wider">模型配置</h2>
              </div>
              
              <div className="space-y-2 flex-1 overflow-y-auto pr-1 custom-scrollbar">
                {MODELS.map((model) => (
                  <button
                    key={model.id}
                    onClick={() => setSelectedModel(model.id)}
                    className={`w-full p-4 rounded-2xl border transition-all duration-300 text-left group relative overflow-hidden ${
                      selectedModel === model.id
                        ? 'bg-blue-600/10 border-blue-500/50'
                        : 'bg-black/20 border-white/5 hover:bg-white/5'
                    }`}
                  >
                    <div className="relative z-10">
                      <div className="flex justify-between items-center mb-1">
                          <span className={`font-bold text-sm ${selectedModel === model.id ? 'text-blue-400' : 'text-zinc-300'}`}>{model.id}</span>
                          {selectedModel === model.id && <Zap size={12} className="text-blue-400 fill-blue-400" />}
                      </div>
                      <span className={`text-xs block leading-relaxed ${selectedModel === model.id ? 'text-blue-200/80' : 'text-zinc-500'}`}>
                        {model.name}
                      </span>
                    </div>
                  </button>
                ))}
              </div>
              
              <div className="mt-4 pt-4 border-t border-white/5">
                <p className="text-[10px] text-zinc-500">
                   当前选择: <span className="text-zinc-300">{MODELS.find(m => m.id === selectedModel)?.description}</span>
                 </p>
              </div>
            </div>
          </div>

          {/* COLUMN 2: Main Stage (6 cols) */}
          <div className="lg:col-span-6 flex flex-col gap-6">
            <div className="bg-zinc-900/30 backdrop-blur-sm border border-white/5 rounded-[40px] p-8 min-h-[500px] flex flex-col items-center justify-center relative group">
                
                {/* Background Decor */}
                <div className="absolute inset-0 pointer-events-none overflow-hidden rounded-[40px]">
                    <div className="absolute top-0 left-0 w-full h-px bg-gradient-to-r from-transparent via-white/10 to-transparent"></div>
                    <div className="absolute bottom-0 left-0 w-full h-px bg-gradient-to-r from-transparent via-white/10 to-transparent"></div>
                    {/* Grid Pattern */}
                    <div className="absolute inset-0 opacity-[0.03]" 
                        style={{backgroundImage: 'radial-gradient(#fff 1px, transparent 1px)', backgroundSize: '20px 20px'}}>
                    </div>
                </div>

                <div className="z-10 w-full flex flex-col items-center gap-8">
                    <div className="flex items-center justify-between w-full max-w-md px-4">
                        <span className="text-xs font-mono text-zinc-600 uppercase">Input Stream</span>
                        <div className="flex items-center gap-2">
                            <span className={`w-1.5 h-1.5 rounded-full ${isProcessing ? 'bg-yellow-500 animate-pulse' : 'bg-green-500'}`}></span>
                            <span className="text-xs font-mono text-zinc-600 uppercase">{isProcessing ? 'Processing' : 'Standby'}</span>
                        </div>
                    </div>

                    <DrawingBoard ref={boardRef} onDrawEnd={handleDrawEnd} />

                    <div className="flex gap-3 w-full max-w-[280px]">
                         <button 
                            onClick={handleClear}
                            className="flex-1 py-3 rounded-full bg-zinc-800/50 text-zinc-400 hover:bg-zinc-700 hover:text-white transition-all backdrop-blur border border-white/5 flex items-center justify-center gap-2"
                        >
                            <Trash2 size={16} />
                            <span className="text-xs font-medium">重置</span>
                        </button>
                        <button 
                            onClick={handlePredict}
                            disabled={isProcessing}
                            className="flex-[2] bg-white text-black font-semibold h-12 rounded-full flex items-center justify-center gap-2 hover:bg-zinc-200 active:scale-[0.98] transition-all disabled:opacity-50 disabled:scale-100 shadow-[0_0_20px_rgba(255,255,255,0.15)]"
                        >
                            {isProcessing ? <Loader2 className="animate-spin" size={18}/> : <><span>识别</span> <Play size={16} fill="black"/></>}
                        </button>
                    </div>
                </div>
            </div>
          </div>

          {/* COLUMN 3: Analysis (3 cols) */}
          <div className="lg:col-span-3 flex flex-col gap-6 lg:h-[calc(100vh-8rem)] lg:sticky lg:top-24">
             <div className="bg-zinc-900/40 backdrop-blur-xl border border-white/5 rounded-3xl p-6 h-full flex flex-col relative overflow-hidden">
                <div className="flex items-center gap-2 mb-6 text-zinc-300">
                    <BarChart3 size={16} />
                    <h2 className="text-sm font-semibold uppercase tracking-wider">推理分析</h2>
                </div>

                {result ? (
                    <div className="flex-1 flex flex-col gap-4 animate-in fade-in slide-in-from-bottom-4 duration-500">
                         {/* ROW 1: Result + Input Grid */}
                         <div className="grid grid-cols-2 gap-3">
                             {/* Big Number */}
                             <div className="flex flex-col items-center justify-center p-4 bg-black/40 rounded-2xl border border-white/5 relative group h-[170px]">
                                <div className="text-[10px] text-zinc-500 uppercase tracking-widest mb-1">预测结果</div>
                                <div className="text-6xl font-bold bg-gradient-to-b from-blue-300 to-indigo-500 bg-clip-text text-transparent group-hover:scale-110 transition-transform duration-300">
                                    {result.digit}
                                </div>
                                <div className="absolute bottom-3 right-3 text-[10px] text-zinc-600 font-mono">
                                    {(result.confidence * 100).toFixed(1)}%
                                </div>
                             </div>

                             {/* Input Grid */}
                             <div className="flex flex-col items-center justify-center bg-black/20 rounded-2xl border border-white/5 h-[170px] p-2">
                                 <InputGrid data={inputTensor} />
                             </div>
                         </div>
                         
                         {/* ROW 2: Chart */}
                         <div className="flex-1 min-h-[200px] bg-black/20 rounded-xl p-3 border border-white/5 flex flex-col">
                             <ProbabilityChart data={result.probabilities} prediction={result.digit} />
                         </div>
                    </div>
                ) : (
                    <div className="flex-1 flex flex-col items-center justify-center text-zinc-600 gap-4">
                        <div className="w-16 h-16 rounded-2xl bg-zinc-800/50 flex items-center justify-center border border-white/5">
                            <Box size={24} className="opacity-20"/>
                        </div>
                        <p className="text-xs text-center px-4 leading-relaxed">
                            等待输入数据。<br/>
                            请在中间画布书写数字。
                        </p>
                    </div>
                )}
             </div>
          </div>

        </div>
      </div>
    </div>
  );
};

export default App;