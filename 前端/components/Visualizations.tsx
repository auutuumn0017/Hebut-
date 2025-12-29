import React from 'react';
import { MNIST_SIZE } from '../constants';

export const InputGrid: React.FC<{ data: number[] }> = ({ data }) => {
  // If no data, show empty grid
  const gridData = data.length > 0 ? data : Array(MNIST_SIZE * MNIST_SIZE).fill(0);

  return (
    <div className="flex flex-col items-center">
       <h3 className="text-[10px] font-medium text-zinc-500 mb-3 uppercase tracking-widest text-center">
         模型视角 (28x28)
       </h3>
      <div 
        className="grid border border-zinc-800 bg-black rounded-lg overflow-hidden shadow-lg"
        style={{
          gridTemplateColumns: `repeat(${MNIST_SIZE}, 1fr)`,
          width: '112px', 
          height: '112px'
        }}
      >
        {gridData.map((val, i) => (
          <div 
            key={i} 
            style={{ backgroundColor: `rgba(255, 255, 255, ${val})` }}
            className="w-full h-full"
          />
        ))}
      </div>
    </div>
  );
};

export const FeatureMapGrid: React.FC<{ maps: number[][][] }> = ({ maps }) => {
  if (!maps || maps.length === 0) return null;

  return (
    <div className="flex flex-col items-center">
      <h3 className="text-[10px] font-medium text-zinc-500 mb-3 uppercase tracking-widest text-center">
        特征激活模拟
      </h3>
      <div className="grid grid-cols-2 gap-2">
        {maps.map((map, mapIdx) => (
          <div key={mapIdx} className="border border-zinc-800 bg-zinc-900/50 rounded p-0.5 overflow-hidden">
             <div 
                className="grid"
                style={{
                  gridTemplateColumns: `repeat(${map[0].length}, 1fr)`,
                  width: '50px',
                  height: '50px'
                }}
              >
              {map.flat().map((val, pxIdx) => (
                <div 
                  key={pxIdx} 
                  style={{ 
                    // Heatmap style: Low=Blue, Mid=Purple, High=Yellow
                    backgroundColor: val > 0.5 
                        ? `rgba(250, 204, 21, ${val})` // Yellowish
                        : `rgba(99, 102, 241, ${val + 0.2})` // Indigoish
                  }}
                  className="w-full h-full"
                />
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};