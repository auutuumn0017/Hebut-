import React from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';

interface Props {
  data: number[];
  prediction: number;
}

const ProbabilityChart: React.FC<Props> = ({ data, prediction }) => {
  const chartData = data.map((prob, index) => ({
    name: index.toString(),
    prob: prob * 100,
  }));

  return (
    <div className="h-48 w-full mt-4">
      <div className="flex justify-between items-center mb-4">
        <h3 className="text-xs font-medium text-zinc-500 uppercase tracking-widest">置信度分布</h3>
      </div>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={chartData}>
          <XAxis 
            dataKey="name" 
            stroke="#52525b" 
            tick={{fontSize: 12, fill: '#71717a'}} 
            tickLine={false}
            axisLine={false}
          />
          <YAxis hide domain={[0, 100]} />
          <Tooltip 
            cursor={{fill: '#27272a', opacity: 0.4, radius: 4}}
            contentStyle={{
                backgroundColor: 'rgba(24, 24, 27, 0.9)', 
                borderColor: '#3f3f46', 
                color: '#f4f4f5',
                borderRadius: '12px',
                boxShadow: '0 4px 6px -1px rgba(0, 0, 0, 0.5)',
                fontSize: '12px'
            }}
            itemStyle={{color: '#60a5fa'}}
            formatter={(value: number) => [`${value.toFixed(1)}%`, '置信度']}
          />
          <Bar dataKey="prob" radius={[4, 4, 4, 4]}>
            {chartData.map((entry, index) => (
              <Cell 
                key={`cell-${index}`} 
                fill={index === prediction ? '#3b82f6' : '#3f3f46'} 
                fillOpacity={index === prediction ? 1 : 0.3}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};

export default ProbabilityChart;