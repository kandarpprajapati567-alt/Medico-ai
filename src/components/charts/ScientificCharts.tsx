import React, { useState } from 'react';
import type { TrainingMetricPoint } from '../../types/foundry';

export function LossCurveChart({
  points,
  height = 220,
}: {
  points: TrainingMetricPoint[];
  height?: number;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (points.length === 0) {
    return (
      <div
        style={{ height }}
        className="flex flex-col items-center justify-center border border-dashed border-[#243043] rounded-md bg-[#0E131B] text-center px-4"
      >
        <p className="text-xs font-medium text-[#94A3B8]">No training telemetry recorded yet</p>
        <p className="mt-1 text-[11px] text-[#64748B] max-w-sm">
          Curves appear strictly when a connected PyTorch or Colab GPU worker reports real loss values.
        </p>
      </div>
    );
  }

  const width = 680;
  const pad = { top: 20, right: 24, bottom: 32, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const losses = points.flatMap((p) => (p.valLoss !== undefined ? [p.trainLoss, p.valLoss] : [p.trainLoss]));
  const minLoss = Math.max(0, Math.min(...losses) * 0.92);
  const maxLoss = Math.max(minLoss + 0.1, Math.max(...losses) * 1.05);
  const minStep = points[0].step;
  const maxStep = Math.max(minStep + 1, points[points.length - 1].step);

  const xOf = (step: number) => pad.left + ((step - minStep) / (maxStep - minStep)) * plotW;
  const yOf = (val: number) => pad.top + plotH - ((val - minLoss) / (maxLoss - minLoss)) * plotH;

  const trainPath = points
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xOf(p.step).toFixed(1)} ${yOf(p.trainLoss).toFixed(1)}`)
    .join(' ');

  const valPoints = points.filter((p) => p.valLoss !== undefined);
  const valPath = valPoints
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xOf(p.step).toFixed(1)} ${yOf(p.valLoss!).toFixed(1)}`)
    .join(' ');

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minLoss + t * (maxLoss - minLoss));
  const activePoint = hoverIdx !== null ? points[hoverIdx] : null;

  return (
    <div className="relative w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto block select-none"
        role="img"
        aria-label="Training and validation loss chart"
      >
        {/* Hairline Y gridlines */}
        {yTicks.map((tick, i) => {
          const y = yOf(tick);
          return (
            <g key={i}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#1F2837" strokeWidth="1" />
              <text
                x={pad.left - 8}
                y={y + 4}
                textAnchor="end"
                fill="#6F8099"
                className="font-mono text-[10px]"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* Axis lines */}
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} stroke="#2B374B" strokeWidth="1" />
        <line
          x1={pad.left}
          y1={height - pad.bottom}
          x2={width - pad.right}
          y2={height - pad.bottom}
          stroke="#2B374B"
          strokeWidth="1"
        />

        {/* Loss paths */}
        <path d={trainPath} fill="none" stroke="#06B6D4" strokeWidth="2" />
        {valPath && <path d={valPath} fill="none" stroke="#3B82F6" strokeWidth="2" strokeDasharray="5 4" />}

        {/* Interactive probe zones */}
        {points.map((p, idx) => (
          <g key={p.step}>
            <circle
              cx={xOf(p.step)}
              cy={yOf(p.trainLoss)}
              r={hoverIdx === idx ? 4 : 2.2}
              fill="#06B6D4"
            />
            <rect
              x={xOf(p.step) - 10}
              y={pad.top}
              width={20}
              height={plotH}
              fill="transparent"
              onMouseEnter={() => setHoverIdx(idx)}
              onMouseLeave={() => setHoverIdx(null)}
            />
          </g>
        ))}

        {/* X labels */}
        <text x={pad.left} y={height - 10} fill="#6F8099" className="font-mono text-[10px]">
          step {minStep}
        </text>
        <text x={width - pad.right} y={height - 10} textAnchor="end" fill="#6F8099" className="font-mono text-[10px]">
          step {maxStep}
        </text>
      </svg>

      {activePoint && (
        <div className="absolute top-2 right-4 px-2.5 py-1.5 rounded bg-[#0B0E14]/95 border border-[#2C394E] font-mono text-[11px] tabular-nums text-[#E6ECF5] pointer-events-none">
          step {activePoint.step} · train {activePoint.trainLoss.toFixed(4)}
          {activePoint.valLoss !== undefined ? ` · val ${activePoint.valLoss.toFixed(4)}` : ''}
        </div>
      )}
    </div>
  );
}

export function AllocationBar({
  segments,
}: {
  segments: Array<{ label: string; value: number; color: string }>;
}) {
  const total = Math.max(1, segments.reduce((s, x) => s + x.value, 0));
  return (
    <div className="space-y-2.5">
      <div className="flex h-3 w-full overflow-hidden rounded bg-[#0E131B] border border-[#1F2837]">
        {segments.map((seg) => {
          const pct = (seg.value / total) * 100;
          if (pct <= 0) return null;
          return (
            <div
              key={seg.label}
              style={{ width: `${pct}%`, backgroundColor: seg.color }}
              title={`${seg.label}: ${pct.toFixed(1)}%`}
            />
          );
        })}
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        {segments.map((seg) => {
          const pct = (seg.value / total) * 100;
          return (
            <div key={seg.label} className="flex items-start gap-2">
              <span
                className="w-2.5 h-2.5 rounded-sm mt-1 shrink-0"
                style={{ backgroundColor: seg.color }}
                aria-hidden="true"
              />
              <div className="min-w-0">
                <div className="text-[11px] text-[#8A99B0] truncate">{seg.label}</div>
                <div className="text-xs font-mono tabular-nums text-[#E6ECF5]">
                  {pct.toFixed(1)}%
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function LanguageDistributionBars({ counts }: { counts: Record<string, number> }) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const total = Math.max(1, entries.reduce((s, [, v]) => s + v, 0));
  if (entries.length === 0) {
    return <p className="text-xs text-[#6F8099]">No language distribution computed.</p>;
  }
  const colorMap: Record<string, string> = {
    en: '#3B82F6',
    hi: '#06B6D4',
    gu: '#14B8A6',
    mixed: '#8B5CF6',
    unknown: '#64748B',
  };
  const labelMap: Record<string, string> = {
    en: 'English (Latin)',
    hi: 'Hindi (Devanagari)',
    gu: 'Gujarati',
    mixed: 'Mixed Script',
    unknown: 'Numeric / Other',
  };

  return (
    <div className="space-y-2">
      {entries.map(([code, count]) => {
        const pct = (count / total) * 100;
        return (
          <div key={code} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[#CBD5E1]">{labelMap[code] ?? code}</span>
              <span className="font-mono tabular-nums text-[#8A99B0]">
                {count} rows ({pct.toFixed(0)}%)
              </span>
            </div>
            <div className="h-1.5 w-full bg-[#0E131B] rounded overflow-hidden">
              <div
                className="h-full"
                style={{ width: `${pct}%`, backgroundColor: colorMap[code] ?? '#64748B' }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
