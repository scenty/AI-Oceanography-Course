import { useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ScrollReveal } from '@/components/ScrollReveal';
import { Button } from '@/components/ui/button';
import { cullingPrototypes, cullingRates } from '@/data/cullingCurve';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Terminal,
} from 'lucide-react';

const stepMeta = [
  { short: '序幕', label: '背景 · Vibe Coding' },
  { short: '学习曲线', label: '模型 · Logistic 曲线' },
  { short: '斩杀判定', label: '临界 · 持续上限与时间窗' },
  { short: 'AI 水平', label: '变量 · 三种 AI 能力线' },
  { short: '三类生存者', label: '破局 · 改写曲线参数' },
  { short: '蒙特卡洛', label: '验证 · 斩杀率曲线' },
];

// ---------- Learning curve chart geometry ----------
const PX0 = 64;
const PX1 = 704;
const PY0 = 34;
const PY1 = 386;
const X_MIN = -40;
const X_MAX = 120;
const Y_MAX = 120;

const chartX = (t: number) => PX0 + ((t - X_MIN) / (X_MAX - X_MIN)) * (PX1 - PX0);
const chartY = (s: number) => PY1 - (s / Y_MAX) * (PY1 - PY0);
const logistic = (t: number, capacity: number, k: number, t0: number) =>
  capacity / (1 + Math.exp(-k * (t - t0)));

const buildCurve = (capacity: number, k: number, t0: number, shift = 0, from = -40, to = 120) => {
  const pts: string[] = [];
  for (let t = from; t <= to; t += 1) {
    pts.push(`${chartX(t).toFixed(1)},${chartY(logistic(t + shift, capacity, k, t0)).toFixed(1)}`);
  }
  return `M${pts.join(' L')}`;
};

const crossTime = (capacity: number, k: number, t0: number, sAi: number) =>
  t0 - Math.log(capacity / sAi - 1) / k;

const curveMain = buildCurve(92, 0.08, 50);
const curveLow = buildCurve(52, 0.06, 55);
const curveSmart = buildCurve(98, 0.18, 46);
const curveEarly = buildCurve(92, 0.08, 50, 40);
const curveTenacious = buildCurve(108, 0.09, 58);
const curveCulled = buildCurve(56, 0.05, 68);

const tCross58 = crossTime(92, 0.08, 50, 58);
const tCross34 = crossTime(92, 0.08, 50, 34);

const aiLevels = [
  { sAi: 34, short: '嗅觉检测', color: '#34d399', rate: 5.4, note: '弱 AI · 多数人能及时超过 AI', border: 'border-emerald-500/25', bg: 'bg-emerald-500/5' },
  { sAi: 58, short: '编程', color: '#fbbf24', rate: 46.6, note: 'AI ＞ 平均人 · 近一半学习者被斩杀', border: 'border-amber-500/25', bg: 'bg-amber-500/5' },
  { sAi: 95, short: '围棋', color: '#f87171', rate: 99.2, note: 'AI ＞ 顶尖人类 · 几乎所有人都无法超越', border: 'border-red-500/25', bg: 'bg-red-500/5' },
];

// ---------- Monte Carlo chart geometry ----------
const MX0 = 64;
const MX1 = 704;
const MY0 = 36;
const MY1 = 386;
const mcX = (s: number) => MX0 + (s / 110) * (MX1 - MX0);
const mcY = (r: number) => MY1 - (r / 105) * (MY1 - MY0);
const cullingPath = `M${cullingRates
  .map((r, i) => `${mcX(i).toFixed(1)},${mcY(r).toFixed(1)}`)
  .join(' L')}`;
const cullingArea = `${cullingPath} L${mcX(110)},${MY1} L${mcX(0)},${MY1} Z`;

const mcThresholds = [
  { s: 60, rate: cullingRates[60], label: '60' },
  { s: 78, rate: cullingRates[78], label: '78' },
  { s: 105, rate: cullingRates[105], label: '105' },
];

function TerminalScene() {
  const lines = [
    { mark: '$', text: '帮我做一个精美的个人网页', tone: 'text-slate-200' },
    { mark: '>', text: 'AI 正在生成 HTML / CSS / JS ...', tone: 'text-cyan-300' },
    { mark: '✓', text: '1,284 行代码 · 页面看起来很完美', tone: 'text-emerald-300' },
    { mark: '?', text: '但你完全看不懂它是怎么工作的', tone: 'text-red-300' },
  ];

  return (
    <div className="relative flex min-h-[380px] flex-col justify-center overflow-hidden bg-[#050a17] p-6 sm:min-h-[440px] sm:p-10">
      <div
        className="pointer-events-none absolute inset-0 opacity-[0.22]"
        style={{
          backgroundImage:
            'linear-gradient(rgba(56,189,248,0.28) 1px, transparent 1px), linear-gradient(90deg, rgba(56,189,248,0.28) 1px, transparent 1px)',
          backgroundSize: '42px 42px',
        }}
      />
      <div className="pointer-events-none absolute -left-16 top-10 h-56 w-56 rounded-full bg-cyan-500/15 blur-3xl" />
      <div className="pointer-events-none absolute -right-10 bottom-0 h-60 w-60 rounded-full bg-red-500/15 blur-3xl" />

      <div className="relative z-10 mb-4 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.28em] text-slate-500 sm:mb-6">
        <Terminal className="h-3.5 w-3.5 text-cyan-400" />
        2025 · Vibe Coding
      </div>

      <div className="relative z-10 mx-auto w-full max-w-xl">
        <div className="overflow-hidden rounded-2xl border border-slate-700/70 bg-[#0a1020]/90 shadow-2xl shadow-cyan-950/50 backdrop-blur">
          <div className="flex items-center gap-2 border-b border-slate-800 px-4 py-3">
            <span className="h-2.5 w-2.5 rounded-full bg-red-400/80" />
            <span className="h-2.5 w-2.5 rounded-full bg-amber-400/80" />
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-400/80" />
            <span className="ml-2 font-mono text-[11px] text-slate-500">vibe-coding · session</span>
            <span className="ml-auto flex items-center gap-1.5 font-mono text-[10px] text-cyan-400/80">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-cyan-400" />
              AI online
            </span>
          </div>
          <div className="space-y-2.5 p-4 font-mono text-[12px] sm:space-y-3 sm:p-6 sm:text-[15px]">
            {lines.map((line, index) => (
              <motion.div
                key={line.mark}
                initial={{ opacity: 0, x: -14 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 0.35 + index * 0.55, duration: 0.45 }}
                className="flex items-start gap-2.5 sm:gap-3"
              >
                <span className={`w-4 flex-shrink-0 font-bold ${line.tone}`}>{line.mark}</span>
                <span className={line.tone}>{line.text}</span>
                {index === lines.length - 1 && (
                  <motion.span
                    initial={{ opacity: 0 }}
                    animate={{ opacity: [0, 1, 0] }}
                    transition={{ delay: 2.4, duration: 1, repeat: Infinity }}
                    className="mt-0.5 inline-block h-3.5 w-2 flex-shrink-0 bg-red-400/80"
                  />
                )}
              </motion.div>
            ))}
          </div>
        </div>

        <motion.div
          initial={{ opacity: 0, scale: 2, rotate: -18 }}
          animate={{ opacity: 1, scale: 1, rotate: -9 }}
          transition={{ delay: 2.45, type: 'spring', stiffness: 240, damping: 15 }}
          className="mr-3 ml-auto mt-1 w-fit rounded-lg border-2 border-red-500/80 bg-red-950/85 px-4 py-2 shadow-[0_0_35px_rgba(239,68,68,0.35)] sm:mr-5"
        >
          <div className="font-mono text-[10px] tracking-[0.34em] text-red-300/80">CULLED</div>
          <div className="font-serif text-lg font-bold text-red-400 sm:text-xl">被斩杀</div>
        </motion.div>
      </div>
    </div>
  );
}

function CullingChart({ step }: { step: number }) {
  return (
    <div>
      <div className="overflow-x-auto">
        <svg
          viewBox="0 0 800 450"
          className="h-auto w-full min-w-[700px]"
          role="img"
          aria-label="AI 斩杀线学习曲线与生存模型"
        >
      <defs>
        <linearGradient id="curveGradient" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stopColor="#3b82f6" />
          <stop offset="50%" stopColor="#22d3ee" />
          <stop offset="100%" stopColor="#64748b" />
        </linearGradient>
        <linearGradient id="dangerGradient" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#ef4444" stopOpacity="0.22" />
          <stop offset="100%" stopColor="#ef4444" stopOpacity="0.02" />
        </linearGradient>
        <radialGradient id="chartBg" cx="45%" cy="35%" r="75%">
          <stop offset="0%" stopColor="#0b1428" />
          <stop offset="100%" stopColor="#050a17" />
        </radialGradient>
        <filter id="curveGlow" x="-20%" y="-20%" width="140%" height="140%">
          <feGaussianBlur stdDeviation="4" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      <rect width="800" height="450" fill="url(#chartBg)" />

      {/* Grid */}
      {[0, 20, 40, 60, 80, 100, 120].map((v) => (
        <g key={`y-${v}`}>
          <line
            x1={PX0}
            x2={PX1}
            y1={chartY(v)}
            y2={chartY(v)}
            stroke={v === 0 ? '#334155' : '#1e293b'}
            strokeWidth="1"
            strokeDasharray={v === 0 ? undefined : '3 6'}
          />
          <text x={PX0 - 10} y={chartY(v) + 4} textAnchor="end" fontSize="11" fill="#64748b">
            {v}
          </text>
        </g>
      ))}
      {[-40, -20, 0, 20, 40, 60, 80, 100, 120].map((v) => (
        <g key={`x-${v}`}>
          <line
            x1={chartX(v)}
            x2={chartX(v)}
            y1={PY0}
            y2={PY1}
            stroke={v === 0 ? '#334155' : '#1e293b'}
            strokeWidth="1"
            strokeDasharray={v === 0 ? undefined : '3 6'}
          />
          <text x={chartX(v)} y={PY1 + 18} textAnchor="middle" fontSize="11" fill="#64748b">
            {v}
          </text>
        </g>
      ))}
      <text x={(PX0 + PX1) / 2} y={430} textAnchor="middle" fontSize="12" fill="#94a3b8">
        练习时间 t（0 = 其他人开始学习）
      </text>
      <text
        x={18}
        y={(PY0 + PY1) / 2}
        textAnchor="middle"
        fontSize="12"
        fill="#94a3b8"
        transform={`rotate(-90 18 ${(PY0 + PY1) / 2})`}
      >
        技能水平 S(t)
      </text>

      {/* Step 1: logistic curve & stages */}
      {step === 1 && (
        <>
          {[
            { from: -40, to: 25, label: '慢启动' },
            { from: 25, to: 75, label: '快速增长' },
            { from: 75, to: 120, label: '平台期' },
          ].map((band, index) => (
            <motion.g
              key={band.label}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.2 + index * 0.25, duration: 0.5 }}
            >
              <rect
                x={chartX(band.from)}
                y={PY0}
                width={chartX(band.to) - chartX(band.from)}
                height={PY1 - PY0}
                fill={index === 1 ? '#22d3ee' : '#3b82f6'}
                opacity={index === 1 ? 0.07 : 0.035}
              />
              <line
                x1={chartX(band.from)}
                x2={chartX(band.from)}
                y1={PY0}
                y2={PY1}
                stroke="#1e293b"
                strokeWidth="1"
                strokeDasharray="2 5"
              />
              <text
                x={(chartX(band.from) + chartX(band.to)) / 2}
                y={PY0 - 10}
                textAnchor="middle"
                fontSize="11"
                fill="#64748b"
              >
                {band.label}
              </text>
            </motion.g>
          ))}

          <motion.path
            d={curveMain}
            fill="none"
            stroke="url(#curveGradient)"
            strokeWidth="3.5"
            strokeLinecap="round"
            filter="url(#curveGlow)"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 1.7, ease: 'easeInOut' }}
          />

          <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.2 }}>
            <line
              x1={chartX(-40)}
              x2={chartX(120)}
              y1={chartY(92)}
              y2={chartY(92)}
              stroke="#38bdf8"
              strokeWidth="1.2"
              strokeDasharray="4 6"
              opacity="0.45"
            />
            <text x={chartX(-37)} y={chartY(92) - 8} fontSize="11" fill="#7dd3fc">
              L = 92 · 技能上限
            </text>
            <line
              x1={chartX(50)}
              x2={chartX(50)}
              y1={chartY(0)}
              y2={chartY(46)}
              stroke="#22d3ee"
              strokeWidth="1.2"
              strokeDasharray="4 6"
              opacity="0.45"
            />
            <text x={chartX(50) + 10} y={chartY(46) + 22} fontSize="11" fill="#67e8f9">
              t₀ = 50 · 快速增长期
            </text>
          </motion.g>

          <motion.circle
            cx={chartX(50)}
            cy={chartY(46)}
            r="5.5"
            fill="#22d3ee"
            stroke="#020617"
            strokeWidth="2"
            initial={{ r: 0, opacity: 0 }}
            animate={{ r: 5.5, opacity: 1 }}
            transition={{ delay: 1.55, type: 'spring', stiffness: 280, damping: 15 }}
          />
          <motion.circle
            cx={chartX(50)}
            cy={chartY(46)}
            r="6"
            fill="none"
            stroke="#22d3ee"
            strokeWidth="1.5"
            initial={{ r: 6, opacity: 0.7 }}
            animate={{ r: 22, opacity: 0 }}
            transition={{ delay: 1.8, duration: 2.2, repeat: Infinity, ease: 'easeOut' }}
          />
        </>
      )}

      {/* Step 2: culling judgement */}
      {step === 2 && (
        <>
          <motion.rect
            x={PX0}
            y={chartY(58)}
            width={PX1 - PX0}
            height={PY1 - chartY(58)}
            fill="url(#dangerGradient)"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.6, duration: 0.7 }}
          />
          <motion.text
            x={PX1 - 12}
            y={PY1 - 14}
            textAnchor="end"
            fontSize="11"
            fill="#fca5a5"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 1 }}
          >
            斩杀区 · S(t) 低于 AI 线
          </motion.text>

          {/* AI line */}
          <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.45 }}>
            <line
              x1={PX0}
              x2={PX1}
              y1={chartY(58)}
              y2={chartY(58)}
              stroke="#f87171"
              strokeWidth="2"
              strokeDasharray="10 6"
            />
            <text x={PX1 - 4} y={chartY(58) - 9} textAnchor="end" fontSize="11" fontWeight="600" fill="#fca5a5">
              S_AI = 58 · AI 能力线
            </text>
          </motion.g>

          {/* T = 80 window */}
          <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.9 }}>
            <line
              x1={chartX(80)}
              x2={chartX(80)}
              y1={PY0}
              y2={PY1}
              stroke="#94a3b8"
              strokeWidth="1.2"
              strokeDasharray="5 6"
              opacity="0.55"
            />
            <text x={chartX(80) + 7} y={PY0 + 14} fontSize="11" fill="#94a3b8">
              T = 80 · 时间阈值
            </text>
          </motion.g>

          {/* Capped learner */}
          <motion.path
            d={curveLow}
            fill="none"
            stroke="#fb923c"
            strokeWidth="2.4"
            strokeDasharray="7 6"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 1.25, duration: 0.5 }}
          />
          <motion.text
            x={PX1 - 10}
            y={chartY(52) + 30}
            textAnchor="end"
            fontSize="10.5"
            fill="#fdba74"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 1.55 }}
          >
            L = 52 ≤ S_AI · 上限不足
          </motion.text>

          {/* Main learner */}
          <motion.path
            d={curveMain}
            fill="none"
            stroke="url(#curveGradient)"
            strokeWidth="3.5"
            strokeLinecap="round"
            filter="url(#curveGlow)"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 1.5, ease: 'easeInOut' }}
          />

          <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.6 }}>
            <line
              x1={chartX(tCross58)}
              x2={chartX(tCross58)}
              y1={chartY(58)}
              y2={PY1}
              stroke="#fbbf24"
              strokeWidth="1.2"
              strokeDasharray="3 4"
              opacity="0.6"
            />
            <text
              x={chartX(tCross58) - 10}
              y={chartY(58) - 12}
              textAnchor="end"
              fontSize="11"
              fill="#fde68a"
            >
              t_cross ≈ {tCross58.toFixed(1)}
            </text>
          </motion.g>
          <motion.circle
            cx={chartX(tCross58)}
            cy={chartY(58)}
            r="5.5"
            fill="#fbbf24"
            stroke="#020617"
            strokeWidth="2.5"
            initial={{ r: 0, opacity: 0 }}
            animate={{ r: 5.5, opacity: 1 }}
            transition={{ delay: 1.65, type: 'spring', stiffness: 280, damping: 16 }}
          />
          <motion.circle
            cx={chartX(tCross58)}
            cy={chartY(58)}
            r="6"
            fill="none"
            stroke="#fbbf24"
            strokeWidth="1.5"
            initial={{ r: 6, opacity: 0.7 }}
            animate={{ r: 22, opacity: 0 }}
            transition={{ delay: 1.9, duration: 2.2, repeat: Infinity, ease: 'easeOut' }}
          />
        </>
      )}

      {/* Step 3: three AI levels */}
      {step === 3 && (
        <>
          <motion.path
            d={curveMain}
            fill="none"
            stroke="url(#curveGradient)"
            strokeWidth="3.5"
            strokeLinecap="round"
            filter="url(#curveGlow)"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 1.5, ease: 'easeInOut' }}
          />
          {aiLevels.map((ai, index) => (
            <motion.g
              key={ai.sAi}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.65 + index * 0.35, duration: 0.4 }}
            >
              <motion.line
                x1={PX0}
                y1={chartY(ai.sAi)}
                y2={chartY(ai.sAi)}
                stroke={ai.color}
                strokeWidth="2"
                strokeDasharray="10 6"
                initial={{ x2: PX0 }}
                animate={{ x2: PX1 }}
                transition={{ delay: 0.65 + index * 0.35, duration: 0.9, ease: 'easeOut' }}
              />
              <text
                x={PX1 - 4}
                y={chartY(ai.sAi) - 9}
                textAnchor="end"
                fontSize="11"
                fontWeight="600"
                fill={ai.color}
              >
                S_AI = {ai.sAi} · {ai.short}
              </text>
            </motion.g>
          ))}

          {[
            { t: tCross34, s: 34, color: '#34d399', delay: 1.55 },
            { t: tCross58, s: 58, color: '#fbbf24', delay: 1.8 },
          ].map((p) => (
            <motion.circle
              key={p.s}
              cx={chartX(p.t)}
              cy={chartY(p.s)}
              r="5"
              fill="#020617"
              stroke={p.color}
              strokeWidth="2.6"
              initial={{ r: 0, opacity: 0 }}
              animate={{ r: 5, opacity: 1 }}
              transition={{ delay: p.delay, type: 'spring', stiffness: 280, damping: 16 }}
            />
          ))}
          <motion.text
            x={chartX(100)}
            y={chartY(95) + 32}
            textAnchor="middle"
            fontSize="11"
            fill="#fca5a5"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 1.95 }}
            style={{ paintOrder: 'stroke' }}
            stroke="#050a17"
            strokeWidth="4"
          >
            × 无法超越
          </motion.text>
        </>
      )}

      {/* Step 4: three types of survivors */}
      {step === 4 && (
        <>
          <motion.path
            d={buildCurve(92, 0.08, 50)}
            fill="none"
            stroke="#334155"
            strokeWidth="1.5"
            strokeDasharray="3 6"
            initial={{ opacity: 0 }}
            animate={{ opacity: 0.8 }}
            transition={{ delay: 0.2 }}
          />

          {/* Reference AI lines */}
          <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.35 }}>
            <line
              x1={PX0}
              x2={PX1}
              y1={chartY(58)}
              y2={chartY(58)}
              stroke="#fbbf24"
              strokeWidth="1.8"
              strokeDasharray="8 6"
              opacity="0.85"
            />
            <text x={PX1 - 4} y={chartY(58) - 8} textAnchor="end" fontSize="10.5" fill="#fbbf24">
              S_AI = 58
            </text>
            <line
              x1={PX0}
              x2={PX1}
              y1={chartY(95)}
              y2={chartY(95)}
              stroke="#f87171"
              strokeWidth="1.8"
              strokeDasharray="8 6"
              opacity="0.85"
            />
            <text x={PX0 + 4} y={chartY(95) - 8} textAnchor="start" fontSize="10.5" fill="#f87171">
              S_AI = 95
            </text>
            <line
              x1={chartX(80)}
              x2={chartX(80)}
              y1={PY0}
              y2={PY1}
              stroke="#94a3b8"
              strokeWidth="1.2"
              strokeDasharray="5 6"
              opacity="0.5"
            />
            <text x={chartX(80) + 7} y={PY0 - 10} fontSize="11" fill="#94a3b8">
              T = 80
            </text>
          </motion.g>

          {/* Smart learner */}
          <motion.path
            d={curveSmart}
            fill="none"
            stroke="#60a5fa"
            strokeWidth="3"
            strokeLinecap="round"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ delay: 0.65, duration: 1.3, ease: 'easeInOut' }}
          />
          {/* Early starter */}
          <motion.path
            d={curveEarly}
            fill="none"
            stroke="#34d399"
            strokeWidth="3"
            strokeLinecap="round"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ delay: 0.85, duration: 1.3, ease: 'easeInOut' }}
          />
          {/* Tenacious learner */}
          <motion.path
            d={curveTenacious}
            fill="none"
            stroke="#c084fc"
            strokeWidth="3"
            strokeLinecap="round"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ delay: 1.05, duration: 1.3, ease: 'easeInOut' }}
          />
          {/* Culled learner */}
          <motion.path
            d={curveCulled}
            fill="none"
            stroke="#f87171"
            strokeWidth="2.2"
            strokeDasharray="8 6"
            initial={{ opacity: 0 }}
            animate={{ opacity: 0.85 }}
            transition={{ delay: 1.35, duration: 0.5 }}
          />

          {/* Legend */}
          <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.5 }}>
            {[
              { label: '聪明的学习者 · k ↑', color: '#60a5fa' },
              { label: '笨鸟先飞 / 持续学习者 · t < 0', color: '#34d399' },
              { label: '顽强的学习者 · L ↑', color: '#c084fc' },
              { label: '被斩杀者 · 上限低、增长晚', color: '#f87171' },
            ].map((item, index) => {
              const lx = 84 + (index % 2) * 270;
              const ly = 56 + Math.floor(index / 2) * 21;
              return (
                <g key={item.label}>
                  <line x1={lx} x2={lx + 16} y1={ly} y2={ly} stroke={item.color} strokeWidth="3" strokeLinecap="round" />
                  <text x={lx + 24} y={ly + 4} fontSize="11" fill="#cbd5e1">
                    {item.label}
                  </text>
                </g>
              );
            })}
          </motion.g>
        </>
      )}
        </svg>
      </div>
      <div className="px-4 py-2 text-center font-mono text-[10px] text-slate-500 md:hidden">
        ← 左右滑动查看完整图表 →
      </div>
    </div>
  );
}

function MonteCarloChart() {
  return (
    <div>
      <div className="overflow-x-auto">
        <svg
          viewBox="0 0 800 450"
          className="h-auto w-full min-w-[700px]"
          role="img"
          aria-label="蒙特卡洛实验：AI 能力与斩杀人群比例"
        >
      <defs>
        <linearGradient id="mcLine" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stopColor="#fb7185" />
          <stop offset="100%" stopColor="#ef4444" />
        </linearGradient>
        <linearGradient id="mcArea" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#ef4444" stopOpacity="0.34" />
          <stop offset="100%" stopColor="#ef4444" stopOpacity="0.01" />
        </linearGradient>
        <radialGradient id="mcBg" cx="45%" cy="35%" r="75%">
          <stop offset="0%" stopColor="#0b1428" />
          <stop offset="100%" stopColor="#050a17" />
        </radialGradient>
        <filter id="mcGlow" x="-20%" y="-20%" width="140%" height="140%">
          <feGaussianBlur stdDeviation="3.5" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      <rect width="800" height="450" fill="url(#mcBg)" />

      {[0, 20, 40, 60, 80, 100].map((v) => (
        <g key={`my-${v}`}>
          <line
            x1={MX0}
            x2={MX1}
            y1={mcY(v)}
            y2={mcY(v)}
            stroke={v === 0 ? '#334155' : '#1e293b'}
            strokeWidth="1"
            strokeDasharray={v === 0 ? undefined : '3 6'}
          />
          <text x={MX0 - 10} y={mcY(v) + 4} textAnchor="end" fontSize="11" fill="#64748b">
            {v}%
          </text>
        </g>
      ))}
      {[0, 20, 40, 60, 80, 100].map((v) => (
        <g key={`mx-${v}`}>
          <line
            x1={mcX(v)}
            x2={mcX(v)}
            y1={MY0}
            y2={MY1}
            stroke={v === 0 ? '#334155' : '#1e293b'}
            strokeWidth="1"
            strokeDasharray={v === 0 ? undefined : '3 6'}
          />
          <text x={mcX(v)} y={MY1 + 18} textAnchor="middle" fontSize="11" fill="#64748b">
            {v}
          </text>
        </g>
      ))}
      <text x={(MX0 + MX1) / 2} y={430} textAnchor="middle" fontSize="12" fill="#94a3b8">
        AI 能力水平 S_AI
      </text>
      <text
        x={18}
        y={(MY0 + MY1) / 2}
        textAnchor="middle"
        fontSize="12"
        fill="#94a3b8"
        transform={`rotate(-90 18 ${(MY0 + MY1) / 2})`}
      >
        被斩杀人群占比
      </text>

      {/* 50% / 90% thresholds */}
      {[50, 90].map((v) => (
        <motion.g
          key={v}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.4, duration: 0.5 }}
        >
          <line
            x1={MX0}
            x2={MX1}
            y1={mcY(v)}
            y2={mcY(v)}
            stroke="#64748b"
            strokeWidth="1.3"
            strokeDasharray="5 6"
          />
          <text x={MX0 + 4} y={mcY(v) - 7} textAnchor="start" fontSize="10.5" fill="#94a3b8">
            {v}% 阈值
          </text>
        </motion.g>
      ))}

      {/* Key ticks 60 / 78 / 105 */}
      {mcThresholds.map((item, index) => (
        <motion.g
          key={item.s}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 1.5 + index * 0.2, duration: 0.4 }}
        >
          <line
            x1={mcX(item.s)}
            x2={mcX(item.s)}
            y1={mcY(item.rate)}
            y2={MY1}
            stroke="#f87171"
            strokeWidth="1"
            strokeDasharray="3 5"
            opacity="0.45"
          />
          <text
            x={mcX(item.s) + 4}
            y={MY1 - 8}
            textAnchor="start"
            fontSize="10"
            fontWeight="600"
            fill="#fca5a5"
            style={{ paintOrder: 'stroke' }}
            stroke="#050a17"
            strokeWidth="4"
          >
            {item.label}
          </text>
        </motion.g>
      ))}

      <motion.path
        d={cullingArea}
        fill="url(#mcArea)"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 1.1, duration: 0.7 }}
      />
      <motion.path
        d={cullingPath}
        fill="none"
        stroke="url(#mcLine)"
        strokeWidth="3.2"
        strokeLinecap="round"
        filter="url(#mcGlow)"
        initial={{ pathLength: 0, opacity: 0 }}
        animate={{ pathLength: 1, opacity: 1 }}
        transition={{ duration: 1.9, ease: 'easeInOut' }}
      />

      {/* Prototype points */}
      {cullingPrototypes.map((p, index) => (
        <g key={p.sAi}>
          <motion.circle
            cx={mcX(p.sAi)}
            cy={mcY(p.rate)}
            r="6"
            fill="none"
            stroke={p.color}
            strokeWidth="1.5"
            initial={{ r: 6, opacity: 0.8 }}
            animate={{ r: 22, opacity: 0 }}
            transition={{ delay: 2 + index * 0.25, duration: 2.2, repeat: Infinity, ease: 'easeOut' }}
          />
          <motion.circle
            cx={mcX(p.sAi)}
            cy={mcY(p.rate)}
            r="5.5"
            fill={p.color}
            stroke="#050a17"
            strokeWidth="2"
            initial={{ r: 0, opacity: 0 }}
            animate={{ r: 5.5, opacity: 1 }}
            transition={{ delay: 1.9 + index * 0.22, type: 'spring', stiffness: 280, damping: 16 }}
          />
          <motion.text
            x={p.sAi === 58 ? mcX(p.sAi) + 12 : mcX(p.sAi) - 10}
            y={p.sAi === 34 ? mcY(p.rate) - 12 : p.sAi === 58 ? mcY(p.rate) + 6 : mcY(p.rate) - 10}
            textAnchor={p.sAi === 58 ? 'start' : 'end'}
            fontSize="10.5"
            fontWeight="600"
            fill={p.color}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 2.15 + index * 0.22 }}
            style={{ paintOrder: 'stroke' }}
            stroke="#050a17"
            strokeWidth="4"
          >
            {p.short} {p.sAi} → {p.rate}%
          </motion.text>
        </g>
      ))}
        </svg>
      </div>
      <div className="px-4 py-2 text-center font-mono text-[10px] text-slate-500 md:hidden">
        ← 左右滑动查看完整图表 →
      </div>
    </div>
  );
}

function StepNarrative({ step }: { step: number }) {
  if (step === 0) {
    return (
      <>
        <span className="font-mono text-xs uppercase tracking-[0.25em] text-cyan-400">
          01 / 序幕 · 背景
        </span>
        <h3 className="mt-3 font-serif text-2xl font-bold leading-snug text-white sm:text-3xl">
          当 AI 开始写代码，
          <br />
          谁会被「斩杀」？
        </h3>
        <p className="mt-4 leading-relaxed text-slate-400">
          2025 年底，互联网兴起了「斩杀线」理论。一位经验丰富的程序员（i.e., 我本人）用 AI 工具做出了精美的个人网页，
          却发现自己完全无法理解 AI 写下的代码；甚至连最简单的修改文字都难以独立做到——在「网页制作」这项技能的学习中，他被斩杀了。
        </p>
        <div className="mt-5 rounded-xl border border-slate-800 bg-[#0f172a]/70 p-4">
          <div className="text-xs font-medium uppercase tracking-wider text-slate-500">Vibe Coding</div>
          <p className="mt-1.5 text-sm leading-relaxed text-slate-300">
            当结果触手可及，过程却变得陌生：这引出一个无法回避的问题——
            <span className="text-cyan-300"> 在 AI 时代，人的学习能力还跟得上吗？</span>
          </p>
        </div>
        <div className="mt-5 flex flex-wrap gap-2">
          {['2025 斩杀线', 'Vibe coding', '技能学习危机', 'AI vs 人类'].map((tag) => (
            <span
              key={tag}
              className="rounded-full border border-slate-700 bg-slate-900/70 px-3 py-1 text-xs text-slate-400"
            >
              {tag}
            </span>
          ))}
        </div>
      </>
    );
  }

  if (step === 1) {
    return (
      <>
        <span className="font-mono text-xs uppercase tracking-[0.25em] text-cyan-400">
          02 / 模型 · 学习曲线
        </span>
        <h3 className="mt-3 font-serif text-2xl font-bold leading-snug text-white sm:text-3xl">
          把学习，写成一条
          <span className="text-gradient"> S 型曲线</span>
        </h3>
        <p className="mt-4 leading-relaxed text-slate-400">
          学习不是线性的。技能增长通常会经历慢启动、快速增长、平台期三个阶段，可以用一条
          Logistic 曲线来描述。
        </p>
        <div className="my-5 overflow-x-auto rounded-xl border border-cyan-400/20 bg-[#07101f]/90 px-4 py-4 text-center">
          <div className="whitespace-nowrap font-mono text-base text-cyan-200 sm:text-lg">
            S(t) = L / [1 + exp(−k(t − t₀))]
          </div>
        </div>
        <div className="space-y-3">
          {[
            { symbol: 'L', name: '技能上限', desc: '一个人这条学习曲线最终能达到的高度', color: '#38bdf8' },
            { symbol: 'k', name: '学习速度（聪明程度）', desc: '曲线越陡，成长越快、越早越线', color: '#22d3ee' },
            { symbol: 't₀', name: '进入快速增长期的时间', desc: '越早进入状态，越早开始积累', color: '#a78bfa' },
          ].map((item) => (
            <div key={item.symbol} className="flex items-start gap-3 rounded-lg border border-slate-800 bg-[#0f172a]/70 p-3.5">
              <span
                className="flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-lg font-mono text-sm font-bold"
                style={{ color: item.color, backgroundColor: `${item.color}18` }}
              >
                {item.symbol}
              </span>
              <div>
                <div className="text-sm font-semibold text-white">{item.name}</div>
                <div className="mt-0.5 text-xs leading-relaxed text-slate-400">{item.desc}</div>
              </div>
            </div>
          ))}
        </div>
      </>
    );
  }

  if (step === 2) {
    return (
      <>
        <span className="font-mono text-xs uppercase tracking-[0.25em] text-cyan-400">
          03 / 判定 · 斩杀线
        </span>
        <h3 className="mt-3 font-serif text-2xl font-bold leading-snug text-white sm:text-3xl">
          什么时候，一个人会被
          <span className="text-red-400"> AI 斩杀</span>？
        </h3>
        <p className="mt-4 leading-relaxed text-slate-400">
          给学习曲线加一条 AI 能力线 S_AI（例如最强 AI 能力的一半）。如果学习者的上限 L
          始终够不到这条线，或在时间阈值 T = 80 前仍无法超越 AI，就被判定为「被斩杀」。
        </p>
        <div className="my-5 rounded-xl border border-red-500/25 bg-red-500/5 p-4">
          <div className="flex items-center gap-2 text-xs font-semibold tracking-wider text-red-300">
            <AlertTriangle className="h-4 w-4" />
            斩杀判定
          </div>
          <div className="mt-3 space-y-2 font-mono text-sm">
            <div className="flex items-center justify-between gap-3 rounded-lg bg-black/30 px-3 py-2 text-slate-200">
              <span>L ≤ S_AI</span>
              <span className="font-sans text-xs text-slate-500">上限不足</span>
            </div>
            <div className="text-center font-sans text-[11px] text-slate-600">— 或 —</div>
            <div className="flex items-center justify-between gap-3 rounded-lg bg-black/30 px-3 py-2 text-slate-200">
              <span>t_cross &gt; 80</span>
              <span className="font-sans text-xs text-slate-500">来不及超越</span>
            </div>
          </div>
        </div>
        <div className="space-y-2 text-sm leading-relaxed text-slate-400">
          <p>
            <span className="font-mono text-xs text-cyan-300">
              t_cross = t₀ − ln(L / S_AI − 1) / k
            </span>
          </p>
          <p>
            L 也被称为<span className="text-slate-200">「持续性上限」</span>：如果上限 L 低于 AI
            线，再努力也无法越线。
          </p>
        </div>
      </>
    );
  }

  if (step === 3) {
    return (
      <>
        <span className="font-mono text-xs uppercase tracking-[0.25em] text-cyan-400">
          04 / 变量 · AI 能力水平
        </span>
        <h3 className="mt-3 font-serif text-2xl font-bold leading-snug text-white sm:text-3xl">
          同一条学习曲线，
          <br />
          AI 线越高，越难越过
        </h3>
        <p className="mt-4 leading-relaxed text-slate-400">
          当 S_AI 从 34 抬升到 58 再到 95，越线点越来越晚，甚至永远无法越线。
          当 AI 接近人类技能上限，生存者迅速减少。
        </p>
        <div className="mt-5 space-y-3">
          {aiLevels.map((item, index) => (
            <motion.div
              key={item.sAi}
              initial={{ opacity: 0, x: 18 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.25 + index * 0.15, duration: 0.45 }}
              className={`rounded-xl border ${item.border} ${item.bg} p-4`}
            >
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="text-xs font-medium text-slate-400">{item.note.split(' · ')[0]}</div>
                  <div className="mt-1 font-mono text-sm font-semibold" style={{ color: item.color }}>
                    S_AI = {item.sAi} · {item.short}
                  </div>
                </div>
                <div className="text-right">
                  <div className="font-mono text-2xl font-bold leading-none" style={{ color: item.color }}>
                    {item.rate}%
                  </div>
                  <div className="mt-1.5 text-[11px] text-slate-500">被斩杀</div>
                </div>
              </div>
              <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-slate-800">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${item.rate}%` }}
                  transition={{ delay: 0.45 + index * 0.18, duration: 0.9, ease: 'easeOut' }}
                  className="h-full rounded-full"
                  style={{ backgroundColor: item.color }}
                />
              </div>
              <div className="mt-2 text-xs leading-relaxed text-slate-400">{item.note.split(' · ')[1]}</div>
            </motion.div>
          ))}
        </div>
      </>
    );
  }

  if (step === 4) {
    return (
      <>
        <span className="font-mono text-xs uppercase tracking-[0.25em] text-cyan-400">
          05 / 破局 · 三类生存者
        </span>
        <h3 className="mt-3 font-serif text-2xl font-bold leading-snug text-white sm:text-3xl">
          穿越斩杀线的
          <span className="text-gradient"> 三种方式</span>
        </h3>
        <p className="mt-4 leading-relaxed text-slate-400">
          同一条学习曲线，改变参数就能改写结局。三类典型生存者，对应三种学习策略：
        </p>
        <div className="mt-5 space-y-3">
          {[
            {
              key: 'k ↑',
              title: '聪明的学习者',
              desc: '提高 k：学习更快，让首次超越 AI 的时间提前。',
              color: '#60a5fa',
            },
            {
              key: 't < 0',
              title: '笨鸟先飞者 / 持续学习者',
              desc: '提前开始：用额外练习时间换取更早越线（PPT 示例中提前 40 单位时间）。',
              color: '#34d399',
            },
            {
              key: 'L ↑',
              title: '顽强的学习者',
              desc: '能容忍更高的 S_AI 线：用更高的技能上限，越过更强的 AI。',
              color: '#c084fc',
            },
          ].map((item, index) => (
            <motion.div
              key={item.title}
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.25 + index * 0.14, duration: 0.45 }}
              className="flex items-start gap-3 rounded-xl border border-slate-800 bg-[#0f172a]/70 p-4"
            >
              <span
                className="flex h-9 w-12 flex-shrink-0 items-center justify-center rounded-lg font-mono text-xs font-bold"
                style={{ color: item.color, backgroundColor: `${item.color}1a` }}
              >
                {item.key}
              </span>
              <div>
                <div className="text-sm font-semibold text-white">{item.title}</div>
                <div className="mt-1 text-xs leading-relaxed text-slate-400">{item.desc}</div>
              </div>
            </motion.div>
          ))}
          <div className="flex items-center gap-3 rounded-lg border border-red-500/15 bg-red-500/5 px-4 py-2.5 text-xs text-slate-500">
            <span className="h-1.5 w-1.5 rounded-full bg-red-400" />
            被斩杀者：上限低、增长晚——既越不过 AI 线，也等不到窗口。
          </div>
        </div>
      </>
    );
  }

  return (
    <>
      <span className="font-mono text-xs uppercase tracking-[0.25em] text-cyan-400">
        06 / 验证 · 蒙特卡洛实验
      </span>
      <h3 className="mt-3 font-serif text-2xl font-bold leading-snug text-white sm:text-3xl">
        当 AI 越来越强，
        <br />
        多少人来不及超越？
      </h3>
      <p className="mt-4 leading-relaxed text-slate-400">
        随机生成 N = 500 个学习者，计算每个 S_AI 下在 T = 80 前无法越线（或上限不足）的比例，
        得到连续斩杀率曲线。
      </p>
      <div className="my-5 grid grid-cols-3 gap-2">
        {[
          { value: '60', text: '首次超过 50%' },
          { value: '78', text: '首次超过 90%' },
          { value: '105', text: '模拟群体达 100%' },
        ].map((item, index) => (
          <motion.div
            key={item.value}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.3 + index * 0.15 }}
            className="rounded-xl border border-red-500/20 bg-red-500/5 p-3 text-center"
          >
            <div className="font-mono text-xl font-bold text-red-300">{item.value}</div>
            <div className="mt-1 text-[10px] leading-tight text-slate-400">{item.text}</div>
          </motion.div>
        ))}
      </div>
      <div className="rounded-xl border border-slate-800 bg-[#0f172a]/70 p-4">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">模拟设定</div>
        <div className="mt-2 space-y-1 font-mono text-xs leading-relaxed text-slate-400">
          <div>N = 500 · seed = 42 · T = 80</div>
          <div>L ~ N(70, 13²)</div>
          <div>k ~ N(0.08, 0.03²)</div>
          <div>t₀ ~ N(50, 15²)</div>
        </div>
      </div>
      <p className="mt-4 text-xs leading-relaxed text-slate-500">
        来源：AI-Killing/AIculting.py · N = 500、seed = 42、T = 80 的示意性模拟；
        斩杀率为模型输出，非实证统计。
      </p>
    </>
  );
}

export function WhyAiOcean() {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const lastStep = stepMeta.length - 1;

  useEffect(() => {
    if (!playing) return;
    if (step === lastStep) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(() => {
      setStep((current) => Math.min(current + 1, lastStep));
    }, 6500);
    return () => clearTimeout(timer);
  }, [playing, step, lastStep]);

  const goToStep = (next: number) => {
    setPlaying(false);
    setStep(Math.max(0, Math.min(lastStep, next)));
  };

  const togglePlay = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (step === lastStep) {
      setStep(0);
    }
    setPlaying(true);
  };

  const next = () => {
    setPlaying(false);
    if (step === lastStep) {
      setStep(0);
    } else {
      setStep(step + 1);
    }
  };

  const prev = () => {
    setPlaying(false);
    setStep(Math.max(0, step - 1));
  };

  return (
    <section id="why-aio" className="relative overflow-hidden bg-[#020617] py-24">
      {/* Background decorations */}
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_20%_20%,rgba(34,211,238,0.08),transparent_45%)]" />
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_80%_60%,rgba(59,130,246,0.08),transparent_45%)]" />
      <div
        className="absolute inset-0 opacity-[0.16]"
        style={{
          backgroundImage:
            'linear-gradient(rgba(148,163,184,0.32) 1px, transparent 1px), linear-gradient(90deg, rgba(148,163,184,0.32) 1px, transparent 1px)',
          backgroundSize: '56px 56px',
          maskImage: 'radial-gradient(ellipse at center, black 30%, transparent 75%)',
          WebkitMaskImage: 'radial-gradient(ellipse at center, black 30%, transparent 75%)',
        }}
      />

      <div className="relative mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="mb-12 text-center">
          <ScrollReveal>
            <span className="inline-flex items-center gap-2 rounded-full border border-cyan-400/20 bg-cyan-400/10 px-3 py-1 text-sm font-medium text-cyan-400">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-cyan-400" />
              为什么要学习 AI 海洋学 · WHY AI OCEANOGRAPHY
            </span>
          </ScrollReveal>
          <ScrollReveal delay={0.1}>
            <h2 className="mt-4 mb-4 font-serif text-3xl font-bold text-white sm:text-4xl">
              AI 时代，你会被<span className="text-gradient"> 斩杀线 </span>拦下吗？
            </h2>
          </ScrollReveal>
          <ScrollReveal delay={0.2}>
            <p className="mx-auto max-w-2xl leading-relaxed text-slate-400">
              一个关于学习、AI 与时间窗口的理论模型——用六个步骤，看懂为什么现在就要开始学习 AI 海洋学。
            </p>
          </ScrollReveal>
        </div>

        {/* Step navigator */}
        <ScrollReveal delay={0.2}>
          <div className="mb-6 overflow-x-auto pb-2">
            <div className="flex min-w-[760px] gap-2">
              {stepMeta.map((item, index) => {
                const active = index === step;
                const done = index < step;
                return (
                  <button
                    key={item.short}
                    type="button"
                    onClick={() => goToStep(index)}
                    className={`group relative flex-1 rounded-xl border px-3 py-2.5 text-left transition-all duration-300 ${
                      active
                        ? 'border-cyan-400/50 bg-cyan-400/10 shadow-[0_0_25px_rgba(34,211,238,0.12)]'
                        : done
                          ? 'border-slate-700/80 bg-slate-900/50 hover:border-slate-600'
                          : 'border-slate-800 bg-[#0b1224]/50 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className={`font-mono text-[10px] ${
                          active ? 'text-cyan-300' : done ? 'text-cyan-500/70' : 'text-slate-600'
                        }`}
                      >
                        {String(index + 1).padStart(2, '0')}
                      </span>
                      <span
                        className={`text-xs font-medium sm:text-sm ${
                          active ? 'text-white' : done ? 'text-slate-300' : 'text-slate-500'
                        }`}
                      >
                        {item.short}
                      </span>
                    </div>
                    {active && (
                      <motion.div
                        layoutId="why-aio-step-bar"
                        className="absolute inset-x-3 bottom-0 h-0.5 rounded-full bg-cyan-400"
                      />
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        </ScrollReveal>

        {/* Main interactive panel */}
        <ScrollReveal delay={0.25}>
          <div className="relative overflow-hidden rounded-3xl border border-slate-800/90 bg-[#060b18]/90 shadow-2xl shadow-black/40">
            <div className="flex items-center justify-between border-b border-slate-800/80 px-5 py-3">
              <div className="flex items-center gap-3 font-mono text-[11px] uppercase tracking-[0.2em] text-slate-500">
                <Terminal className="h-3.5 w-3.5 text-cyan-400" />
                <span>
                  {String(step + 1).padStart(2, '0')} / {String(stepMeta.length).padStart(2, '0')} ·{' '}
                  {stepMeta[step].label}
                </span>
              </div>
              <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-cyan-400/70">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-cyan-400" />
                {playing ? 'auto playing' : 'interactive model'}
              </div>
            </div>

            <div className="grid gap-8 p-5 sm:p-8 lg:grid-cols-[1.15fr_0.85fr] lg:items-center">
              {/* Visual */}
              <AnimatePresence mode="wait">
                <motion.div
                  key={step}
                  initial={{ opacity: 0, y: 14 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  transition={{ duration: 0.32, ease: 'easeOut' }}
                  className="overflow-hidden rounded-2xl border border-slate-800/80 bg-[#050a17]"
                >
                  {step === 0 ? (
                    <TerminalScene />
                  ) : step <= 4 ? (
                    <CullingChart step={step} />
                  ) : (
                    <MonteCarloChart />
                  )}
                </motion.div>
              </AnimatePresence>

              {/* Narrative */}
              <AnimatePresence mode="wait">
                <motion.div
                  key={step}
                  initial={{ opacity: 0, x: 18 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: -12 }}
                  transition={{ duration: 0.35, ease: 'easeOut' }}
                  className="min-h-[380px]"
                >
                  <StepNarrative step={step} />
                </motion.div>
              </AnimatePresence>
            </div>

            {/* Controls */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 px-5 py-4 sm:px-8">
              <Button
                variant="outline"
                size="sm"
                onClick={prev}
                disabled={step === 0}
                className="border-slate-700 bg-transparent text-slate-300 hover:bg-white/5 hover:text-white disabled:opacity-35"
              >
                <ArrowLeft className="mr-1.5 h-4 w-4" />
                上一步
              </Button>

              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={togglePlay}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-1.5 text-xs text-slate-300 transition-colors hover:border-cyan-400/40 hover:text-cyan-300"
                >
                  {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {playing ? '暂停演示' : '自动演示'}
                </button>
                <div className="flex items-center gap-1.5">
                  {stepMeta.map((item, index) => (
                    <button
                      key={item.short}
                      type="button"
                      aria-label={`跳转到第 ${index + 1} 步：${item.short}`}
                      onClick={() => goToStep(index)}
                      className={`h-1.5 rounded-full transition-all ${
                        index === step ? 'w-5 bg-cyan-400' : 'w-1.5 bg-slate-700 hover:bg-slate-500'
                      }`}
                    />
                  ))}
                </div>
              </div>

              <Button
                size="sm"
                onClick={next}
                className="bg-cyan-500 text-slate-950 hover:bg-cyan-400"
              >
                {step === lastStep ? (
                  <>
                    <RotateCcw className="mr-1.5 h-4 w-4" />
                    重新播放
                  </>
                ) : (
                  <>
                    下一步
                    <ArrowRight className="ml-1.5 h-4 w-4" />
                  </>
                )}
              </Button>
            </div>
          </div>
        </ScrollReveal>

        {/* Closing bridge */}
        <ScrollReveal delay={0.15}>
          <div className="relative mt-10 overflow-hidden rounded-2xl border border-cyan-400/20 bg-gradient-to-r from-cyan-500/10 via-blue-500/10 to-violet-500/10 p-6 text-center sm:p-8">
            <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-cyan-400/70 to-transparent" />
            <div className="mb-4 flex flex-wrap items-center justify-center gap-2 text-xs text-slate-400">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-400/20 bg-blue-400/10 px-3 py-1">
                <Sparkles className="h-3 w-3 text-blue-300" />
                提高 k · 掌握方法
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-400/20 bg-emerald-400/10 px-3 py-1">
                <Sparkles className="h-3 w-3 text-emerald-300" />
                提前 t₀ · 现在入场
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-violet-400/20 bg-violet-400/10 px-3 py-1">
                <Sparkles className="h-3 w-3 text-violet-300" />
                抬高 L · 物理 + AI
              </span>
            </div>
            <p className="font-serif text-xl font-bold text-white sm:text-2xl">
              窗口期还在——现在开始，你就是「笨鸟先飞者」
            </p>
            <p className="mx-auto mt-2 max-w-2xl text-sm leading-relaxed text-slate-400">
              与其在被 AI 改写后追赶，不如在最早期掌握它。这，就是我们要学习 AI 海洋学的原因。
            </p>
          </div>
        </ScrollReveal>
      </div>
    </section>
  );
}
