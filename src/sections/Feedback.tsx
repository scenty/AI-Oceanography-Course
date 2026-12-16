import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ScrollReveal } from '@/components/ScrollReveal';
import { getImagePath } from '@/lib/utils';
import {
  AlertTriangle,
  ShieldCheck,
  Gift,
  MessageSquareText,
  X,
  QrCode,
  Sparkles,
} from 'lucide-react';

const features = [
  {
    icon: ShieldCheck,
    title: '完全匿名',
    description: '不收集姓名、学号与联系方式，放心说出真实想法。',
    color: 'text-cyan-400',
    bg: 'bg-cyan-500/10',
  },
  {
    icon: MessageSquareText,
    title: '畅所欲言',
    description: '课程节奏、作业难度、讲解方式……吐槽与建议都欢迎。',
    color: 'text-blue-400',
    bg: 'bg-blue-500/10',
  },
  {
    icon: Gift,
    title: '隐藏奖励',
    description: '课后抽取一名同学送出神秘奖励，感谢你的认真反馈。',
    color: 'text-amber-400',
    bg: 'bg-amber-500/10',
  },
];

export function Feedback() {
  const [open, setOpen] = useState(false);
  const [hits, setHits] = useState(0);

  const openFeedback = () => {
    setHits((h) => h + 1);
    setOpen(true);
  };

  return (
    <section id="feedback" className="relative overflow-hidden bg-[#020617] py-24">
      {/* Background */}
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_20%_30%,rgba(34,211,238,0.1),transparent_45%)]" />
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_80%_70%,rgba(251,191,36,0.08),transparent_45%)]" />
      <div
        className="absolute inset-0 opacity-[0.18]"
        style={{
          backgroundImage:
            'linear-gradient(rgba(148,163,184,0.35) 1px, transparent 1px), linear-gradient(90deg, rgba(148,163,184,0.35) 1px, transparent 1px)',
          backgroundSize: '56px 56px',
          maskImage: 'radial-gradient(ellipse at center, black 35%, transparent 78%)',
          WebkitMaskImage: 'radial-gradient(ellipse at center, black 35%, transparent 78%)',
        }}
      />

      <div className="relative mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="mb-14 text-center">
          <ScrollReveal>
            <span className="inline-flex items-center gap-2 rounded-full border border-cyan-400/20 bg-cyan-400/10 px-3 py-1 text-sm font-medium text-cyan-400">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-cyan-400" />
              匿名通道 · ANONYMOUS FEEDBACK
            </span>
          </ScrollReveal>
          <ScrollReveal delay={0.1}>
            <h2 className="mt-4 mb-4 font-serif text-3xl font-bold text-white sm:text-4xl">
              把真实想法，敲进<span className="text-gradient"> 问号砖块</span>
            </h2>
          </ScrollReveal>
          <ScrollReveal delay={0.2}>
            <p className="mx-auto max-w-2xl leading-relaxed text-slate-400">
              每一块问号砖块里，都藏着一枚让课程升级的隐藏金币。
              扫描二维码或点击砖块，匿名留下你对本课程的建议与反馈。
            </p>
          </ScrollReveal>
        </div>

        <div className="grid items-center gap-12 lg:grid-cols-2">
          {/* Left: info */}
          <div className="space-y-6">
            <ScrollReveal delay={0.1}>
              <div className="relative overflow-hidden rounded-2xl border border-red-500/30 bg-red-500/10 p-6">
                <div className="absolute -right-8 -top-8 h-28 w-28 rounded-full bg-red-500/20 blur-2xl" />
                <div className="relative flex items-start gap-4">
                  <div className="flex h-11 w-11 flex-shrink-0 items-center justify-center rounded-xl border border-red-500/30 bg-red-500/15">
                    <AlertTriangle className="h-5 w-5 text-red-400" />
                  </div>
                  <div>
                    <h3 className="mb-1 text-lg font-bold text-red-300">
                      必须包含负面评价或建议！
                    </h3>
                    <p className="text-sm leading-relaxed text-slate-400">
                      真实比客套更有价值——课程哪里可以更好？直接说，我们会认真阅读每一条反馈。
                    </p>
                  </div>
                </div>
              </div>
            </ScrollReveal>

            <div className="space-y-4">
              {features.map((feature, index) => (
                <ScrollReveal key={feature.title} delay={0.15 + index * 0.08}>
                  <div className="flex items-start gap-4 rounded-2xl border border-slate-800 bg-[#0f172a]/70 p-5 transition-colors hover:border-cyan-400/30">
                    <div
                      className={`flex h-10 w-10 flex-shrink-0 items-center justify-center rounded-xl ${feature.bg}`}
                    >
                      <feature.icon className={`h-5 w-5 ${feature.color}`} />
                    </div>
                    <div>
                      <h3 className="mb-1 font-semibold text-white">{feature.title}</h3>
                      <p className="text-sm leading-relaxed text-slate-400">
                        {feature.description}
                      </p>
                    </div>
                  </div>
                </ScrollReveal>
              ))}
            </div>

            <ScrollReveal delay={0.4}>
              <div className="rounded-xl border border-slate-800 bg-black/50 px-4 py-3 font-mono text-xs text-slate-400">
                <span className="text-cyan-400">$</span> feedback --anonymous --course AIO2026
                <span className="ml-2 inline-block h-4 w-2 animate-pulse bg-cyan-400 align-middle" />
              </div>
            </ScrollReveal>
          </div>

          {/* Right: interactive question block + QR slip */}
          <ScrollReveal delay={0.2}>
            <div className="relative overflow-hidden rounded-3xl border border-cyan-400/20 bg-gradient-to-br from-[#0b1224] via-[#0f172a] to-[#020617] p-6 sm:p-8">
              <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-cyan-400/60 to-transparent" />
              <div className="mb-6 flex items-center justify-between font-mono text-[11px] uppercase tracking-[0.2em] text-slate-500">
                <span>// Question Block</span>
                <span className="text-cyan-400/80">feedback online</span>
              </div>

              {/* Mario question block */}
              <div className="flex flex-col items-center">
                <motion.button
                  type="button"
                  onClick={openFeedback}
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.92 }}
                  aria-label="打开匿名课程反馈纸条"
                  className="group relative block w-40 cursor-pointer select-none sm:w-48"
                >
                  <div className="absolute inset-0 -z-10 rounded-full bg-amber-400/25 blur-3xl transition-all duration-300 group-hover:bg-amber-400/40" />
                  <motion.div
                    key={hits}
                    initial={hits > 0 ? { y: -22, scale: 1.08 } : false}
                    animate={{ y: [0, -9, 0], scale: 1 }}
                    transition={
                      hits > 0
                        ? { duration: 0.55, ease: [0.165, 0.84, 0.44, 1] }
                        : { duration: 2.4, repeat: Infinity, ease: 'easeInOut' }
                    }
                  >
                    <img
                      src={getImagePath('images/feedback/mario-question-block.png')}
                      alt="马里奥问号砖块"
                      draggable={false}
                      className="w-full drop-shadow-[0_0_28px_rgba(251,191,36,0.45)]"
                    />
                  </motion.div>
                  <Sparkles className="absolute -right-3 -top-3 h-5 w-5 text-amber-300 opacity-0 transition-opacity group-hover:opacity-100" />
                  <span className="pointer-events-none absolute -left-2 top-0 -translate-x-full rounded-md border border-amber-400/30 bg-[#0b1224]/90 px-2 py-1 font-mono text-[10px] text-amber-300 opacity-0 transition-opacity group-hover:opacity-100">
                    +1 COIN
                  </span>
                </motion.button>

                <p className="mt-3 text-center text-sm text-slate-400">
                  点击问号砖块，打开
                  <span className="text-cyan-400"> 匿名反馈纸条 </span>
                </p>
              </div>

              {/* Paper slip with QR */}
              <div className="relative mx-auto mt-8 max-w-sm -rotate-1 rounded-xl border border-white/70 bg-[#fbf7ec] p-5 pb-6 text-slate-900 shadow-2xl shadow-black/50 transition-transform duration-300 hover:rotate-0">
                <div className="absolute -top-3 left-1/2 h-6 w-24 -translate-x-1/2 rotate-2 rounded-sm bg-cyan-200/40 backdrop-blur-sm" />
                <div className="mb-3 flex items-center justify-between border-b border-dashed border-slate-300 pb-3">
                  <div className="flex items-center gap-2">
                    <QrCode className="h-4 w-4 text-slate-700" />
                    <span className="text-sm font-bold tracking-wide text-slate-800">
                      课程反馈纸条
                    </span>
                  </div>
                  <span className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                    AIO-2026
                  </span>
                </div>

                <button
                  type="button"
                  onClick={openFeedback}
                  className="group relative mx-auto block w-52 cursor-zoom-in rounded-lg bg-white p-3 shadow-inner ring-1 ring-slate-200 sm:w-60"
                  aria-label="放大匿名课程反馈二维码"
                >
                  <img
                    src={getImagePath('images/feedback/feedback-qr.png')}
                    alt="匿名课程反馈二维码"
                    draggable={false}
                    className="h-auto w-full"
                    style={{ imageRendering: 'pixelated' }}
                  />
                  <span className="pointer-events-none absolute inset-0 flex items-center justify-center rounded-lg bg-slate-900/55 text-xs font-medium text-white opacity-0 transition-opacity group-hover:opacity-100">
                    点击放大
                  </span>
                  <span className="pointer-events-none absolute -right-2 -top-2 -rotate-12 rounded-md border-2 border-red-500/80 px-2 py-0.5 text-xs font-bold tracking-widest text-red-500">
                    匿名
                  </span>
                </button>

                <p className="mt-4 text-center text-sm font-bold text-red-600">
                  必须包含负面评价或建议！
                </p>
                <p className="mt-1.5 text-center text-xs leading-relaxed text-slate-500">
                  微信扫一扫 · 匿名填写 · 无需登录
                  <br />
                  课后抽取一名同学获神秘奖励
                </p>
              </div>
            </div>
          </ScrollReveal>
        </div>
      </div>

      {/* Enlarged QR modal */}
      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-[70] flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
            onClick={() => setOpen(false)}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.88, y: 18 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.92, y: 10 }}
              transition={{ type: 'spring', stiffness: 320, damping: 24 }}
              onClick={(e) => e.stopPropagation()}
              className="relative w-full max-w-md overflow-hidden rounded-2xl border border-cyan-400/30 bg-[#0b1224] p-6 shadow-2xl shadow-cyan-500/10"
            >
              <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-cyan-400/80 to-transparent" />
              <button
                type="button"
                onClick={() => setOpen(false)}
                aria-label="关闭二维码"
                className="absolute right-4 top-4 rounded-lg p-1.5 text-slate-400 transition-colors hover:bg-white/10 hover:text-white"
              >
                <X className="h-5 w-5" />
              </button>

              <div className="mb-4 text-center">
                <span className="font-mono text-[11px] uppercase tracking-[0.25em] text-cyan-400">
                  Anonymous Feedback
                </span>
                <h3 className="mt-1 font-serif text-2xl font-bold text-white">
                  匿名课程反馈
                </h3>
              </div>

              <div className="mx-auto w-72 max-w-full rounded-xl bg-white p-4 shadow-[0_0_40px_rgba(34,211,238,0.15)] sm:w-80">
                <img
                  src={getImagePath('images/feedback/feedback-qr.png')}
                  alt="匿名课程反馈二维码"
                  className="h-auto w-full"
                  style={{ imageRendering: 'pixelated' }}
                />
              </div>

              <div className="mt-5 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-center">
                <p className="text-sm font-bold text-red-300">
                  必须包含负面评价或建议！
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  课后抽取一名同学获神秘奖励
                </p>
              </div>
              <p className="mt-4 text-center text-xs text-slate-500">
                使用微信或浏览器扫码即可匿名填写 · 不收集任何身份信息
              </p>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}
