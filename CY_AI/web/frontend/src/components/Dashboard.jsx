import { useEffect, useRef, useState } from 'react'
import LossCurves     from './LossCurves'
import DatasetBrowser from './DatasetBrowser'
import ConfigEditor   from './ConfigEditor'
import JobControl     from './JobControl'

// ─── CY projection canvas ────────────────────────────────────────────────────
// Draws a real-time parametric projection of a Calabi-Yau cross-section.
// The shape evolves with h11/h21 from the best manifold found so far.
function CYCanvas({ h11 = 2, h21 = 1 }) {
  const ref = useRef(null)
  const animRef = useRef(null)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    let t = 0

    const draw = () => {
      const W = canvas.width, H = canvas.height
      ctx.clearRect(0, 0, W, H)

      const cx = W / 2, cy = H / 2
      const R  = Math.min(W, H) * 0.38
      // n and m parameterise the Lissajous-like figure responding to h11/h21
      const n  = 1 + (h11 % 5)
      const m  = 1 + (h21 % 4)

      // Outer glow
      const grd = ctx.createRadialGradient(cx, cy, R * 0.2, cx, cy, R * 1.1)
      grd.addColorStop(0, 'rgba(139,92,246,0.06)')
      grd.addColorStop(1, 'rgba(6,182,212,0)')
      ctx.fillStyle = grd
      ctx.fillRect(0, 0, W, H)

      // Draw 3 layered curves with phase offsets
      const layers = [
        { color: '#8b5cf6', alpha: 0.9, width: 1.5, phase: 0 },
        { color: '#06b6d4', alpha: 0.6, width: 1.0, phase: Math.PI / 3 },
        { color: '#a78bfa', alpha: 0.35, width: 0.6, phase: Math.PI / 1.5 },
      ]

      for (const { color, alpha, width, phase } of layers) {
        ctx.beginPath()
        ctx.strokeStyle = color
        ctx.globalAlpha = alpha
        ctx.lineWidth   = width

        const steps = 600
        for (let i = 0; i <= steps; i++) {
          const u  = (i / steps) * Math.PI * 2
          const x  = cx + R * Math.sin(n * u + t + phase) * Math.cos(u * 0.5)
          const y  = cy + R * Math.sin(m * u + t * 0.7 + phase) * Math.sin(u * 0.5)
          i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)
        }
        ctx.closePath()
        ctx.stroke()
      }

      ctx.globalAlpha = 1
      t += 0.008
      animRef.current = requestAnimationFrame(draw)
    }

    draw()
    return () => cancelAnimationFrame(animRef.current)
  }, [h11, h21])

  return (
    <canvas
      ref={ref}
      width={180}
      height={100}
      className="opacity-90"
    />
  )
}

// ─── Stat tile ───────────────────────────────────────────────────────────────
function Stat({ label, value, sub, accent = 'cyan' }) {
  const colors = {
    cyan:   'text-cyan-400',
    violet: 'text-violet-400',
    green:  'text-emerald-400',
    amber:  'text-amber-400',
  }
  return (
    <div className="bg-panel border border-border rounded-xl px-5 py-4 flex flex-col gap-1">
      <span className="text-xs text-slate-500 font-mono uppercase tracking-widest">{label}</span>
      <span className={`font-mono text-2xl font-semibold ${colors[accent]}`}>{value}</span>
      {sub && <span className="text-xs text-slate-600 font-mono">{sub}</span>}
    </div>
  )
}

// ─── Phase badge ─────────────────────────────────────────────────────────────
function PhaseBadge({ phase }) {
  return phase === 2
    ? <span className="px-2 py-0.5 rounded-full text-xs font-mono bg-violet-500/15 text-violet-300 border border-violet-500/30">GAN+RL</span>
    : <span className="px-2 py-0.5 rounded-full text-xs font-mono bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">RL only</span>
}

// ─── Connection dot ───────────────────────────────────────────────────────────
function ConnDot({ wsState }) {
  const cls = wsState === 'open'
    ? 'bg-emerald-400 animate-pulse'
    : wsState === 'connecting'
    ? 'bg-amber-400 animate-pulse'
    : 'bg-red-400'
  return <span className={`inline-block w-2 h-2 rounded-full ${cls}`} />
}

// ─── Tab bar ─────────────────────────────────────────────────────────────────
const TABS = ['Loss Curves', 'Manifold Browser', 'Config', 'Job Control']

// ─────────────────────────────────────────────────────────────────────────────
export default function Dashboard({ data, wsState }) {
  const [tab, setTab] = useState('Loss Curves')

  // Parse the nested status string if present
  const status = (() => {
    try {
      if (!data) return null
      return typeof data.status === 'string' ? JSON.parse(data.status) : data.status
    } catch { return null }
  })()

  const iter       = status?.iteration      ?? 0
  const bestReward = status?.best_reward    ?? 0
  const phase      = status?.phase          ?? 1
  const nSM        = status?.n_sm_candidates?? 0
  const running    = status?.is_running     ?? false
  const device     = status?.device        ?? '—'
  const bufSz      = status?.buffer_size    ?? 0

  // Best manifold for canvas
  const bestMf = data?.best_manifolds?.[0]
  const bh11   = bestMf?.h11 ?? 2
  const bh21   = bestMf?.h21 ?? 1

  return (
    <div className="min-h-screen bg-void text-white flex flex-col" style={{ fontFamily: "'Space Grotesk', sans-serif" }}>
      {/* ── Header ─────────────────────────────────────────────────────────── */}
      <header className="bg-panel border-b border-border flex items-center justify-between px-6 py-3">
        <div className="flex items-center gap-5">
          <CYCanvas h11={bh11} h21={bh21} />
          <div>
            <h1 className="text-xl font-semibold tracking-tight" style={{ fontFamily: "'Space Grotesk', sans-serif" }}>
              CY Neural Explorer
            </h1>
            <p className="text-xs text-slate-500 font-mono mt-0.5">
              Calabi–Yau Standard Model Search · {device}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-4">
          <PhaseBadge phase={phase} />
          <span className="text-xs font-mono text-slate-400 flex items-center gap-1.5">
            <ConnDot wsState={wsState} />
            {wsState === 'open' ? 'LIVE' : wsState.toUpperCase()}
          </span>
        </div>
      </header>

      {/* ── Stat row ───────────────────────────────────────────────────────── */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 px-6 pt-4">
        <Stat label="Iteration"      value={iter.toLocaleString()}               accent="cyan"   />
        <Stat label="Best Reward"    value={bestReward.toFixed(2)}               accent="violet"
              sub={`buffer: ${bufSz.toLocaleString()}`} />
        <Stat label="SM Candidates"  value={nSM.toLocaleString()}                accent="green"
              sub={bestMf ? `h¹¹=${bh11}  h²¹=${bh21}  χ=${bestMf.euler}` : '—'} />
        <Stat label="Running"        value={running ? 'YES' : 'IDLE'}
              accent={running ? 'green' : 'amber'} sub={`phase ${phase}`} />
      </div>

      {/* ── Tab bar ────────────────────────────────────────────────────────── */}
      <div className="flex gap-1 px-6 pt-5 border-b border-border mt-4">
        {TABS.map(t => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`px-4 py-2 text-sm font-mono rounded-t-lg transition-colors
              ${tab === t
                ? 'bg-panel border border-b-transparent border-border text-cyan-400'
                : 'text-slate-500 hover:text-slate-300'}`}
          >
            {t}
          </button>
        ))}
      </div>

      {/* ── Tab content ────────────────────────────────────────────────────── */}
      <main className="flex-1 p-6 overflow-auto">
        {tab === 'Loss Curves'      && <LossCurves     data={data} />}
        {tab === 'Manifold Browser' && <DatasetBrowser data={data} />}
        {tab === 'Config'           && <ConfigEditor   />}
        {tab === 'Job Control'      && <JobControl     status={status} />}
      </main>
    </div>
  )
}
