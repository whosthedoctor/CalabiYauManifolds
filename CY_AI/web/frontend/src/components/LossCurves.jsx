import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer,
  ScatterChart, Scatter, ZAxis, ReferenceLine
} from 'recharts'

const COLORS = {
  gen_loss:  '#8b5cf6',
  disc_loss: '#06b6d4',
  reward:    '#34d399',
}

// ─── Downsample ──────────────────────────────────────────────────────────────
// Recharts renders every point as a DOM element. At 2000 points × 4 charts
// the browser bogs down. Reduce to MAX_PTS keeping first, last, and every
// Nth sample so the curve shape is preserved but the DOM stays light.
const MAX_PTS = 300
function downsample(arr) {
  if (!arr || arr.length <= MAX_PTS) return arr ?? []
  const step = Math.ceil(arr.length / MAX_PTS)
  return arr.filter((_, i) => i % step === 0 || i === arr.length - 1)
}
// Downsample all parallel arrays together (keeps index alignment)
function dsParallel(arrays) {
  const len = arrays[0]?.length ?? 0
  if (len <= MAX_PTS) return arrays
  const step = Math.ceil(len / MAX_PTS)
  const keep = Array.from({ length: len }, (_, i) => i % step === 0 || i === len - 1)
  return arrays.map(a => a.filter((_, i) => keep[i]))
}

const tooltipStyle = {
  backgroundColor: '#0d1424',
  border: '1px solid #1a2a4a',
  borderRadius: 8,
  fontFamily: "'JetBrains Mono', monospace",
  fontSize: 11,
  color: '#e2e8f0'
}

// ─── Robust y-axis domain ────────────────────────────────────────────────────
// A single outlier spike (e.g. the 270k at iter=50) would compress every
// subsequent value into a 1-pixel band. We clip the visible domain to the
// [p2, p98] percentile range + 10% headroom, then count how many points fall
// outside so we can show "N spikes hidden" in the panel title.
function robustDomain(values, padFactor = 0.1) {
  if (!values.length) return ['auto', 'auto']
  const sorted = [...values].filter(Number.isFinite).sort((a, b) => a - b)
  if (!sorted.length) return ['auto', 'auto']
  const p = (pct) => sorted[Math.floor((pct / 100) * (sorted.length - 1))]
  const lo = p(2), hi = p(98)
  const pad = (hi - lo) * padFactor || Math.abs(hi) * padFactor || 1
  return [
    parseFloat((lo - pad).toFixed(2)),
    parseFloat((hi + pad).toFixed(2))
  ]
}

function countOutliers(values, domain) {
  return values.filter(v => Number.isFinite(v) && (v < domain[0] || v > domain[1])).length
}

function Panel({ title, children, badge }) {
  return (
    <div className="bg-panel border border-border rounded-xl p-5">
      <div className="flex items-center gap-2 mb-4">
        <h3 className="text-xs font-mono uppercase tracking-widest text-slate-500">{title}</h3>
        {badge && (
          <span className="text-xs font-mono text-amber-500/70 bg-amber-500/10 px-1.5 py-0.5 rounded">
            {badge}
          </span>
        )}
      </div>
      {children}
    </div>
  )
}

export default function LossCurves({ data }) {
  if (!data) return <EmptyState />

  const iters     = data.iterations    ?? []
  const genLoss   = data.gen_loss      ?? []
  const discLoss  = data.disc_loss     ?? []
  const reward    = data.reward        ?? []
  const manifolds = data.best_manifolds ?? []

  // Downsample all history arrays together before building chart points
  const [dsIters, dsGen, dsDisc, dsReward] = dsParallel([iters, genLoss, discLoss, reward])

  const lossPoints = dsIters.map((it, i) => ({
    iter:      it,
    gen_loss:  dsGen[i]  ?? 0,
    disc_loss: dsDisc[i] ?? 0,
  }))

  const rewardPoints = dsIters.map((it, i) => ({
    iter:   it,
    reward: dsReward[i] ?? 0,
  }))

  // Robust domains computed from FULL arrays (not downsampled) so outlier
  // detection is accurate even if a spike falls between downsampled points
  const genVals   = genLoss.filter(Number.isFinite)
  const discVals  = discLoss.filter(Number.isFinite)
  const rwVals    = reward.filter(Number.isFinite)
  const allLoss   = [...genVals, ...discVals]

  const lossDomain   = robustDomain(allLoss)
  const rewardDomain = robustDomain(rwVals)

  const hiddenLoss   = countOutliers(allLoss,  lossDomain)
  const hiddenReward = countOutliers(rwVals,   rewardDomain)

  // Hodge scatter
  const hodgeData = manifolds.map(m => ({
    x: m.h11, y: m.h21,
    reward: m.reward?.toFixed(2) ?? '—',
    sm: m.sm_candidate,
  }))

  return (
    <div className="grid gap-5 grid-cols-1 lg:grid-cols-2">

      {/* Loss curves */}
      <Panel
        title="Training Losses"
        badge={hiddenLoss > 0 ? `${hiddenLoss} spike${hiddenLoss > 1 ? 's' : ''} hidden` : null}
      >
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={lossPoints} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1a2a4a" />
            <XAxis dataKey="iter" stroke="#334155" tick={{ fontSize: 10, fontFamily: 'JetBrains Mono' }} />
            <YAxis
              stroke="#334155"
              tick={{ fontSize: 10, fontFamily: 'JetBrains Mono' }}
              width={55}
              domain={lossDomain}
              tickFormatter={v => v >= 1000 ? `${(v/1000).toFixed(1)}k` : v.toFixed(1)}
              allowDataOverflow
            />
            <Tooltip
              contentStyle={tooltipStyle}
              formatter={(v) => v.toFixed(3)}
            />
            <Legend wrapperStyle={{ fontSize: 11, fontFamily: 'JetBrains Mono' }} />
            <ReferenceLine y={0} stroke="#334155" strokeDasharray="2 4" />
            <Line dataKey="gen_loss"  stroke={COLORS.gen_loss}  dot={false} strokeWidth={1.5} name="Generator"      isAnimationActive={false} />
            <Line dataKey="disc_loss" stroke={COLORS.disc_loss} dot={false} strokeWidth={1.5} name="Discriminator"  isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Panel>

      {/* Reward curve */}
      <Panel
        title="Mean Reward per Batch"
        badge={hiddenReward > 0 ? `${hiddenReward} spike${hiddenReward > 1 ? 's' : ''} hidden` : null}
      >
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={rewardPoints} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1a2a4a" />
            <XAxis dataKey="iter" stroke="#334155" tick={{ fontSize: 10, fontFamily: 'JetBrains Mono' }} />
            <YAxis
              stroke="#334155"
              tick={{ fontSize: 10, fontFamily: 'JetBrains Mono' }}
              width={55}
              domain={rewardDomain}
              tickFormatter={v => v >= 1000 ? `${(v/1000).toFixed(1)}k` : v.toFixed(1)}
              allowDataOverflow
            />
            <Tooltip
              contentStyle={tooltipStyle}
              formatter={(v) => v.toFixed(3)}
            />
            <ReferenceLine y={0} stroke="#334155" strokeDasharray="2 4" />
            <Line dataKey="reward" stroke={COLORS.reward} dot={false} strokeWidth={1.5} name="Reward" isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Panel>

      {/* Hodge number scatter */}
      <Panel title="Hodge Number Scatter  (h¹¹ vs h²¹)">
        {hodgeData.length === 0
          ? <p className="text-slate-600 font-mono text-sm">No manifolds recorded yet.</p>
          : (() => {
              // Explicit domains so Recharts doesn't fail when one sub-group is empty
              const h11vals = hodgeData.map(d => d.x)
              const h21vals = hodgeData.map(d => d.y)
              const xMin = Math.max(0, Math.min(...h11vals) - 1)
              const xMax = Math.min(...h11vals) === Math.max(...h11vals)
                ? Math.max(...h11vals) + 1 : Math.max(...h11vals) + 1
              const yMin = Math.max(0, Math.min(...h21vals) - 1)
              const yMax = Math.max(...h21vals) + 1
              return (
                <ResponsiveContainer width="100%" height={240}>
                  <ScatterChart margin={{ top: 4, right: 8, bottom: 16, left: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1a2a4a" />
                    <XAxis
                      dataKey="x" name="h¹¹" type="number"
                      domain={[xMin, xMax]}
                      stroke="#334155"
                      tick={{ fontSize: 10, fontFamily: 'JetBrains Mono' }}
                      label={{ value: 'h¹¹', position: 'insideBottom', offset: -8, fill: '#64748b', fontSize: 10 }}
                    />
                    <YAxis
                      dataKey="y" name="h²¹" type="number"
                      domain={[yMin, yMax]}
                      stroke="#334155"
                      tick={{ fontSize: 10, fontFamily: 'JetBrains Mono' }}
                      label={{ value: 'h²¹', angle: -90, position: 'insideLeft', fill: '#64748b', fontSize: 10 }}
                    />
                    <ZAxis range={[20, 60]} />
                    <Tooltip
                      contentStyle={tooltipStyle}
                      content={({ payload }) => {
                        if (!payload?.length) return null
                        const d = payload[0]?.payload
                        if (!d) return null
                        return (
                          <div style={tooltipStyle} className="p-2 text-xs space-y-0.5">
                            <div>h¹¹ = {d.x}  h²¹ = {d.y}</div>
                            <div>χ = {2 * (d.x - d.y)}</div>
                            <div>reward = {d.reward}</div>
                            <div className={d.sm ? 'text-emerald-400' : 'text-slate-500'}>
                              {d.sm ? '✓ SM candidate' : '✗ not SM'}
                            </div>
                          </div>
                        )
                      }}
                    />
                    {/* Single Scatter with per-point fill avoids the empty-array domain bug */}
                    <Scatter
                      data={hodgeData}
                      isAnimationActive={false}
                      shape={(props) => {
                        const { cx, cy, payload } = props
                        return (
                          <circle
                            cx={cx} cy={cy} r={4}
                            fill={payload.sm ? '#34d399' : '#334155'}
                            fillOpacity={payload.sm ? 0.9 : 0.5}
                            stroke="none"
                          />
                        )
                      }}
                    />
                  </ScatterChart>
                </ResponsiveContainer>
              )
            })()
        }
      </Panel>

      {/* Reward component breakdown of best manifold */}
      <Panel title="Best Manifold — Reward Breakdown">
        <RewardBreakdown mf={manifolds[0]} />
      </Panel>

    </div>
  )
}

function RewardBreakdown({ mf }) {
  if (!mf) return <p className="text-slate-600 font-mono text-sm">No manifolds yet.</p>

  const components = [
    { label: 'Chiral (3-gen)',  value: mf.r_chiral,          color: '#8b5cf6' },
    { label: 'SU(5) bundle',    value: mf.r_su5,             color: '#06b6d4' },
    { label: 'Anomaly cancel',  value: mf.r_anomaly,          color: '#f59e0b' },
    { label: 'Kähler volume',   value: mf.r_kahler,           color: '#34d399' },
    { label: 'Yukawa (top)',    value: mf.r_yukawa,           color: '#ec4899' },
    { label: 'Bundle spread',   value: mf.r_bundle_spread,    color: '#fbbf24' },
    { label: 'Hodge diversity', value: mf.r_hodge_diversity,  color: '#60a5fa' },
    { label: 'Euler bound',     value: mf.r_euler,            color: '#64748b' },
  ]
  const total   = mf.reward ?? 0
  // Use the max absolute component value to normalise bars (avoids divide-by-zero)
  const maxAbs  = Math.max(...components.map(c => Math.abs(c.value ?? 0)), 1e-6)

  return (
    <div className="space-y-2">
      {components.map(({ label, value, color }) => {
        const v   = value ?? 0
        const pct = Math.abs(v) / maxAbs * 100
        return (
          <div key={label} className="flex items-center gap-3">
            <span className="font-mono text-xs text-slate-400 w-36 shrink-0">{label}</span>
            <div className="flex-1 h-2 bg-border rounded-full overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{ width: `${Math.min(pct, 100)}%`, background: color }}
              />
            </div>
            <span className="font-mono text-xs w-16 text-right tabular-nums" style={{ color }}>
              {v >= 0 ? '+' : ''}{v.toFixed(2)}
            </span>
          </div>
        )
      })}
      <div className="border-t border-border mt-3 pt-3 flex justify-between font-mono text-sm">
        <span className="text-slate-400">Total reward</span>
        <span className="text-cyan-400 font-semibold">{total.toFixed(3)}</span>
      </div>
    </div>
  )
}

function EmptyState() {
  return (
    <div className="flex items-center justify-center h-64 text-slate-600 font-mono text-sm">
      Waiting for training data…
    </div>
  )
}
