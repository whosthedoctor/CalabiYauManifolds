import { useState, useEffect, useCallback } from 'react'
import { RefreshCw, Save, AlertCircle, CheckCircle } from 'lucide-react'

// ─── Parameter definitions ────────────────────────────────────────────────────
const PARAM_GROUPS = [
  {
    title: 'Manifold Geometry',
    params: [
      { key: 'latent_dim',    label: 'Latent dimension',         type: 'int',   min: 16,   max: 1024, step: 16,    tip: 'Size of the Generator input noise vector. Changing this resets ALL weights and optimizer state (same caveat as h¹¹/h²¹ max).' },
      { key: 'h11_max',       label: 'h¹¹ max',                 type: 'int',   min: 2,    max: 20,   step: 1,     tip: 'Maximum h^{1,1} Hodge number the generator can produce. Changing this resizes the network output layer, which resets ALL weights and optimizer state to fresh init (checkpoint on disk stays for the old shape and won\u2019t auto-load). Every other setting on this page now applies live without a reset.' },
      { key: 'h21_max',       label: 'h²¹ max',                 type: 'int',   min: 0,    max: 491,  step: 1,     tip: 'Maximum h^{2,1} Hodge number. Same weight-reset caveat as h¹¹ max.' },
      { key: 'i_scale',       label: 'Intersection scale',       type: 'float', min: 0.1,  max: 100,  step: 0.5,   tip: 'Multiplicative scale applied to the generator intersection number outputs.' },
      { key: 'bundle_scale',  label: 'Bundle scale',             type: 'float', min: 0.1,  max: 50,   step: 0.5,   tip: 'Scale of the 5 line-bundle integer outputs.' },
      { key: 'kahler_max',    label: 'Kähler modulus max',       type: 'float', min: 1,    max: 1000, step: 10,    tip: 'Maximum value of the Kähler moduli t^a.' },
    ]
  },
  {
    title: 'Training',
    params: [
      { key: 'batch_size',         label: 'Batch size',          type: 'int',   min: 8,    max: 512,  step: 8,     tip: 'Number of manifolds generated per step.' },
      { key: 'lr_gen',             label: 'Generator LR',        type: 'float', min: 1e-6, max: 0.01, step: 1e-5,  tip: 'Adam learning rate for the Generator.' },
      { key: 'lr_disc',            label: 'Discriminator LR',    type: 'float', min: 1e-6, max: 0.01, step: 1e-5,  tip: 'Adam learning rate for the Discriminator.' },
      { key: 'bootstrap_iters',    label: 'Bootstrap iterations',type: 'int',   min: 100,  max: 50000,step: 100,   tip: 'Iterations of Phase-1 (RL only) before GAN kicks in.' },
      { key: 'disc_steps_per_gen', label: 'Disc steps / gen step',type: 'int',  min: 1,    max: 10,   step: 1,     tip: 'How many discriminator updates per generator update (WGAN standard: 3–5).' },
    ]
  },
  {
    title: 'Loss Weights',
    params: [
      { key: 'lambda_gp',  label: 'λ gradient penalty',  type: 'float', min: 0.1,  max: 50,  step: 0.5,  tip: 'WGAN-GP coefficient. 10 is standard.' },
      { key: 'lambda_gan', label: 'λ GAN loss',          type: 'float', min: 0,    max: 5,   step: 0.05, tip: 'Weight of the adversarial (GAN) signal in the Generator total loss.' },
      { key: 'lambda_rl',  label: 'λ RL (reward) loss',  type: 'float', min: 0,    max: 10,  step: 0.1,  tip: 'Weight of the direct reward signal.' },
    ]
  },
  {
    title: 'Reward Weights',
    params: [
      { key: 'reward_w_chiral',  label: 'w chiral (3-gen)',  type: 'float', min: 0, max: 50, step: 0.5, tip: 'Weight of the chiral-generation reward (most important).' },
      { key: 'reward_w_su5',     label: 'w SU(5) bundle',    type: 'float', min: 0, max: 20, step: 0.5, tip: 'Penalty for SU(5) structure-group violation.' },
      { key: 'reward_w_anomaly', label: 'w anomaly cancel',  type: 'float', min: 0, max: 20, step: 0.5 },
      { key: 'reward_w_kahler',  label: 'w Kähler volume',   type: 'float', min: 0, max: 20, step: 0.5 },
      { key: 'reward_w_yukawa',  label: 'w Yukawa (top)',     type: 'float', min: 0, max: 20, step: 0.5 },
      { key: 'reward_w_euler',   label: 'w Euler bound',      type: 'float', min: 0, max: 10, step: 0.1 },
      { key: 'reward_w_bundle_spread', label: 'w bundle spread', type: 'float', min: 0, max: 10, step: 0.25,
        tip: 'Pushes bundle integers away from the degenerate B=0 trap, where SU(5)/anomaly are trivially satisfied but Yukawa is stuck at zero. Raise this if Yukawa reward stays near 0 in the breakdown panel.' },
      { key: 'bundle_spread_target', label: 'bundle spread target', type: 'float', min: 0.5, max: 50, step: 0.5,
        tip: 'Target mean-squared bundle magnitude. Higher values push bundle integers further from zero before the reward saturates.' },
    ]
  },
  {
    title: 'Diversity / Anti-Monoculture',
    params: [
      { key: 'lambda_diversity', label: 'λ diversity (full vector)', type: 'float', min: 0, max: 1, step: 0.01,
        tip: 'Batch-variance pressure over the ENTIRE raw output (~178 dims). Weak on its own for topology, since h11/h21 are only 2 of those dims — see the topology-scoped pair below.' },
      { key: 'lambda_novelty', label: 'λ novelty (full vector)', type: 'float', min: 0, max: 1, step: 0.01,
        tip: 'Distance-to-replay-buffer pressure over the full raw output.' },
      { key: 'lambda_topo_diversity', label: 'λ topology diversity', type: 'float', min: 0, max: 10, step: 0.1,
        tip: 'Batch-variance pressure on (h11,h21) ONLY, each normalized to ~[0,1] by its own max first (so h21\u2019s much larger raw range can\u2019t drown out h11). This is what actually stops the generator from collapsing onto a single Calabi-Yau topology while still varying bundle data underneath it. Raise this if the Hodge scatter plot shows one dot despite many SM candidates.' },
      { key: 'lambda_topo_novelty', label: 'λ topology novelty', type: 'float', min: 0, max: 10, step: 0.1,
        tip: 'Distance-to-replay-buffer pressure on (h11,h21) ONLY, normalized the same way as topology diversity above.' },
      { key: 'reward_w_hodge_prior', label: 'w hodge centrality prior', type: 'float', min: 0, max: 5, step: 0.1,
        tip: 'Per-sample prior nudging h11 toward h11_max/2, away from the range edges. NOT a diversity mechanism by itself — pairs with the topology-diversity terms above, doesn\u2019t replace them.' },
    ]
  },
  {
    title: 'Replay Buffer',
    params: [
      { key: 'replay_threshold', label: 'Buffer entry threshold', type: 'float', min: -100, max: 100, step: 0.5, tip: 'Minimum reward for a manifold to enter the replay buffer.' },
      { key: 'min_buffer_size',  label: 'Min buffer before GAN', type: 'int',   min: 32,   max: 10000, step: 32,  tip: 'Buffer must reach this size before Phase-2 starts.' },
      { key: 'max_buffer_size',  label: 'Max buffer size',       type: 'int',   min: 128,  max: 500000,step: 1000 },
    ]
  },
]

// ─────────────────────────────────────────────────────────────────────────────
function FieldRow({ def, value, onChange }) {
  const [showTip, setShowTip] = useState(false)
  return (
    <div className="flex items-center gap-3 py-2 border-b border-border/30 last:border-0">
      <div className="flex-1 min-w-0">
        <span className="text-sm text-slate-300">{def.label}</span>
        {def.tip && (
          <button
            onClick={() => setShowTip(v => !v)}
            className="ml-1.5 text-slate-600 hover:text-slate-400 transition-colors text-xs"
          >ⓘ</button>
        )}
        {showTip && (
          <p className="text-xs text-slate-500 mt-1 font-mono leading-relaxed">{def.tip}</p>
        )}
      </div>
      <input
        type="number"
        step={def.step}
        min={def.min}
        max={def.max}
        value={value ?? ''}
        onChange={e => {
          const v = def.type === 'int' ? parseInt(e.target.value) : parseFloat(e.target.value)
          onChange(def.key, isNaN(v) ? value : v)
        }}
        className="w-28 bg-void border border-border rounded-lg px-3 py-1.5
                   font-mono text-sm text-cyan-300 outline-none text-right
                   focus:border-cyan-500/50 transition-colors"
      />
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
export default function ConfigEditor() {
  const [cfg,     setCfg]     = useState(null)
  const [edited,  setEdited]  = useState({})
  const [status,  setStatus]  = useState(null)   // null | 'saving' | 'ok' | 'error'
  const [errMsg,  setErrMsg]  = useState('')
  const [loading, setLoading] = useState(true)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const r = await fetch('/api/config')
      const j = await r.json()
      setCfg(j)
      setEdited({})
    } catch (e) {
      setErrMsg('Cannot reach C++ server: ' + e.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const merged = { ...(cfg ?? {}), ...edited }

  const handleChange = (key, val) => {
    setEdited(prev => ({ ...prev, [key]: val }))
  }

  const save = async () => {
    setStatus('saving')
    try {
      const r = await fetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(merged)
      })
      const j = await r.json()
      if (j.ok) {
        setStatus('ok')
        setCfg(merged)
        setEdited({})
        setTimeout(() => setStatus(null), 2500)
      } else {
        setStatus('error')
        setErrMsg(j.error ?? 'Unknown error')
      }
    } catch (e) {
      setStatus('error')
      setErrMsg(e.message)
    }
  }

  if (loading) return (
    <div className="flex items-center justify-center h-48 text-slate-600 font-mono text-sm">
      Loading config…
    </div>
  )

  return (
    <div className="max-w-2xl space-y-5">
      {/* Save bar */}
      <div className="flex items-center gap-3">
        <button
          onClick={save}
          disabled={status === 'saving' || Object.keys(edited).length === 0}
          className="flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-mono
                     bg-violet-600 hover:bg-violet-500 disabled:opacity-40
                     disabled:cursor-not-allowed transition-colors"
        >
          <Save size={14} />
          {status === 'saving' ? 'Saving…' : `Save${Object.keys(edited).length ? ` (${Object.keys(edited).length} changed)` : ''}`}
        </button>
        <button
          onClick={load}
          className="flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-mono
                     border border-border text-slate-400 hover:text-slate-200 hover:border-slate-500 transition-colors"
        >
          <RefreshCw size={13} /> Reload
        </button>
        {status === 'ok' && (
          <span className="flex items-center gap-1.5 text-emerald-400 text-sm font-mono">
            <CheckCircle size={14} /> Queued for reload
          </span>
        )}
        {status === 'error' && (
          <span className="flex items-center gap-1.5 text-red-400 text-sm font-mono">
            <AlertCircle size={14} /> {errMsg}
          </span>
        )}
        <span className="ml-auto text-xs font-mono text-slate-600">
          Changes take effect between training iterations.
          <br/>Warning: changing h11_max or latent_dim resets all networks.
        </span>
      </div>

      {/* Groups */}
      {PARAM_GROUPS.map(({ title, params }) => (
        <div key={title} className="bg-panel border border-border rounded-xl overflow-hidden">
          <div className="px-4 py-3 border-b border-border bg-void/50">
            <h3 className="text-xs font-mono uppercase tracking-widest text-slate-500">{title}</h3>
          </div>
          <div className="px-4 py-2">
            {params.map(def => (
              <FieldRow
                key={def.key}
                def={def}
                value={merged[def.key]}
                onChange={handleChange}
              />
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}
