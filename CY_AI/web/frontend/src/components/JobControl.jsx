import { useState, useEffect } from 'react'
import { Play, Pause, Square, RotateCcw, Cpu, Database, Zap, Save } from 'lucide-react'

async function sendControl(command) {
  const r = await fetch('/api/control', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ command })
  })
  return r.json()
}

async function sendSave() {
  const r = await fetch('/api/checkpoint/save', { method: 'POST' })
  return r.json()
}

function CtrlButton({ onClick, icon: Icon, label, color, disabled }) {
  const colors = {
    green:  'bg-emerald-600  hover:bg-emerald-500  border-emerald-500',
    amber:  'bg-amber-600   hover:bg-amber-500   border-amber-500',
    red:    'bg-red-700     hover:bg-red-600     border-red-600',
    slate:  'bg-slate-700   hover:bg-slate-600   border-slate-600',
    violet: 'bg-violet-700  hover:bg-violet-600  border-violet-500',
  }
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className={`flex items-center gap-2.5 px-5 py-3 rounded-xl font-mono text-sm
                  border transition-all disabled:opacity-30 disabled:cursor-not-allowed
                  ${colors[color]}`}
    >
      <Icon size={16} />
      {label}
    </button>
  )
}

function InfoRow({ icon: Icon, label, value, accent }) {
  const accents = { cyan:'text-cyan-400', violet:'text-violet-400', green:'text-emerald-400', amber:'text-amber-400', slate:'text-slate-400' }
  return (
    <div className="flex items-center gap-3 py-3 border-b border-border/40 last:border-0">
      <Icon size={14} className="text-slate-600 shrink-0" />
      <span className="text-sm text-slate-500 w-40 shrink-0">{label}</span>
      <span className={`font-mono text-sm ${accents[accent ?? 'slate']}`}>{value}</span>
    </div>
  )
}

function formatRelativeTime(ms) {
  if (!ms) return '—'
  const diff = Date.now() - ms
  if (diff < 5000)    return 'just now'
  if (diff < 60000)   return `${Math.floor(diff/1000)}s ago`
  if (diff < 3600000) return `${Math.floor(diff/60000)}m ago`
  return `${Math.floor(diff/3600000)}h ago`
}

export default function JobControl({ status }) {
  const [feedback,    setFeedback]    = useState('')
  const [saveFeedback,setSaveFeedback]= useState('')
  const [busy,        setBusy]        = useState(false)
  const [ckpt,        setCkpt]        = useState(null)
  const [tick,        setTick]        = useState(0)

  useEffect(() => {
    const fetch_ = () => fetch('/api/checkpoint/status').then(r=>r.json()).then(setCkpt).catch(()=>{})
    fetch_()
    const id = setInterval(fetch_, 5000)
    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    const id = setInterval(() => setTick(t=>t+1), 10000)
    return () => clearInterval(id)
  }, [])

  const running = status?.is_running      ?? false
  const phase   = status?.phase           ?? 1
  const iter    = status?.iteration       ?? 0
  const device  = status?.device          ?? '—'
  const buf     = status?.buffer_size     ?? 0
  const nSM     = status?.n_sm_candidates ?? 0
  const best    = status?.best_reward     ?? 0

  const ctrl = async (cmd) => {
    setBusy(true); setFeedback('')
    try { const r = await sendControl(cmd); setFeedback(r.ok ? `✓ ${cmd} sent` : `✗ ${r.error??'error'}`) }
    catch (e) { setFeedback(`✗ ${e.message}`) }
    finally { setBusy(false) }
  }

  const saveNow = async () => {
    setBusy(true); setSaveFeedback('')
    try { const r = await sendSave(); setSaveFeedback(r.ok ? '✓ Save queued' : `✗ ${r.error??'error'}`) }
    catch (e) { setSaveFeedback(`✗ ${e.message}`) }
    finally { setBusy(false) }
  }

  return (
    <div className="max-w-xl space-y-6">

      {/* Training controls */}
      <div className="bg-panel border border-border rounded-xl p-5 space-y-4">
        <h3 className="text-xs font-mono uppercase tracking-widest text-slate-500">Training Control</h3>
        <div className="flex flex-wrap gap-3">
          <CtrlButton icon={Play}   label="Start"  color="green"  disabled={busy||running}  onClick={()=>ctrl('start')}  />
          <CtrlButton icon={Pause}  label="Pause"  color="amber"  disabled={busy||!running} onClick={()=>ctrl('pause')}  />
          <CtrlButton icon={Play}   label="Resume" color="slate"  disabled={busy||!running} onClick={()=>ctrl('resume')} />
          <CtrlButton icon={Square} label="Stop"   color="red"    disabled={busy}           onClick={()=>ctrl('stop')}   />
        </div>
        {feedback && <p className={`font-mono text-sm ${feedback.startsWith('✓')?'text-emerald-400':'text-red-400'}`}>{feedback}</p>}
        <p className="text-xs font-mono text-slate-600">Stopping automatically saves a checkpoint before exit.</p>
      </div>

      {/* Checkpoint panel */}
      <div className="bg-panel border border-border rounded-xl p-5 space-y-4">
        <h3 className="text-xs font-mono uppercase tracking-widest text-slate-500">Checkpoints</h3>
        <div className="grid grid-cols-2 gap-3 text-xs font-mono">
          <div className="bg-void rounded-lg p-3 space-y-1">
            <span className="text-slate-500">Status</span>
            <div className={ckpt?.exists ? 'text-emerald-400 font-semibold' : 'text-slate-600'}>
              {ckpt?.exists ? '✓ Checkpoint saved' : '— No checkpoint yet'}
            </div>
          </div>
          <div className="bg-void rounded-lg p-3 space-y-1">
            <span className="text-slate-500">Last saved</span>
            <div className="text-cyan-400">{ckpt?.last_save_iter >= 0 ? `iter ${ckpt.last_save_iter.toLocaleString()}` : '—'}</div>
            <div className="text-slate-600">{tick >= 0 && formatRelativeTime(ckpt?.last_save_ms)}</div>
          </div>
          <div className="bg-void rounded-lg p-3 space-y-1">
            <span className="text-slate-500">Auto-save every</span>
            <div className="text-slate-300">{ckpt?.save_every_n != null ? `${ckpt.save_every_n.toLocaleString()} iters` : '—'}</div>
          </div>
          <div className="bg-void rounded-lg p-3 space-y-1">
            <span className="text-slate-500">Directory</span>
            <div className="text-slate-400 truncate">{ckpt?.dir ?? '—'}</div>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={saveNow}
            disabled={busy || !running}
            className="flex items-center gap-2 px-4 py-2.5 rounded-lg font-mono text-sm
                       bg-violet-700 hover:bg-violet-600 border border-violet-500
                       disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
          >
            <Save size={14} /> Save Now
          </button>
          {saveFeedback && <span className={`font-mono text-sm ${saveFeedback.startsWith('✓')?'text-emerald-400':'text-red-400'}`}>{saveFeedback}</span>}
        </div>

        <p className="text-xs font-mono text-slate-600 leading-relaxed">
          On next launch the binary auto-detects and resumes from the checkpoint.
          Files saved to <code className="text-slate-400">{ckpt?.dir ?? 'checkpoints/'}</code> next to the binary.
        </p>
      </div>

      {/* Live status */}
      <div className="bg-panel border border-border rounded-xl p-5">
        <h3 className="text-xs font-mono uppercase tracking-widest text-slate-500 mb-2">Live Status</h3>
        <InfoRow icon={Zap}       label="State"          value={running ? 'RUNNING' : 'IDLE'}                       accent={running?'green':'amber'} />
        <InfoRow icon={RotateCcw} label="Phase"          value={phase===1?'1 — RL only':'2 — GAN + RL'}             accent={phase===2?'violet':'cyan'} />
        <InfoRow icon={Cpu}       label="Device"         value={device}                                             accent="slate" />
        <InfoRow icon={RotateCcw} label="Iterations"     value={iter.toLocaleString()}                               accent="cyan" />
        <InfoRow icon={Database}  label="Replay buffer"  value={`${buf.toLocaleString()} manifolds`}                accent="slate" />
        <InfoRow icon={Zap}       label="Best reward"    value={best.toFixed(4)}                                    accent="violet" />
        <InfoRow icon={Zap}       label="SM candidates"  value={nSM.toLocaleString()}                               accent="green" />
      </div>
    </div>
  )
}
