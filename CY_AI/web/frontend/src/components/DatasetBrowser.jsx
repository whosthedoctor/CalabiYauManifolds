import { useState, useMemo } from 'react'
import { ChevronUp, ChevronDown, Search, ChevronLeft, ChevronRight, Download, X } from 'lucide-react'

const PAGE_SIZE = 50

const COLS = [
  { key: 'iteration',    label: 'Iter',       fmt: v => v?.toLocaleString() ?? '—' },
  { key: 'h11',          label: 'h¹¹',        fmt: v => v },
  { key: 'h21',          label: 'h²¹',        fmt: v => v },
  { key: 'euler',        label: 'χ',          fmt: v => v },
  { key: 'chiral_index', label: '|Δh|',       fmt: v => v },
  { key: 'reward',       label: 'Reward',     fmt: v => v?.toFixed(3) ?? '—' },
  { key: 'r_yukawa',     label: 'Yukawa',     fmt: v => v?.toFixed(2) ?? '—' },
  { key: 'r_su5',        label: 'SU(5)',      fmt: v => v?.toFixed(2) ?? '—' },
  { key: 'r_anomaly',    label: 'Anomaly',    fmt: v => v?.toFixed(2) ?? '—' },
  { key: 'sm_candidate', label: 'SM?',        fmt: v => v ? '✓' : '✗' },
]

// ─── Colour-code a float value for the bundle matrix ─────────────────────────
function bundleColor(v) {
  if (Math.abs(v) < 0.15) return { bg: '#1e293b', text: '#475569' }  // near-zero
  if (v > 0)  return { bg: '#1e3a5f', text: '#60a5fa' }               // positive
  return       { bg: '#3b1a1a', text: '#f87171' }                      // negative
}

// ─── Geometry detail panel ────────────────────────────────────────────────────
function GeometryPanel({ m, onClose }) {
  const h   = m.h11_max_stored ?? m.h11
  const h11 = m.h11

  const bun  = m.bundle_matrix      ?? []
  const kah  = m.kahler_moduli      ?? []
  const c2   = m.c2_class           ?? []
  const idia = m.intersection_diag  ?? []

  const hasGeo = bun.length > 0

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(m, null, 2)], { type: 'application/json' })
    const url  = URL.createObjectURL(blob)
    const a    = document.createElement('a')
    a.href     = url
    a.download = `cy_manifold_iter${m.iteration}_h${m.h11}_${m.h21}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="bg-void border border-border rounded-xl p-5 space-y-5 text-xs font-mono">

      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="space-y-0.5">
          <div className="text-slate-300 text-sm font-semibold">
            h¹¹={m.h11}  h²¹={m.h21}  χ={m.euler}  iter={m.iteration?.toLocaleString()}
          </div>
          <div className="text-slate-500">
            Reward {m.reward?.toFixed(3)}
            {m.sm_candidate ? '  ✓ SM candidate' : '  ✗ not SM'}
          </div>
        </div>
        <div className="flex gap-2">
          <button
            onClick={exportJson}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-violet-700 hover:bg-violet-600 text-white text-xs transition-colors"
          >
            <Download size={12} /> Export JSON
          </button>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-500 hover:text-slate-300 hover:bg-slate-800 transition-colors"
          >
            <X size={14} />
          </button>
        </div>
      </div>

      {!hasGeo && (
        <p className="text-slate-600">
          Geometric data not available — this manifold was recorded before the geometry export was added.
          Restart training and the next checkpoint will include it.
        </p>
      )}

      {hasGeo && <>

        {/* Bundle matrix B[i][a] */}
        <div>
          <div className="text-slate-500 uppercase tracking-widest mb-2">
            Bundle Matrix  B[i][a]  —  5 line bundles × {h} Kähler directions
            <span className="ml-3 text-slate-600 normal-case">(active: first {h11} cols)</span>
          </div>
          <div className="overflow-x-auto">
            <table className="border-collapse">
              <thead>
                <tr>
                  <th className="pr-3 text-slate-600 font-normal text-right">i\a</th>
                  {Array.from({length: h}, (_, a) => (
                    <th key={a} className={`px-2 py-0.5 text-center font-normal ${a < h11 ? 'text-slate-400' : 'text-slate-700'}`}>
                      {a}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[0,1,2,3,4].map(i => (
                  <tr key={i}>
                    <td className="pr-3 text-slate-500 text-right">B[{i}]</td>
                    {Array.from({length: h}, (_, a) => {
                      const v = bun[i * h + a] ?? 0
                      const { bg, text } = bundleColor(v)
                      return (
                        <td key={a} className="px-1 py-0.5 text-center tabular-nums"
                            style={{ background: bg, color: text, opacity: a < h11 ? 1 : 0.35 }}>
                          {v.toFixed(2)}
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-1 text-slate-700">
            Blue = positive · Red = negative · Grey = near-zero · Faded = inactive direction
          </div>
        </div>

        {/* Kähler moduli */}
        <div>
          <div className="text-slate-500 uppercase tracking-widest mb-2">
            Kähler Moduli  t^a  —  size of each 2-cycle
          </div>
          <div className="flex flex-wrap gap-2">
            {kah.slice(0, h).map((v, a) => (
              <div key={a} className={`px-2 py-1 rounded ${a < h11 ? 'bg-emerald-900/30 text-emerald-400' : 'bg-slate-800/30 text-slate-700'}`}>
                t^{a} = {v.toFixed(3)}
              </div>
            ))}
          </div>
        </div>

        {/* Diagonal intersection numbers */}
        <div>
          <div className="text-slate-500 uppercase tracking-widest mb-2">
            Diagonal Intersection Numbers  I(a,a,a)
          </div>
          <div className="flex flex-wrap gap-2">
            {idia.slice(0, h).map((v, a) => (
              <div key={a} className={`px-2 py-1 rounded ${a < h11 ? 'bg-cyan-900/30 text-cyan-400' : 'bg-slate-800/30 text-slate-700'}`}>
                I_{a}{a}{a} = {v.toFixed(3)}
              </div>
            ))}
          </div>
        </div>

        {/* Second Chern class */}
        <div>
          <div className="text-slate-500 uppercase tracking-widest mb-2">
            Second Chern Class  c₂(TX)_a
          </div>
          <div className="flex flex-wrap gap-2">
            {c2.slice(0, h).map((v, a) => (
              <div key={a} className={`px-2 py-1 rounded ${a < h11 ? 'bg-amber-900/30 text-amber-400' : 'bg-slate-800/30 text-slate-700'}`}>
                c₂[{a}] = {v.toFixed(3)}
              </div>
            ))}
          </div>
        </div>

        {/* SU(5) check */}
        <div>
          <div className="text-slate-500 uppercase tracking-widest mb-2">SU(5) Bundle Condition — Σᵢ B[i][a] per direction</div>
          <div className="flex flex-wrap gap-2">
            {Array.from({length: h11}, (_, a) => {
              const sum = [0,1,2,3,4].reduce((acc, i) => acc + (bun[i*h+a] ?? 0), 0)
              const ok  = Math.abs(sum) < 0.5
              return (
                <div key={a} className={`px-2 py-1 rounded ${ok ? 'bg-emerald-900/30 text-emerald-400' : 'bg-red-900/30 text-red-400'}`}>
                  a={a}: Σ={sum.toFixed(2)} {ok ? '✓' : '✗'}
                </div>
              )
            })}
          </div>
        </div>

      </>}
    </div>
  )
}

// ─── Sort icon ────────────────────────────────────────────────────────────────
function SortIcon({ col, sortKey, dir }) {
  if (col !== sortKey) return null
  return dir === 'asc' ? <ChevronUp size={12}/> : <ChevronDown size={12}/>
}

// ─── Main component ───────────────────────────────────────────────────────────
export default function DatasetBrowser({ data }) {
  const manifolds = data?.best_manifolds ?? []
  const [sortKey,   setSortKey]   = useState('reward')
  const [dir,       setDir]       = useState('desc')
  const [filter,    setFilter]    = useState('')
  const [smOnly,    setSmOnly]    = useState(false)
  const [page,      setPage]      = useState(0)
  const [expanded,  setExpanded]  = useState(null)   // index into `filtered`

  const handleSort = k => {
    if (k === sortKey) setDir(d => d === 'asc' ? 'desc' : 'asc')
    else { setSortKey(k); setDir('desc') }
    setPage(0); setExpanded(null)
  }

  const filtered = useMemo(() => {
    let rows = [...manifolds]
    if (smOnly)  rows = rows.filter(m => m.sm_candidate)
    if (filter) {
      const q = filter.toLowerCase()
      rows = rows.filter(m =>
        String(m.h11).includes(q) || String(m.h21).includes(q) ||
        String(m.chiral_index).includes(q))
    }
    rows.sort((a, b) => {
      const va = a[sortKey] ?? 0, vb = b[sortKey] ?? 0
      return dir === 'asc' ? (va > vb ? 1 : -1) : (va < vb ? 1 : -1)
    })
    return rows
  }, [manifolds, sortKey, dir, filter, smOnly])

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE))
  const safePage   = Math.min(page, totalPages - 1)
  const pageRows   = filtered.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE)
  const goTo       = p => { setPage(Math.max(0, Math.min(p, totalPages - 1))); setExpanded(null) }

  const globalIdx  = expanded !== null ? safePage * PAGE_SIZE + expanded : null

  return (
    <div className="space-y-4">

      {/* Controls */}
      <div className="flex flex-wrap gap-3 items-center">
        <div className="flex items-center gap-2 bg-panel border border-border rounded-lg px-3 py-2">
          <Search size={14} className="text-slate-500"/>
          <input value={filter} onChange={e => { setFilter(e.target.value); setPage(0); setExpanded(null) }}
            placeholder="Filter by h¹¹, h²¹, chiral…"
            className="bg-transparent text-sm font-mono text-slate-200 outline-none w-52 placeholder:text-slate-600"/>
        </div>
        <label className="flex items-center gap-2 text-sm font-mono text-slate-400 cursor-pointer select-none">
          <input type="checkbox" checked={smOnly}
            onChange={e => { setSmOnly(e.target.checked); setPage(0); setExpanded(null) }}
            className="accent-emerald-400"/>
          SM candidates only
        </label>
        <span className="ml-auto text-xs font-mono text-slate-600">
          {filtered.length.toLocaleString()} / {manifolds.length.toLocaleString()} manifolds
          <span className="ml-2 text-slate-700">· Click a row to view geometry</span>
        </span>
      </div>

      {filtered.length === 0
        ? <div className="flex items-center justify-center h-48 text-slate-600 font-mono text-sm">
            No manifolds yet.
          </div>
        : <>
            <div className="overflow-x-auto rounded-xl border border-border">
              <table className="w-full text-xs font-mono border-collapse">
                <thead>
                  <tr className="bg-void border-b border-border">
                    {COLS.map(({ key, label }) => (
                      <th key={key} onClick={() => handleSort(key)}
                          className="px-3 py-3 text-left text-slate-500 cursor-pointer hover:text-slate-300 whitespace-nowrap select-none">
                        <span className="flex items-center gap-1">
                          {label}<SortIcon col={key} sortKey={sortKey} dir={dir}/>
                        </span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {pageRows.map((m, i) => {
                    const isOpen = expanded === i
                    return [
                      <tr key={`row-${i}`}
                          onClick={() => setExpanded(isOpen ? null : i)}
                          className={`border-b border-border/40 cursor-pointer transition-colors
                            ${isOpen ? 'bg-slate-700/30' : m.sm_candidate ? 'bg-emerald-900/10 hover:bg-emerald-900/20' : 'hover:bg-slate-800/30'}`}>
                        {COLS.map(({ key, fmt }) => (
                          <td key={key} className={`px-3 py-2 tabular-nums
                            ${key === 'sm_candidate'
                              ? m.sm_candidate ? 'text-emerald-400' : 'text-slate-600'
                              : key === 'reward' ? 'text-cyan-300'
                              : key === 'chiral_index' && m.chiral_index === 3 ? 'text-violet-400'
                              : 'text-slate-300'}`}>
                            {fmt(m[key])}
                          </td>
                        ))}
                      </tr>,
                      isOpen && (
                        <tr key={`detail-${i}`}>
                          <td colSpan={COLS.length} className="px-3 pb-3">
                            <GeometryPanel m={m} onClose={() => setExpanded(null)}/>
                          </td>
                        </tr>
                      )
                    ]
                  })}
                </tbody>
              </table>
            </div>

            {/* Pagination */}
            <div className="flex items-center justify-between text-xs font-mono text-slate-500">
              <span>
                Showing {safePage * PAGE_SIZE + 1}–{Math.min((safePage+1)*PAGE_SIZE, filtered.length)} of {filtered.length.toLocaleString()}
              </span>
              <div className="flex items-center gap-1">
                {[['«',0],['‹',safePage-1]].map(([lbl,target]) => (
                  <button key={lbl} onClick={() => goTo(target)} disabled={safePage===0}
                    className="w-7 h-7 flex items-center justify-center rounded-md hover:bg-slate-700 disabled:opacity-30 transition-colors">
                    {lbl}
                  </button>
                ))}
                {pageRange(safePage, totalPages).map((p, i) =>
                  p === '…'
                    ? <span key={`e${i}`} className="px-1 text-slate-600">…</span>
                    : <button key={p} onClick={() => goTo(p)}
                        className={`w-7 h-7 rounded-md transition-colors
                          ${p===safePage ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/40' : 'hover:bg-slate-700 text-slate-400'}`}>
                        {p+1}
                      </button>
                )}
                {[['›',safePage+1],['»',totalPages-1]].map(([lbl,target]) => (
                  <button key={lbl} onClick={() => goTo(target)} disabled={safePage>=totalPages-1}
                    className="w-7 h-7 flex items-center justify-center rounded-md hover:bg-slate-700 disabled:opacity-30 transition-colors">
                    {lbl}
                  </button>
                ))}
              </div>
              <span className="flex items-center gap-2">
                Page
                <input type="number" min={1} max={totalPages} value={safePage+1}
                  onChange={e => goTo(parseInt(e.target.value,10)-1)}
                  className="w-14 bg-void border border-border rounded px-2 py-1 text-slate-300 outline-none focus:border-cyan-500/50 text-center"/>
                of {totalPages}
              </span>
            </div>
          </>
      }
    </div>
  )
}

function pageRange(current, total) {
  if (total <= 7) return Array.from({length: total}, (_, i) => i)
  const pages = new Set([0, 1, current-1, current, current+1, total-2, total-1])
  const sorted = [...pages].filter(p => p >= 0 && p < total).sort((a,b) => a-b)
  const result = []
  for (let i = 0; i < sorted.length; i++) {
    if (i > 0 && sorted[i]-sorted[i-1] > 1) result.push('…')
    result.push(sorted[i])
  }
  return result
}
