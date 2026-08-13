import { useState, useEffect, useRef, useCallback } from 'react'
import Dashboard from './components/Dashboard'

const WS_URL    = `ws://${window.location.hostname}:3000/ws`
const RENDER_MS = 2000
const LS_KEY    = 'cy_ai_manifolds_v1'

// ── localStorage helpers ─────────────────────────────────────────────────────
function lsSave(manifolds) {
  if (!manifolds?.length) return
  try { localStorage.setItem(LS_KEY, JSON.stringify(manifolds)) }
  catch (_) {}
}

function lsLoad() {
  try {
    const raw = localStorage.getItem(LS_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    return Array.isArray(parsed) ? parsed : []
  } catch (_) { return [] }
}

// ── Fetch disk cache from Python backend, retry until it responds ─────────────
async function fetchDiskCache(maxAttempts = 6, delayMs = 1000) {
  for (let i = 0; i < maxAttempts; i++) {
    try {
      const r = await fetch('/api/manifolds/cache')
      if (r.ok) {
        const data = await r.json()
        if (Array.isArray(data) && data.length > 0) return data
      }
    } catch (_) {}
    if (i < maxAttempts - 1)
      await new Promise(res => setTimeout(res, delayMs))
  }
  return []
}

export default function App() {
  // Seed immediately from localStorage so manifolds appear before any network call
  const [data,    setData]    = useState(() => {
    const cached = lsLoad()
    return cached.length ? { best_manifolds: cached } : null
  })
  const [wsState, setWsState] = useState('connecting')

  // ── On mount: load from disk cache (handles localStorage being cleared) ─────
  useEffect(() => {
    fetchDiskCache().then(manifolds => {
      if (!manifolds.length) return
      setData(prev => {
        // Use whichever source has MORE manifolds
        if ((prev?.best_manifolds?.length ?? 0) >= manifolds.length) return prev
        lsSave(manifolds)   // also update localStorage
        return { ...prev, best_manifolds: manifolds }
      })
    })
  }, [])   // runs once on mount

  // ── Persist to localStorage whenever best_manifolds changes ──────────────────
  // Using useEffect ensures this runs after render, safely outside setState
  useEffect(() => {
    const m = data?.best_manifolds
    if (m?.length) lsSave(m)
  }, [data?.best_manifolds])

  // ── WebSocket plumbing ────────────────────────────────────────────────────────
  const wsRef       = useRef(null)
  const reconnTimer = useRef(null)
  const pendingData = useRef(null)
  const lastRender  = useRef(0)
  const flushTimer  = useRef(null)

  const flush = useCallback(() => {
    const fresh = pendingData.current
    if (!fresh) return
    pendingData.current = null
    lastRender.current  = Date.now()

    const isError = !!fresh.error

    setData(prev => {
      // Always keep the best manifolds we've ever seen
      const prevManifolds = prev?.best_manifolds ?? []
      const freshManifolds = fresh.best_manifolds ?? []
      const manifolds = freshManifolds.length > 0 ? freshManifolds : prevManifolds

      if (isError) {
        // C++ unreachable: keep chart data, just update status header
        return { ...prev, best_manifolds: manifolds, status: fresh.status }
      }

      return { ...fresh, best_manifolds: manifolds }
    })
  }, [])

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return
    setWsState('connecting')
    const ws = new WebSocket(WS_URL)
    ws.onopen    = () => setWsState('open')
    ws.onclose   = () => {
      setWsState('closed')
      reconnTimer.current = setTimeout(connect, 2000)
    }
    ws.onerror   = () => ws.close()
    ws.onmessage = (e) => {
      try {
        pendingData.current = JSON.parse(e.data)
        const now  = Date.now()
        const wait = RENDER_MS - (now - lastRender.current)
        if (wait <= 0) {
          clearTimeout(flushTimer.current)
          flushTimer.current = null
          flush()
        } else if (!flushTimer.current) {
          flushTimer.current = setTimeout(() => {
            flushTimer.current = null
            flush()
          }, wait)
        }
      } catch (_) {}
    }
    wsRef.current = ws
  }, [flush])

  useEffect(() => {
    connect()
    return () => {
      clearTimeout(reconnTimer.current)
      clearTimeout(flushTimer.current)
      wsRef.current?.close()
    }
  }, [connect])

  return <Dashboard data={data} wsState={wsState} />
}
