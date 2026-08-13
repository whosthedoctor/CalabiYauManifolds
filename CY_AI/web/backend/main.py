"""
CY-AI Web Backend — with persistent merged manifold cache
"""
import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Set

import httpx
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s %(message)s")
log = logging.getLogger("cy_backend")

CPP_BASE        = "http://localhost:8765"
POLL_MS         = 2000
SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
MANIFOLDS_CACHE = os.path.join(SCRIPT_DIR, "manifolds_cache.json")
MAX_CACHED      = 2000   # keep best manifolds across ALL runs

log.info("Manifold cache: %s  (max %d entries)", MANIFOLDS_CACHE, MAX_CACHED)

_consecutive_failures = 0
_FAILURE_THRESHOLD    = 3


def merge_and_save(new_manifolds: list) -> int:
    """
    Merge new_manifolds with whatever is already in the cache file.
    Keeps the top MAX_CACHED by reward across all runs — never overwrites
    good manifolds from a previous overnight run with fewer from a short run.
    Returns the total number of manifolds now in the cache.
    """
    # Load existing cache
    existing = []
    if os.path.exists(MANIFOLDS_CACHE):
        try:
            with open(MANIFOLDS_CACHE) as f:
                existing = json.load(f)
            if not isinstance(existing, list):
                existing = []
        except Exception:
            existing = []

    # Deduplicate by iteration — if same iteration appears in both,
    # keep whichever has the higher reward
    by_iter: dict = {}
    for m in existing + new_manifolds:
        it = m.get("iteration", id(m))   # fallback to object id if no iteration
        cur = by_iter.get(it)
        if cur is None or m.get("reward", 0) > cur.get("reward", 0):
            by_iter[it] = m

    # Sort descending by reward, cap at MAX_CACHED
    merged = sorted(by_iter.values(),
                    key=lambda m: m.get("reward", 0),
                    reverse=True)[:MAX_CACHED]

    with open(MANIFOLDS_CACHE, "w") as f:
        json.dump(merged, f)

    return len(merged)


class ConnectionManager:
    def __init__(self):
        self.active: Set[WebSocket] = set()
        self.last_good_payload: str = ""

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.add(ws)
        if self.last_good_payload:
            try:
                await ws.send_text(self.last_good_payload)
            except Exception:
                pass
        log.info("WS client connected (total=%d)", len(self.active))

    def disconnect(self, ws: WebSocket):
        self.active.discard(ws)
        log.info("WS client disconnected (total=%d)", len(self.active))

    async def broadcast(self, data: str):
        dead = set()
        for ws in self.active:
            try:
                await ws.send_text(data)
            except Exception:
                dead.add(ws)
        self.active -= dead


manager = ConnectionManager()


async def poll_loop():
    global _consecutive_failures
    async with httpx.AsyncClient(timeout=8.0) as client:
        while True:
            try:
                r = await client.get(f"{CPP_BASE}/metrics")
                if r.status_code == 200:
                    payload = r.text
                    _consecutive_failures = 0
                    manager.last_good_payload = payload

                    # Merge new manifolds into the persistent cache
                    try:
                        data = json.loads(payload)
                        new_manifolds = data.get("best_manifolds", [])
                        if new_manifolds:
                            total = merge_and_save(new_manifolds)
                            log.info("Cache updated: %d total manifolds (added up to %d new)",
                                     total, len(new_manifolds))
                    except Exception as e:
                        log.warning("Failed to merge manifold cache: %s", e)

                    if manager.active:
                        await manager.broadcast(payload)

            except Exception as e:
                _consecutive_failures += 1
                log.warning("Poll failed (%d/%d): %s",
                            _consecutive_failures, _FAILURE_THRESHOLD, e)

                if _consecutive_failures >= _FAILURE_THRESHOLD and manager.active:
                    error_payload = json.dumps({
                        "error": str(e),
                        "status": json.dumps({
                            "is_running": False, "iteration": 0,
                            "phase": 1, "best_reward": 0,
                            "n_sm_candidates": 0, "buffer_size": 0,
                            "device": "—", "checkpoint_exists": False,
                            "last_save_ms": 0, "last_save_iter": -1
                        }),
                        "gen_loss": [], "disc_loss": [], "reward": [],
                        "iterations": [], "best_manifolds": []
                    })
                    await manager.broadcast(error_payload)

            await asyncio.sleep(POLL_MS / 1000.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    asyncio.create_task(poll_loop())
    log.info("Backend started — polling %s every %dms", CPP_BASE, POLL_MS)
    yield


app = FastAPI(title="CY-AI Dashboard API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await manager.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(ws)


async def _get(path: str):
    async with httpx.AsyncClient(timeout=8.0) as c:
        try:
            r = await c.get(f"{CPP_BASE}{path}")
            return JSONResponse(content=r.json(), status_code=r.status_code)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=503)


async def _post(path: str, body: dict = None):
    async with httpx.AsyncClient(timeout=8.0) as c:
        try:
            r = await c.post(f"{CPP_BASE}{path}", json=body or {})
            return JSONResponse(content=r.json(), status_code=r.status_code)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=503)


@app.get("/api/status")
async def get_status():    return await _get("/status")

@app.get("/api/metrics")
async def get_metrics():   return await _get("/metrics")

@app.get("/api/config")
async def get_config():    return await _get("/config")

@app.post("/api/config")
async def post_config(body: dict): return await _post("/config", body)


class ControlCmd(BaseModel):
    command: str

@app.post("/api/control")
async def post_control(cmd: ControlCmd): return await _post("/control", cmd.dict())

@app.post("/api/checkpoint/save")
async def checkpoint_save():   return await _post("/checkpoint/save")

@app.get("/api/checkpoint/status")
async def checkpoint_status(): return await _get("/checkpoint/status")


@app.get("/api/manifolds/cache")
async def get_manifolds_cache():
    """Return all cached manifolds from disk — survives all restarts."""
    if os.path.exists(MANIFOLDS_CACHE):
        try:
            with open(MANIFOLDS_CACHE) as f:
                return JSONResponse(json.load(f))
        except Exception:
            pass
    return JSONResponse([])


@app.delete("/api/manifolds/cache")
async def clear_manifolds_cache():
    """Wipe the cache — call this when starting a new architecture."""
    if os.path.exists(MANIFOLDS_CACHE):
        os.remove(MANIFOLDS_CACHE)
    return JSONResponse({"ok": True, "message": "Cache cleared"})


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000,
                reload=False, log_level="info")
