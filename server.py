"""FastAPI + WebSocket backend for the realtime EEG frontend.

Architecture:
  - `pipeline.pipeline_worker` runs in a background thread, owns the LSL
    inlet + ring buffer, and at a fixed cadence runs cleaning + MI + SSVEP +
    bandpower. Results land in `app_state.state` under `state_lock`.
  - The HTTP and WS routers in `api/` read/mutate `state` under the same lock.
  - The `/ws` endpoint snapshots `state` at `PIPELINE.ws_fps` Hz.

Add a feature by: extending the relevant `*State` dataclass in `app_state.py`,
producing it in `pipeline.pipeline_worker`, exposing it in `api/stream._build_payload`,
and reading it in the matching React component. The WS payload shape is the
only contract.
"""

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app_state import stop_event
from pipeline import pipeline_worker
from api import calibration, cognitive, mi, ssvep, stream, system


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = threading.Thread(target=pipeline_worker, daemon=True)
    t.start()
    yield
    stop_event.set()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    # Any localhost port. Covers the dashboard (Vite :5173, or :5174 if 5173
    # is busy), the notion-ocean app (CRA :3000), and any other local dev
    # server. Dev-only — not for production.
    allow_origin_regex=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(system.router)
app.include_router(calibration.router)
app.include_router(cognitive.router)
app.include_router(mi.router)
app.include_router(ssvep.router)
app.include_router(stream.router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
