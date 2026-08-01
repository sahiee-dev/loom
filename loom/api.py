from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from .orchestrator import Loom

app = FastAPI(title="loom", version="0.1.0")
_loom: Loom | None = None


def _get_loom() -> Loom:
    global _loom
    if _loom is None:
        _loom = Loom()
    return _loom


class GoalRequest(BaseModel):
    goal: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/goals")
def run_goal(req: GoalRequest):
    return _get_loom().run(req.goal)
