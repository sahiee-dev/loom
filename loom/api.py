from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .llm import LLMError
from .orchestrator import Loom

app = FastAPI(title="loom", version="0.1.0")
_loom: Loom | None = None


@app.exception_handler(LLMError)
def _llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
    # 502: the failure is the upstream model backend, not this request.
    return JSONResponse(status_code=502, content={"error": str(exc)})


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
