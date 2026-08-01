from __future__ import annotations

from ..llm import LLMClient
from ..models import CodeArtifact, ExecutionResult, ReviewVerdict, SubTask
from ..parsing import extract_json

_SYSTEM = """You are the review agent in a multi-agent software engineering \
system. You are given a subtask, the code written for it, and the actual \
result of running it against hidden tests. Diagnose *why* it failed (if it \
failed) in one or two concrete sentences a coder could act on -- point at \
the specific function/edge case, don't restate the traceback.

Respond with ONLY JSON: {"approved": bool, "reasons": [str], "suggested_fix": str|null}
"approved" must be true only if tests_passed == tests_total and tests_total > 0.
"""


class ReviewerAgent:
    def __init__(self, client: LLMClient):
        self.client = client

    def review(self, subtask: SubTask, code: CodeArtifact, result: ExecutionResult) -> ReviewVerdict:
        # Ground truth comes from the sandbox, not the model's opinion --
        # the LLM call below is only asked to *explain* a failure so the
        # coder gets an actionable fix, never to override a measured result.
        if result.success:
            return ReviewVerdict(subtask_id=subtask.id, approved=True, reasons=["all hidden tests passed"])

        user = (
            f"Subtask: {subtask.description}\n\n"
            f"Code:\n```python\n{code.code}\n```\n\n"
            f"Test result: {result.tests_passed}/{result.tests_total} passed\n"
            f"stdout (tail): {result.stdout[-1500:]}\n"
            f"stderr (tail): {result.stderr[-1500:]}\n"
        )
        raw = self.client.complete(_SYSTEM, user, temperature=0.1)
        try:
            parsed = extract_json(raw)
            if not isinstance(parsed, dict):
                raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")
            return ReviewVerdict(
                subtask_id=subtask.id,
                approved=False,
                reasons=parsed.get("reasons", []),
                suggested_fix=parsed.get("suggested_fix"),
            )
        except Exception:
            return ReviewVerdict(
                subtask_id=subtask.id,
                approved=False,
                reasons=[f"{result.tests_passed}/{result.tests_total} tests passed"],
                suggested_fix=result.stderr[-800:] or "tests failed, no stderr captured",
            )
