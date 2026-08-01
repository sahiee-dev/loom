from __future__ import annotations

from ..llm import LLMClient
from ..models import CodeArtifact, SubTask
from ..parsing import extract_code

_SYSTEM = """You are the coding agent in a multi-agent software engineering \
system. Write a single self-contained Python solution for the given subtask.

Rules:
- Standard library only, no third-party imports, no file or network I/O.
- Define whatever functions/classes the subtask needs at module level so a \
separate test file can call them directly.
- Return ONLY one ```python fenced code block, nothing else.
"""

_REVISE_SYSTEM = _SYSTEM + """
You are revising a previous attempt that failed review or execution. Fix the \
specific problem described -- do not rewrite unrelated parts of the solution.
"""


class CoderAgent:
    def __init__(self, client: LLMClient):
        self.client = client

    def write_code(self, subtask: SubTask, memory_context: str = "") -> CodeArtifact:
        user = f"Subtask: {subtask.description}\n"
        if memory_context:
            user += f"\nRelevant context from prior work:\n{memory_context}\n"
        raw = self.client.complete(_SYSTEM, user, temperature=0.2)
        return CodeArtifact(subtask_id=subtask.id, code=extract_code(raw))

    def revise(self, subtask: SubTask, previous: CodeArtifact, feedback: str) -> CodeArtifact:
        user = (
            f"Subtask: {subtask.description}\n\n"
            f"Previous attempt:\n```python\n{previous.code}\n```\n\n"
            f"Problem to fix:\n{feedback}\n"
        )
        raw = self.client.complete(_REVISE_SYSTEM, user, temperature=0.2)
        return CodeArtifact(subtask_id=subtask.id, code=extract_code(raw), revision=previous.revision + 1)
