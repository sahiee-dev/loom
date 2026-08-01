from __future__ import annotations

from ..llm import LLMClient
from ..models import Plan, SubTask
from ..parsing import extract_json

_SYSTEM = """You are the planning agent in a multi-agent software engineering \
system. Given a goal, decompose it into a small ordered list of concrete, \
independently-testable subtasks. Each subtask should be implementable as a \
single Python function or small module. Prefer 1-4 subtasks -- do not \
over-decompose simple goals.

Respond with ONLY a JSON array, no prose, in this shape:
[{"description": "...", "kind": "code", "depends_on": []}]

"depends_on" holds 0-based indices (as strings, e.g. "0") of subtasks that \
must complete first. Most goals need zero dependencies."""


class PlannerAgent:
    def __init__(self, client: LLMClient):
        self.client = client

    def plan(self, goal: str, memory_context: str = "") -> Plan:
        user = f"Goal: {goal}\n"
        if memory_context:
            user += f"\nRelevant memory from prior sessions:\n{memory_context}\n"
        user += "\nDecompose this into subtasks now."

        raw = self.client.complete(_SYSTEM, user, temperature=0.1)
        items = extract_json(raw)
        if isinstance(items, dict):
            items = items.get("subtasks", [items])

        subtasks: list[SubTask] = []
        id_by_index: dict[str, str] = {}
        for i, item in enumerate(items):
            st = SubTask(description=item["description"], kind=item.get("kind", "code"))
            subtasks.append(st)
            id_by_index[str(i)] = st.id

        for i, item in enumerate(items):
            deps = item.get("depends_on", []) or []
            # Drop self-references (a model occasionally lists a subtask as
            # depending on itself) -- otherwise it can never become ready.
            subtasks[i].depends_on = [id_by_index[str(d)] for d in deps if str(d) in id_by_index and str(d) != str(i)]

        return Plan(goal=goal, subtasks=subtasks)
