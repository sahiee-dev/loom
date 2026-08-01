from __future__ import annotations

from ..models import MemoryRecord


class MemoryAgent:
    """Thin wrapper around a vector store: writes decisions/errors as they
    happen, and formats retrieved hits into a prompt-ready context block so
    the planner/coder can reuse relevant history from *other* sessions.
    Whether that reuse actually helps is an empirical question, not a
    guarantee -- see BENCHMARKS.md for a measured case where it didn't."""

    def __init__(self, store):
        self.store = store

    def record_decision(self, session_id: str, text: str, **metadata) -> MemoryRecord:
        rec = MemoryRecord(session_id=session_id, text=text, kind="decision", metadata=metadata)
        return self.store.add(rec)

    def record_solution(self, session_id: str, description: str, code: str, attempts: int, **metadata) -> MemoryRecord:
        """Store the actual approach, not just a confirmation it worked --
        a bare 'solved X' sentence gives a later, related task nothing to
        reuse. Keeping a code excerpt means retrieval can surface the real
        pattern (e.g. the regex/algorithm used) instead of just morale."""
        snippet = code if len(code) <= 800 else code[:800] + "\n# ...(truncated)"
        text = f"solved '{description}' in {attempts} attempt(s) with:\n```python\n{snippet}\n```"
        rec = MemoryRecord(session_id=session_id, text=text, kind="decision", metadata=metadata)
        return self.store.add(rec)

    def record_error(self, session_id: str, text: str, **metadata) -> MemoryRecord:
        rec = MemoryRecord(session_id=session_id, text=text, kind="error", metadata=metadata)
        return self.store.add(rec)

    def context_for(self, query: str, k: int = 4, exclude_session: str | None = None) -> str:
        hits = self.store.search(query, k=k * 2)
        hits = [(r, s) for r, s in hits if r.session_id != exclude_session][:k]
        if not hits:
            return ""
        lines = [f"- ({r.kind}, score={s:.2f}) {r.text}" for r, s in hits]
        return "\n".join(lines)
