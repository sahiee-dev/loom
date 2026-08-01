"""LangGraph state machine for a single subtask: write code -> execute in the
sandbox -> review -> retry (revise) until approved or out of attempts. The
Loom class drives the plan-level dependency scheduling and shared memory
around repeated invocations of this per-subtask graph -- matching the
resume's description of routing each decomposed task to the right agent
while tracking progress in memory.
"""

from __future__ import annotations

import time
from typing import Optional, TypedDict, cast

from langgraph.graph import END, StateGraph

from .agents import CoderAgent, MemoryAgent, PlannerAgent, ReviewerAgent
from .llm import get_client
from .models import CodeArtifact, ExecutionResult, ReviewVerdict, SubTask, TaskStatus
from .sandbox import run_in_sandbox

MAX_ATTEMPTS = 3


class SubtaskState(TypedDict, total=False):
    subtask: SubTask
    memory_context: str
    test_code: Optional[str]
    code: Optional[CodeArtifact]
    result: Optional[ExecutionResult]
    verdict: Optional[ReviewVerdict]
    attempts: int


def _smoke_test_code(subtask_id: str, code: str) -> ExecutionResult:
    """No hidden tests available (freeform CLI mode): grade on whether the
    module compiles and its top-level definitions execute without error."""
    return run_in_sandbox(subtask_id, code, test_code="def test_smoke():\n    pass\n")


def build_subtask_graph(coder: CoderAgent, reviewer: ReviewerAgent):
    def node_code(state: SubtaskState) -> SubtaskState:
        subtask = state["subtask"]
        previous_code = state.get("code")
        if previous_code is None:
            code = coder.write_code(subtask, state.get("memory_context", ""))
        else:
            verdict = state.get("verdict")
            fix = (verdict.suggested_fix if verdict else None) or "; ".join(verdict.reasons if verdict else [])
            code = coder.revise(subtask, previous_code, fix)
        return {"code": code}

    def node_execute(state: SubtaskState) -> SubtaskState:
        subtask = state["subtask"]
        # code is always set by node_code before this node runs -- the
        # graph only ever reaches "execute" via the "code" -> "execute" edge.
        code = cast(CodeArtifact, state["code"])
        test_code = state.get("test_code")
        if test_code:
            result = run_in_sandbox(subtask.id, code.code, test_code)
        else:
            result = _smoke_test_code(subtask.id, code.code)
        return {"result": result}

    def node_review(state: SubtaskState) -> SubtaskState:
        code = cast(CodeArtifact, state["code"])
        result = cast(ExecutionResult, state["result"])
        verdict = reviewer.review(state["subtask"], code, result)
        return {"verdict": verdict, "attempts": state.get("attempts", 0) + 1}

    def route_after_review(state: SubtaskState) -> str:
        # verdict is always set by node_review before this router runs --
        # it's the only edge that reaches route_after_review.
        verdict = cast(ReviewVerdict, state["verdict"])
        if verdict.approved or state["attempts"] >= MAX_ATTEMPTS:
            return END
        return "code"

    graph = StateGraph(SubtaskState)
    graph.add_node("code", node_code)
    graph.add_node("execute", node_execute)
    graph.add_node("review", node_review)
    graph.set_entry_point("code")
    graph.add_edge("code", "execute")
    graph.add_edge("execute", "review")
    graph.add_conditional_edges("review", route_after_review, {"code": "code", END: END})
    return graph.compile()


class Loom:
    def __init__(self, memory_store=None):
        from .memory import get_memory_store

        self.planner = PlannerAgent(get_client("planner"))
        self.coder = CoderAgent(get_client("coder"))
        self.reviewer = ReviewerAgent(get_client("reviewer"))
        self.memory = MemoryAgent(memory_store or get_memory_store())
        self._graph = build_subtask_graph(self.coder, self.reviewer)

    def run(self, goal: str, hidden_tests: Optional[dict[int, str]] = None) -> dict:
        """Run a full goal end to end. hidden_tests maps subtask index ->
        test source for benchmark mode; omitted in freeform CLI mode."""
        t0 = time.time()
        mem_context = self.memory.context_for(goal, exclude_session=None)
        plan = self.planner.plan(goal, memory_context=mem_context)
        self.memory.record_decision(plan.session_id, f"planned goal '{goal}' into {len(plan.subtasks)} subtasks")

        subtask_results: dict[str, dict] = {}
        index_by_id = {st.id: i for i, st in enumerate(plan.subtasks)}

        while not plan.is_complete():
            ready = plan.ready_tasks()
            if not ready:
                # Nothing runnable but the plan isn't done: an unresolvable
                # dependency (planner hallucinated an edge, or a cycle).
                # Abandon what's stuck instead of returning a plan silently
                # frozen at PENDING with no explanation.
                stuck = [t for t in plan.subtasks if t.status == TaskStatus.PENDING]
                for t in stuck:
                    t.status = TaskStatus.ABANDONED
                if stuck:
                    self.memory.record_error(
                        plan.session_id,
                        f"abandoned {len(stuck)} subtask(s) with unresolvable dependencies: "
                        + "; ".join(t.description for t in stuck),
                    )
                break
            for subtask in ready:
                subtask.status = TaskStatus.IN_PROGRESS
                st_context = self.memory.context_for(subtask.description, exclude_session=None)
                test_code = None
                if hidden_tests is not None:
                    test_code = hidden_tests.get(index_by_id[subtask.id])

                final_state = self._graph.invoke(
                    {"subtask": subtask, "memory_context": st_context, "test_code": test_code, "attempts": 0}
                )

                subtask.status = TaskStatus.PASSED if final_state["verdict"].approved else TaskStatus.FAILED
                subtask.attempts = final_state["attempts"]
                subtask_results[subtask.id] = {
                    "code": final_state["code"].code,
                    "result": final_state["result"].model_dump(),
                    "verdict": final_state["verdict"].model_dump(),
                    "attempts": final_state["attempts"],
                }

                if subtask.status == TaskStatus.PASSED:
                    self.memory.record_solution(
                        plan.session_id,
                        subtask.description,
                        final_state["code"].code,
                        final_state["attempts"],
                    )
                else:
                    self.memory.record_error(
                        plan.session_id,
                        f"gave up on '{subtask.description}' after {final_state['attempts']} attempts: "
                        + "; ".join(final_state["verdict"].reasons),
                    )

        return {
            "session_id": plan.session_id,
            "plan": plan.model_dump(),
            "subtasks": subtask_results,
            "duration_s": round(time.time() - t0, 3),
        }
