"""Integration coverage for Loom.run()'s plan-level scheduling -- the
dependency-ordered while-loop in loom/orchestrator.py that build_subtask_graph
alone doesn't exercise. Uses FakeLLMClient throughout so this runs offline
and deterministically."""

from __future__ import annotations

from loom.agents import CoderAgent, MemoryAgent, PlannerAgent, ReviewerAgent
from loom.memory import HashingEmbedder, LocalVectorStore
from loom.models import Plan, SubTask, TaskStatus
from loom.orchestrator import Loom, build_subtask_graph

from .fakes import FakeLLMClient

GOOD_CODE = "```python\ndef f():\n    return 1\n```"
TEST_CODE = "def test_f():\n    assert f() == 1\n"
PLAN_TWO_STEPS = '```json\n[{"description": "step one", "kind": "code", "depends_on": []}, {"description": "step two", "kind": "code", "depends_on": ["0"]}]\n```'
PLAN_SINGLE = '```json\n[{"description": "single step", "kind": "code", "depends_on": []}]\n```'


def _make_loom(planner_responses, coder_responses, tmp_path):
    loom = Loom.__new__(Loom)  # bypass __init__'s get_client() calls
    loom.planner = PlannerAgent(FakeLLMClient(planner_responses))
    loom.coder = CoderAgent(FakeLLMClient(coder_responses))
    loom.reviewer = ReviewerAgent(FakeLLMClient(["{}"]))
    loom.memory = MemoryAgent(LocalVectorStore(path=tmp_path / "mem.jsonl", embedder=HashingEmbedder()))
    loom._graph = build_subtask_graph(loom.coder, loom.reviewer)
    return loom


def test_single_subtask_goal_runs_to_completion(tmp_path):
    loom = _make_loom([PLAN_SINGLE], [GOOD_CODE], tmp_path)
    result = loom.run("do a thing", hidden_tests={0: TEST_CODE})

    assert len(result["subtasks"]) == 1
    (info,) = result["subtasks"].values()
    assert info["verdict"]["approved"]
    assert result["plan"]["subtasks"][0]["status"] == "passed"


def test_multi_subtask_dependency_ordering(tmp_path):
    loom = _make_loom([PLAN_TWO_STEPS], [GOOD_CODE, GOOD_CODE], tmp_path)
    result = loom.run("do two things", hidden_tests={0: TEST_CODE, 1: TEST_CODE})

    statuses = [t["status"] for t in result["plan"]["subtasks"]]
    assert statuses == ["passed", "passed"]
    assert len(result["subtasks"]) == 2


def test_unresolvable_dependency_is_abandoned_not_hung(tmp_path):
    """A subtask depending on an ID that never resolves (planner error, or a
    cycle) must not hang Loom.run() forever -- it should terminate and mark
    the stuck subtask ABANDONED so the caller can see what happened."""
    loom = _make_loom([PLAN_SINGLE], [GOOD_CODE], tmp_path)

    # Build a plan by hand with a subtask depending on a nonexistent id --
    # simulates the planner hallucinating a dependency index.
    good = SubTask(id="a", description="fine", depends_on=[])
    stuck = SubTask(id="b", description="stuck", depends_on=["does-not-exist"])
    plan = Plan(goal="g", subtasks=[good, stuck])

    loom.planner = PlannerAgent(FakeLLMClient(["irrelevant"]))
    loom.planner.plan = lambda goal, memory_context="": plan  # force this exact plan

    result = loom.run("goal with a broken dependency", hidden_tests={0: TEST_CODE})

    statuses = {t["id"]: t["status"] for t in result["plan"]["subtasks"]}
    assert statuses["a"] == "passed"
    assert statuses["b"] == "abandoned"


def test_memory_records_solution_after_success(tmp_path):
    loom = _make_loom([PLAN_SINGLE], [GOOD_CODE], tmp_path)
    loom.run("remember this", hidden_tests={0: TEST_CODE})

    hits = loom.memory.store.search("single step", k=1)
    assert len(hits) == 1
    assert "def f()" in hits[0][0].text
