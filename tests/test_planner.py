from loom.agents.planner import PlannerAgent

from .fakes import FakeLLMClient


def test_parses_simple_plan_no_deps():
    raw = '```json\n[{"description": "write a function", "kind": "code", "depends_on": []}]\n```'
    plan = PlannerAgent(FakeLLMClient([raw])).plan("goal")
    assert len(plan.subtasks) == 1
    assert plan.subtasks[0].depends_on == []


def test_resolves_index_based_dependencies_to_real_ids():
    raw = '```json\n[{"description": "a"}, {"description": "b", "depends_on": ["0"]}]\n```'
    plan = PlannerAgent(FakeLLMClient([raw])).plan("goal")
    a, b = plan.subtasks
    assert b.depends_on == [a.id]


def test_self_dependency_is_dropped():
    """A model occasionally lists a subtask as depending on itself, which
    would make it permanently unready -- the planner must strip this."""
    raw = '```json\n[{"description": "a", "depends_on": ["0"]}]\n```'
    plan = PlannerAgent(FakeLLMClient([raw])).plan("goal")
    assert plan.subtasks[0].depends_on == []


def test_out_of_range_dependency_index_is_ignored():
    raw = '```json\n[{"description": "a", "depends_on": ["5"]}]\n```'
    plan = PlannerAgent(FakeLLMClient([raw])).plan("goal")
    assert plan.subtasks[0].depends_on == []


def test_dict_wrapped_response_is_unwrapped():
    raw = '```json\n{"subtasks": [{"description": "a", "depends_on": []}]}\n```'
    plan = PlannerAgent(FakeLLMClient([raw])).plan("goal")
    assert len(plan.subtasks) == 1
