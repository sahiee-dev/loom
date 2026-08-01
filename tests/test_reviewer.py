from loom.agents.reviewer import ReviewerAgent
from loom.models import CodeArtifact, ExecutionResult, SubTask

from .fakes import FakeLLMClient

SUBTASK = SubTask(id="t1", description="add two numbers")
CODE = CodeArtifact(subtask_id="t1", code="def add(a, b):\n    return a - b\n")


def _failing_result():
    return ExecutionResult(subtask_id="t1", success=False, stdout="AssertionError", tests_passed=0, tests_total=1)


def test_success_short_circuits_without_calling_llm():
    client = FakeLLMClient(["irrelevant"])
    verdict = ReviewerAgent(client).review(SUBTASK, CODE, ExecutionResult(subtask_id="t1", success=True, tests_passed=1, tests_total=1))
    assert verdict.approved
    assert len(client.calls) == 0


def test_well_formed_json_response_is_parsed():
    raw = '```json\n{"approved": false, "reasons": ["off by sign"], "suggested_fix": "use + not -"}\n```'
    verdict = ReviewerAgent(FakeLLMClient([raw])).review(SUBTASK, CODE, _failing_result())
    assert not verdict.approved
    assert verdict.reasons == ["off by sign"]
    assert verdict.suggested_fix == "use + not -"


def test_malformed_llm_response_falls_back_to_sandbox_reasons():
    """If the reviewer LLM doesn't return valid JSON, the verdict must still
    be usable -- falling back to the measured test count and stderr rather
    than propagating a parse error up through the retry loop."""
    verdict = ReviewerAgent(FakeLLMClient(["this is not json at all, sorry"])).review(SUBTASK, CODE, _failing_result())
    assert not verdict.approved
    assert "0/1" in verdict.reasons[0]
    assert verdict.suggested_fix is not None


def test_json_array_response_also_falls_back():
    """extract_json can return a list as well as a dict -- a list has no
    .get() method, so this must hit the same fallback path as malformed
    JSON rather than crashing with an unhandled AttributeError."""
    verdict = ReviewerAgent(FakeLLMClient(["```json\n[1, 2, 3]\n```"])).review(SUBTASK, CODE, _failing_result())
    assert not verdict.approved
    assert "0/1" in verdict.reasons[0]
