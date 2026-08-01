from loom.agents import CoderAgent, MemoryAgent, ReviewerAgent
from loom.memory import HashingEmbedder, LocalVectorStore
from loom.models import SubTask
from loom.orchestrator import MAX_ATTEMPTS, _smoke_test_code, build_subtask_graph

from .fakes import FakeLLMClient

GOOD_ADD = "```python\ndef add(a, b):\n    return a + b\n```"
BAD_ADD = "```python\ndef add(a, b):\n    return a - b\n```"
REVIEW_JSON = '```json\n{"approved": false, "reasons": ["subtraction instead of addition"], "suggested_fix": "use + not -"}\n```'

TEST_CODE = "def test_add():\n    assert add(2, 3) == 5\n"


def _subtask():
    return SubTask(id="t1", description="write an add function")


def test_first_attempt_success_short_circuits_reviewer_llm():
    coder = CoderAgent(FakeLLMClient([GOOD_ADD]))
    reviewer_client = FakeLLMClient([REVIEW_JSON])  # should never actually be called
    reviewer = ReviewerAgent(reviewer_client)
    graph = build_subtask_graph(coder, reviewer)

    final = graph.invoke({"subtask": _subtask(), "memory_context": "", "test_code": TEST_CODE, "attempts": 0})

    assert final["verdict"].approved
    assert final["attempts"] == 1
    assert len(reviewer_client.calls) == 0  # success path never calls the LLM to "approve"


def test_retry_loop_recovers_after_one_failure():
    coder = CoderAgent(FakeLLMClient([BAD_ADD, GOOD_ADD]))
    reviewer = ReviewerAgent(FakeLLMClient([REVIEW_JSON]))
    graph = build_subtask_graph(coder, reviewer)

    final = graph.invoke({"subtask": _subtask(), "memory_context": "", "test_code": TEST_CODE, "attempts": 0})

    assert final["verdict"].approved
    assert final["attempts"] == 2


def test_gives_up_after_max_attempts():
    coder = CoderAgent(FakeLLMClient([BAD_ADD]))  # never gets it right
    reviewer = ReviewerAgent(FakeLLMClient([REVIEW_JSON]))
    graph = build_subtask_graph(coder, reviewer)

    final = graph.invoke({"subtask": _subtask(), "memory_context": "", "test_code": TEST_CODE, "attempts": 0})

    assert not final["verdict"].approved
    assert final["attempts"] == MAX_ATTEMPTS


def test_smoke_test_code_passes_for_valid_module():
    """Freeform CLI mode (loom run, no hidden tests) grades on whether the
    module compiles and its top-level code runs without error."""
    result = _smoke_test_code("t1", "def add(a, b):\n    return a + b\n")
    assert result.success


def test_smoke_test_code_fails_for_syntax_error():
    result = _smoke_test_code("t1", "def add(a, b:\n    return a + b\n")
    assert not result.success


def test_record_solution_stores_actual_code_not_just_confirmation(tmp_path):
    store = LocalVectorStore(path=tmp_path / "store.jsonl", embedder=HashingEmbedder())
    memory = MemoryAgent(store)

    memory.record_solution("s1", "validate an email address", GOOD_ADD, attempts=1)

    hits = store.search("email address validation", k=1)
    assert len(hits) == 1
    assert "def add" in hits[0][0].text  # the actual approach is retrievable, not just "solved in 1 attempt"
