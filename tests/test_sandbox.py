import loom.sandbox as sandbox_module
from loom.sandbox import run_in_sandbox


def test_passing_code():
    result = run_in_sandbox("t", "def add(a, b):\n    return a + b\n", "def test_add():\n    assert add(1, 2) == 3\n")
    assert result.success
    assert result.tests_passed == result.tests_total == 1


def test_failing_code():
    result = run_in_sandbox("t", "def add(a, b):\n    return a - b\n", "def test_add():\n    assert add(1, 2) == 3\n")
    assert not result.success
    assert result.tests_passed == 0
    assert "AssertionError" in result.stdout


def test_syntax_error_code():
    result = run_in_sandbox("t", "def add(a, b:\n    return a + b\n", "def test_add():\n    assert add(1, 2) == 3\n")
    assert not result.success
    assert result.tests_total == 0


def test_multiple_hidden_tests_partial_pass():
    code = "def is_even(n):\n    return n % 2 == 0\n"
    tests = "def test_true():\n    assert is_even(4)\ndef test_false():\n    assert not is_even(3)\ndef test_wrong():\n    assert is_even(7)\n"
    result = run_in_sandbox("t", code, tests)
    assert not result.success
    assert result.tests_passed == 2
    assert result.tests_total == 3


def test_local_variables_captured_at_point_of_failure():
    """The reviewer only has something to act on if a failed assertion
    shows actual values, not just the exception name."""
    code = "def add(a, b):\n    return a - b\n"
    tests = "def test_add():\n    result = add(2, 3)\n    assert result == 5\n"
    result = run_in_sandbox("t", code, tests)
    assert not result.success
    assert "variables at point of failure" in result.stdout
    assert "'result': '-1'" in result.stdout


def test_wall_clock_timeout_is_detected(monkeypatch):
    """A wall-clock timeout is distinct from the CPU rlimit -- code that
    sleeps (not CPU-bound) never trips RLIMIT_CPU, so this exercises the
    subprocess.TimeoutExpired branch specifically. The timeout is
    monkeypatched down so this test runs in ~1s instead of the real 15s."""
    monkeypatch.setattr(sandbox_module, "_WALL_TIMEOUT", 1.0)
    code = "import time\ndef slow():\n    time.sleep(3)\n    return 1\n"
    tests = "def test_slow():\n    assert slow() == 1\n"

    result = run_in_sandbox("t", code, tests)

    assert not result.success
    assert "wall clock timeout" in result.stderr
    assert result.duration_s < 3.0
