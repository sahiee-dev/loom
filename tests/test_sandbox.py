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
