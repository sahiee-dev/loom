import pytest

from loom.parsing import extract_code, extract_json


def test_extract_code_picks_largest_fence():
    text = "some prose\n```\nx = 1\n```\nmore prose\n```python\ndef f():\n    return 1\n```"
    code = extract_code(text)
    assert "def f()" in code


def test_extract_code_no_fence_returns_stripped_text():
    assert extract_code("  raw code here  ") == "raw code here"


def test_extract_json_plain():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_with_prose_and_fence():
    text = 'Here you go:\n```json\n{"a": 1, "b": [1, 2, 3]}\n```\nhope that helps'
    assert extract_json(text) == {"a": 1, "b": [1, 2, 3]}


def test_extract_json_unfenced_embedded():
    text = 'sure, the plan is {"subtasks": [1, 2]} as requested'
    assert extract_json(text) == {"subtasks": [1, 2]}


def test_extract_json_raises_on_no_json():
    with pytest.raises(ValueError):
        extract_json("no json anywhere in this text")
