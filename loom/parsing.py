"""Small, dependency-free helpers for pulling structured content back out of
raw LLM text -- fenced code blocks and JSON objects, tolerant of the usual
LLM habits (prose before/after, ```json fences, trailing commas)."""

from __future__ import annotations

import json
import re

_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


def extract_code(text: str) -> str:
    matches = _CODE_FENCE_RE.findall(text)
    if matches:
        return max(matches, key=len).strip()
    return text.strip()


def extract_json(text: str) -> dict | list:
    fenced = _JSON_FENCE_RE.search(text)
    candidate = fenced.group(1) if fenced else text

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    start_obj, start_arr = candidate.find("{"), candidate.find("[")
    starts = [s for s in (start_obj, start_arr) if s != -1]
    if not starts:
        raise ValueError(f"No JSON found in text: {text[:200]!r}")
    start = min(starts)
    open_ch = candidate[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth = 0
    for i in range(start, len(candidate)):
        if candidate[i] == open_ch:
            depth += 1
        elif candidate[i] == close_ch:
            depth -= 1
            if depth == 0:
                return json.loads(candidate[start : i + 1])
    raise ValueError(f"Unbalanced JSON in text: {text[:200]!r}")
