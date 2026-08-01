"""Grades a generated code artifact against a set of hidden tests by
actually running it in a subprocess -- this is what makes "first-pass
execution rate" a measured number instead of an LLM's self-report.

Not a security sandbox against adversarial code: it's a resource-capped,
network-stripped, timeout-bounded subprocess suitable for grading
self-generated benchmark solutions locally. Isolation is via rlimits +
a scratch cwd + a stripped environment, not a container.
"""

from __future__ import annotations

import os
import resource
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from .models import ExecutionResult

_CPU_SECONDS = 10
_MEM_BYTES = 512 * 1024 * 1024  # 512MB
_WALL_TIMEOUT = 15.0

_HARNESS_TEMPLATE = '''
import json, traceback

_results = {{"passed": 0, "total": 0, "failures": []}}

{solution_code}

{test_code}

def _locals_at_failure(tb):
    while tb.tb_next is not None:
        tb = tb.tb_next
    out = {{}}
    for k, v in tb.tb_frame.f_locals.items():
        if k.startswith("__"):
            continue
        try:
            r = repr(v)
        except Exception:
            r = "<unrepr-able>"
        out[k] = r if len(r) <= 200 else r[:200] + "...(truncated)"
    return out

if __name__ == "__main__":
    test_fns = [obj for name, obj in list(globals().items())
                if name.startswith("test_") and callable(obj)]
    _results["total"] = len(test_fns)
    for fn in test_fns:
        try:
            fn()
            _results["passed"] += 1
        except Exception as e:
            tb_text = traceback.format_exc(limit=2)
            local_vars = _locals_at_failure(e.__traceback__)
            detail = f"{{fn.__name__}}: {{tb_text}}variables at point of failure: {{local_vars}}"
            _results["failures"].append(detail)
    print("__LOOM_RESULT__" + json.dumps(_results))
'''


def _limit_resources() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (_CPU_SECONDS, _CPU_SECONDS))
    if sys.platform.startswith("linux"):
        # macOS's RLIMIT_AS accounting counts reserved (not resident) address
        # space, which the interpreter itself already exceeds at startup --
        # the limit is meaningful on Linux, a no-op here to avoid false failures.
        try:
            resource.setrlimit(resource.RLIMIT_AS, (_MEM_BYTES, _MEM_BYTES))
        except ValueError:
            pass
    try:
        os.setsid()
    except OSError:
        pass


def run_in_sandbox(subtask_id: str, solution_code: str, test_code: str) -> ExecutionResult:
    harness = _HARNESS_TEMPLATE.format(
        solution_code=textwrap.indent(solution_code, ""),
        test_code=textwrap.indent(test_code, ""),
    )

    with tempfile.TemporaryDirectory(prefix="loom_sandbox_") as tmp:
        script_path = Path(tmp) / "harness.py"
        script_path.write_text(harness)

        env = {
            "PATH": "/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": "",
        }

        start = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=_WALL_TIMEOUT,
                preexec_fn=_limit_resources if os.name == "posix" else None,
            )
            duration = time.time() - start
            stdout, stderr = proc.stdout, proc.stderr
            timed_out = False
        except subprocess.TimeoutExpired as e:
            duration = time.time() - start
            stdout = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr = (e.stderr or b"").decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
            stderr += "\n[loom-sandbox] wall clock timeout"
            timed_out = True

        marker = "__LOOM_RESULT__"
        tests_passed = 0
        tests_total = 0
        if marker in stdout:
            import json

            payload = stdout.split(marker, 1)[1].strip().splitlines()[0]
            try:
                parsed = json.loads(payload)
                tests_passed = parsed["passed"]
                tests_total = parsed["total"]
            except Exception:
                pass

        success = (not timed_out) and tests_total > 0 and tests_passed == tests_total
        return ExecutionResult(
            subtask_id=subtask_id,
            success=success,
            stdout=stdout[-4000:],
            stderr=stderr[-4000:],
            duration_s=round(duration, 3),
            tests_passed=tests_passed,
            tests_total=tests_total,
        )
