"""Benchmark harness. Produces three genuinely-measured comparisons instead
of asserting numbers:

  1. baseline vs full pipeline: single-shot coder call (no retries, no
     memory) vs the coder+reviewer retry loop (up to 3 attempts), on the
     full 16-task suite. This is what "first-pass execution rate" means
     here, and it's measured by actually executing the generated code
     against hidden tests -- not self-reported by the model.

  2. first-attempt vs final: within the full pipeline, how much of the gain
     comes from the retry loop itself vs the first attempt already being
     better (because it has memory context).

  3. memory-on vs memory-off ablation on the 8 "B" variant tasks: each B
     task is a related-but-distinct problem from its "A" sibling (which
     always runs first). Comparing B's outcome when the shared memory store
     already holds A's decisions/errors, against a fresh run of the same B
     task against an empty store, is what grounds "cross-session contextual
     consistency" in an actual measurement.

Every LLM call and every sandbox execution is logged verbatim to
`<out_dir>/transcripts/` and summarized into a hash-chained ledger at
`<out_dir>/ledger.jsonl` (see loom.bench.ledger) so the numbers here can be
independently re-derived and the raw evidence checked for tampering.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

from ..agents import CoderAgent, MemoryAgent, ReviewerAgent
from ..llm import LoggingLLMClient, get_client
from ..memory import LocalVectorStore
from ..models import SubTask
from ..orchestrator import build_subtask_graph
from ..sandbox import run_in_sandbox
from .ledger import ResultLedger
from .tasks import TASKS, BenchTask


def _run_single_shot(coder: CoderAgent, task: BenchTask) -> dict:
    subtask = SubTask(id=task.id, description=task.description)
    t0 = time.time()
    code = coder.write_code(subtask)
    result = run_in_sandbox(task.id, code.code, task.test_code)
    return {
        "task_id": task.id,
        "family": task.family,
        "variant": task.variant,
        "success": result.success,
        "tests_passed": result.tests_passed,
        "tests_total": result.tests_total,
        "duration_s": round(time.time() - t0, 3),
        "code": code.code,
        "stderr_tail": result.stderr[-1000:],
    }


def _run_full_pipeline(
    graph, memory: MemoryAgent, task: BenchTask, session_id: str, exclude_self: bool
) -> dict:
    subtask = SubTask(id=task.id, description=task.description)
    t0 = time.time()
    mem_context = memory.context_for(task.description, exclude_session=session_id if exclude_self else "__none__")

    states = list(
        graph.stream(
            {"subtask": subtask, "memory_context": mem_context, "test_code": task.test_code, "attempts": 0},
            stream_mode="values",
        )
    )
    first_result = next((s["result"] for s in states if s.get("result") is not None), None)
    final_state = states[-1]

    if final_state["verdict"].approved:
        memory.record_solution(session_id, task.description, final_state["code"].code, final_state["attempts"])
    else:
        memory.record_error(
            session_id,
            f"struggled with '{task.description}': " + "; ".join(final_state["verdict"].reasons),
        )

    return {
        "task_id": task.id,
        "family": task.family,
        "variant": task.variant,
        "first_attempt_success": bool(first_result and first_result.success),
        "final_success": final_state["verdict"].approved,
        "attempts": final_state["attempts"],
        "duration_s": round(time.time() - t0, 3),
        "memory_context_used": bool(mem_context),
        "code": final_state["code"].code,
        "stderr_tail": final_state["result"].stderr[-1000:],
    }


def _summarize_rate(records: list[dict], key: str) -> float:
    if not records:
        return 0.0
    return round(100.0 * sum(1 for r in records if r[key]) / len(records), 1)


def run_benchmark(mode: str = "all", out_dir: str = "bench_results", limit: int | None = None) -> dict:
    out = Path(out_dir)
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    ledger = ResultLedger(out / "ledger.jsonl")

    tasks = TASKS[:limit] if limit else TASKS
    b_tasks = [t for t in tasks if t.variant == "B"]

    run_meta: dict[str, Any] = {
        "backend": get_client("coder").model,
        "python": platform.python_version(),
        "started_at": time.time(),
    }
    ledger.append({"event": "run_start", "mode": mode, "meta": run_meta})

    summary: dict = {}

    # ---- phase 1: baseline (single-shot, no memory, no retries) ----
    if mode in ("all", "baseline"):
        coder_client = LoggingLLMClient(get_client("coder"))
        coder = CoderAgent(coder_client)
        baseline_records = [_run_single_shot(coder, t) for t in tasks]
        (out / "transcripts" / "baseline_llm_calls.json").write_text(json.dumps(coder_client.log, indent=2))
        (out / "transcripts" / "baseline_results.json").write_text(json.dumps(baseline_records, indent=2))
        for r in baseline_records:
            ledger.append({"event": "baseline_task", **{k: v for k, v in r.items() if k != "code"}})
        summary["baseline_first_pass_rate_pct"] = _summarize_rate(baseline_records, "success")
        summary["baseline_n_tasks"] = len(baseline_records)

    # ---- phase 2: full pipeline (coder + reviewer retry loop + shared memory) ----
    full_records: list[dict] = []
    if mode in ("all", "full"):
        coder_client = LoggingLLMClient(get_client("coder"))
        reviewer_client = LoggingLLMClient(get_client("reviewer"))
        coder = CoderAgent(coder_client)
        reviewer = ReviewerAgent(reviewer_client)
        graph = build_subtask_graph(coder, reviewer)
        store_full = LocalVectorStore(path=out / "memory_full.jsonl")
        memory = MemoryAgent(store_full)

        for t in tasks:
            session_id = f"bench-{t.id}"
            rec = _run_full_pipeline(graph, memory, t, session_id, exclude_self=True)
            full_records.append(rec)

        (out / "transcripts" / "full_coder_llm_calls.json").write_text(json.dumps(coder_client.log, indent=2))
        (out / "transcripts" / "full_reviewer_llm_calls.json").write_text(json.dumps(reviewer_client.log, indent=2))
        (out / "transcripts" / "full_results.json").write_text(json.dumps(full_records, indent=2))
        for r in full_records:
            ledger.append({"event": "full_task", **{k: v for k, v in r.items() if k != "code"}})

        summary["full_first_attempt_pass_rate_pct"] = _summarize_rate(full_records, "first_attempt_success")
        summary["full_final_pass_rate_pct"] = _summarize_rate(full_records, "final_success")
        summary["full_avg_attempts"] = round(sum(r["attempts"] for r in full_records) / len(full_records), 2)
        summary["full_n_tasks"] = len(full_records)

    # ---- phase 3: memory ablation on B-variant tasks ----
    if mode in ("all", "memory_ablation") and b_tasks:
        coder_client = LoggingLLMClient(get_client("coder"))
        reviewer_client = LoggingLLMClient(get_client("reviewer"))
        coder = CoderAgent(coder_client)
        reviewer = ReviewerAgent(reviewer_client)
        graph = build_subtask_graph(coder, reviewer)
        store_empty = LocalVectorStore(path=out / "memory_ablation_empty.jsonl")
        memory_off = MemoryAgent(store_empty)

        memory_off_records = []
        for t in b_tasks:
            session_id = f"ablation-{t.id}"
            rec = _run_full_pipeline(graph, memory_off, t, session_id, exclude_self=False)
            rec["memory_context_used"] = False  # empty store: never has anything to retrieve
            memory_off_records.append(rec)

        (out / "transcripts" / "ablation_llm_calls.json").write_text(
            json.dumps({"coder": coder_client.log, "reviewer": reviewer_client.log}, indent=2)
        )
        (out / "transcripts" / "ablation_memory_off_results.json").write_text(
            json.dumps(memory_off_records, indent=2)
        )
        for r in memory_off_records:
            ledger.append({"event": "ablation_memory_off_task", **{k: v for k, v in r.items() if k != "code"}})

        memory_on_records = [r for r in full_records if r["variant"] == "B"] if full_records else []
        if memory_on_records:
            on_avg_attempts = sum(r["attempts"] for r in memory_on_records) / len(memory_on_records)
            on_avg_duration = sum(r["duration_s"] for r in memory_on_records) / len(memory_on_records)
            off_avg_attempts = sum(r["attempts"] for r in memory_off_records) / len(memory_off_records)
            off_avg_duration = sum(r["duration_s"] for r in memory_off_records) / len(memory_off_records)

            summary["memory_on_final_pass_rate_pct"] = _summarize_rate(memory_on_records, "final_success")
            summary["memory_off_final_pass_rate_pct"] = _summarize_rate(memory_off_records, "final_success")
            summary["memory_on_avg_attempts"] = round(on_avg_attempts, 2)
            summary["memory_off_avg_attempts"] = round(off_avg_attempts, 2)
            summary["memory_on_avg_duration_s"] = round(on_avg_duration, 2)
            summary["memory_off_avg_duration_s"] = round(off_avg_duration, 2)
            if off_avg_duration > 0:
                summary["memory_cycle_time_reduction_pct"] = round(
                    100.0 * (1 - on_avg_duration / off_avg_duration), 1
                )

    run_meta["finished_at"] = time.time()
    run_meta["wall_clock_s"] = round(run_meta["finished_at"] - run_meta["started_at"], 1)
    summary["wall_clock_s"] = run_meta["wall_clock_s"]
    ledger.append({"event": "run_end", "mode": mode, "summary": summary})

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    verified, msg = ResultLedger.verify(out / "ledger.jsonl")
    summary["ledger_verified"] = verified
    summary["ledger_verify_message"] = msg
    return summary
