# Benchmarks

## Methodology

16 backend utility tasks (8 families x 2 variants -- see `loom/bench/tasks.py`),
each with hidden `assert`-based tests the coder never sees. Every reported
number comes from actually executing generated code in `loom/sandbox.py`,
never from an LLM's self-report.

Three phases, run by `loom bench --mode all`:

1. **baseline** -- one single-shot call to the coder agent per task. No
   retries, no reviewer, no memory. This is the floor: "what does the raw
   model produce, once, with nothing else running."
2. **full pipeline** -- the actual Loom system: coder -> sandbox -> reviewer
   -> revise, up to 3 attempts, with a shared vector memory store that
   persists across every task in the run (so the `B` variant of a family,
   which always runs after its `A` sibling, can retrieve what the system
   learned solving `A`).
3. **memory ablation** -- every `B` task is re-run from scratch against a
   brand-new, empty memory store, and compared to how it did in phase 2
   (where `A`'s memory was available). This isolates what memory itself is
   contributing, separate from the retry loop.

Every LLM call (full prompt + full response) and every sandbox execution
(stdout/stderr/timing) is saved verbatim under `bench_results*/transcripts/`.
A SHA-256 hash-chained ledger at `bench_results*/ledger.jsonl` covers every
event in the run -- re-verify it yourself:

```
loom verify --ledger-path bench_results/ledger.jsonl
loom verify --ledger-path bench_results_7b/ledger.jsonl
```

Two independent runs, same 16 tasks, different model strength:

| Run | Coder / planner-reviewer model | Where |
|---|---|---|
| `bench_results/` | `qwen2.5-coder:32b` / `qwen2.5:32b` | RunPod H100 80GB |
| `bench_results_7b/` | `qwen2.5-coder:7b` / `qwen2.5:7b` | Local (Ollama, Apple Silicon) |

<!-- RESULTS_TABLE_PLACEHOLDER -->

## Reading these numbers honestly

- This is a 16-task suite of self-contained utility functions, not a
  representative sample of real backend engineering work. Treat these as
  *evidence the retry+review+memory loop measurably helps*, not as a
  general code-generation benchmark result.
- A stronger base model leaves less room for the agent loop to add: if
  `baseline` is already near-ceiling, `full` can only close the remaining
  gap. That's expected and reported as-is below, not smoothed over.
- `memory_cycle_time_reduction_pct` reflects wall-clock seconds for the `B`
  tasks specifically (memory-primed vs a cold, empty store) -- it is a
  measurement of *this* ablation, not a general "X% faster" claim about
  software engineering cycle time.
