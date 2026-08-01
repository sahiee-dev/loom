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
(stdout/stderr/timing) is saved verbatim under `bench_results/transcripts/`.
A SHA-256 hash-chained ledger at `bench_results/ledger.jsonl` covers every
event in the run -- re-verify it yourself:

```
loom verify --ledger-path bench_results/ledger.jsonl
```

Model: `qwen2.5-coder:32b` (coder) / `qwen2.5:32b` (planner, reviewer), served
by Ollama on a RunPod H100 80GB. Run on 2026-08-01, wall clock 271.9s for all
three phases.

## Results (measured, `bench_results/summary.json`)

| Metric | Value |
|---|---|
| Baseline first-pass rate | 93.8% (15/16) |
| Full pipeline first-attempt pass rate | 93.8% (15/16) |
| Full pipeline final pass rate (after up to 3 attempts) | 93.8% (15/16) |
| Full pipeline avg. attempts per task | 1.12 |
| Memory-on final pass rate (B tasks, n=8) | 87.5% (7/8) |
| Memory-off final pass rate (B tasks, n=8, empty store) | 100% (8/8) |
| Memory-on avg. duration per B task | 13.45s |
| Memory-off avg. duration per B task | 3.26s |

## What actually happened (root cause, not just the aggregate)

The headline numbers look like "memory made things worse," and by these
numbers alone, on this run, it did. But the aggregate hides a more specific
story that a hash-chained transcript lets you actually trace:

- **Baseline and full pipeline failed *different* tasks**, not the same one.
  Baseline failed `parse_iso_date_a`; the full pipeline passed it on the
  first attempt but failed `email_extraction_b` instead. At n=16 with
  nonzero sampling temperature, a single-task swap like this is consistent
  with ordinary sampling variance between independent runs, not a
  demonstrated effect of the retry/review loop -- the retry loop was only
  actually exercised once in this run (on `email_extraction_b`), and it did
  **not** recover that failure across 3 attempts.

- **The one real regression, `email_extraction_b`, traces to a specific
  anchoring effect.** Baseline (no memory) wrote a self-contained regex
  (`[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}`) that happens to stop at
  the first non-letter character in the TLD, which incidentally handles a
  hidden-test case where an email is immediately followed by a
  sentence-ending period. With memory primed on the sibling task's
  `validate_email` solution -- correctly retrieved, and containing real,
  reusable code rather than a bare confirmation -- the coder built
  `extract_emails` on top of a looser regex plus that `validate_email`
  helper. That combination lets the regex greedily swallow the trailing
  period into the match, `validate_email` correctly rejects the
  now-malformed domain (matching its own written spec), and the email is
  dropped from the output entirely. Three review-guided retries never
  found the actual fix (strip trailing punctuation before validating, or
  tighten the extraction regex). The memory-off ablation, run with the
  identical retry/review architecture minus memory context, got this task
  right on the first attempt with a different, unanchored approach.

- **The duration gap is dominated by that single outlier.** The other 7 of
  8 memory-on tasks ran in 2.4-5.8s each, in the same range as memory-off.
  `email_extraction_b` alone took 79.2s (3 failed sandbox+LLM round trips
  instead of 1). With n=8, one stuck task swings the average by itself --
  this is not evidence that memory context is systematically ~4x slower,
  it's evidence that this specific failure was expensive.

## Reading these numbers honestly

- This is a 16-task suite of self-contained utility functions, not a
  representative sample of real backend engineering work. Numbers describe
  *this system on this benchmark, on this date*, not a general claim.
- On this run, at this sample size, memory reuse did not measurably help,
  and on one task it actively hurt by anchoring the coder to a previous
  solution's approach when an independent attempt would have avoided the
  edge case. That is a real, reproducible finding (transcripts included),
  not a bug in the measurement -- and a legitimate risk of any
  memory-augmented coding agent, not unique to this implementation.
- The retry/review loop had exactly one opportunity to prove its value in
  this run and did not take it. A larger task suite, or one with more
  first-attempt failures, would be needed to say anything statistically
  meaningful about retry recovery rate.
- A prior run (before `MemoryAgent.record_solution` existed, when memory
  stored only a bare "solved in N attempts" sentence with no actual code)
  showed the same qualitative pattern -- memory not helping, on the same
  task -- for a different, simpler reason: there was no real content to
  retrieve. Giving memory the actual solution code (this run) ruled that
  explanation out and surfaced the anchoring effect instead, which is a
  more interesting and more honest result than "memory works."
