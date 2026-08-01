# loom

[![ci](https://github.com/sahiee-dev/loom/actions/workflows/ci.yml/badge.svg)](https://github.com/sahiee-dev/loom/actions/workflows/ci.yml)

Autonomous multi-agent research and execution platform. Loom breaks a goal
into subtasks, routes each one through specialized agents (planner, coder,
reviewer), and shares long-term vector memory across sessions so related
work benefits from what earlier sessions already learned.

```
                 ┌───────────┐
   goal ───────▶ │  planner  │──▶ subtasks (dependency graph)
                 └─────┬─────┘
                       │
           ┌───────────▼───────────┐
           │   per-subtask loop    │   (LangGraph StateGraph)
           │                       │
           │   coder ──▶ sandbox   │
           │     ▲          │      │
           │     └── review ◀┘      │  up to 3 attempts
           └───────────┬───────────┘
                       │
                 ┌─────▼─────┐
                 │  memory   │  vector store, shared across sessions
                 └───────────┘
```

- **planner** decomposes a goal into a small dependency-ordered set of
  concrete, independently-testable subtasks.
- **coder** writes a solution for one subtask; on failure it revises based
  on the reviewer's specific feedback rather than starting over.
- **reviewer** never overrides a measured result -- if the subtask's hidden
  tests passed, it's approved. If they didn't, it turns the raw
  traceback/output into one or two concrete, actionable sentences for the
  coder to act on.
- **memory** is a shared vector store (local by default, or Qdrant when
  `QDRANT_URL` is set) that every subtask, in every session, reads from and
  writes to -- so a task solved in one session can inform a *different*,
  later session working on something related.

## Failure handling

- A plan with an unresolvable dependency (the planner hallucinates an edge,
  or two subtasks depend on each other) doesn't hang -- `Loom.run()`
  detects the stuck state, marks those subtasks `abandoned` with a recorded
  reason, and returns instead of looping forever.
- Sandbox failures capture local variable values at the point of the
  assertion that failed, not just the exception name -- the reviewer gets
  something concrete to diagnose (`x = 5, y = 10` instead of bare
  `AssertionError`).
- A backend that's unreachable or rejects a model name raises `LLMError`
  with the backend, host, and model name in the message, and the CLI/API
  surface that as a clean error (`loom run` exits 1 with a message; the
  FastAPI service returns 502) instead of a raw stack trace.

## Why "first-pass execution rate" is a measured number here

Every generated solution is actually executed in a resource-capped
subprocess sandbox against hidden tests (`loom/sandbox.py`) -- pass/fail is
never self-reported by the model. See [`BENCHMARKS.md`](BENCHMARKS.md) for
the full methodology, real measured numbers, and an honest account of what
worked and what didn't (memory reuse measurably helped in some cases and
measurably hurt in one, traced back to a specific anchoring effect -- not
smoothed over). [`bench_results/`](bench_results) has the raw,
hash-chained proof: every LLM call and every sandbox execution from the
last benchmark run, plus a tamper-evident ledger you can independently
re-verify with:

```
loom verify --ledger-path bench_results/ledger.jsonl
```

## Install

```bash
pip install -e .
```

Runs against a local [Ollama](https://ollama.com) model by default (no API
key, no cost):

```bash
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5:7b
loom run "write a function that validates a US zip code"
```

Swap backends with environment variables -- `LOOM_BACKEND=openai` (works
against any OpenAI-compatible endpoint, including a self-hosted vLLM server
on a GPU pod) or `LOOM_BACKEND=anthropic`. Per-role model overrides:
`LOOM_PLANNER_MODEL`, `LOOM_CODER_MODEL`, `LOOM_REVIEWER_MODEL`.

## CLI

```bash
loom run "<goal>"          # freeform goal, smoke-tested execution
loom serve                 # FastAPI service on :8420
loom bench --mode all      # run the benchmark suite, writes bench_results/ (or --out to choose)
loom verify                # re-verify a result ledger's hash chain
```

## Docker

```bash
docker compose up --build
```

Starts the FastAPI service alongside a real Qdrant instance
(`docker-compose.yml`); point `LOOM_OLLAMA_HOST` at wherever your model
server actually runs.

## Limitations

- The sandbox is resource-capped and network-stripped, not a full security
  boundary -- it's built for grading self-generated benchmark/demo code
  locally, not for running untrusted third-party code.
- The default embedding backend (`HashingEmbedder`) is a deterministic local
  feature-hashing scheme, not a trained embedding model -- it's good enough
  to rank obviously-related text higher, upgraded automatically to a real
  Ollama embedding model (`nomic-embed-text`) when one is available.
- Benchmark numbers in `BENCHMARKS.md` reflect a 16-task suite of backend
  utility functions run against specific models on a specific date -- they
  describe *this system on this benchmark*, not a general claim about code
  generation quality.
