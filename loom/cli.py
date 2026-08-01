from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="loom: autonomous multi-agent research and execution platform")
console = Console()


@app.command()
def run(goal: str):
    """Run a single goal end to end (freeform, smoke-tested execution)."""
    from .llm import LLMError
    from .orchestrator import Loom

    try:
        loom = Loom()
        result = loom.run(goal)
    except LLMError as e:
        console.print(f"[red]error: {e}[/red]")
        raise typer.Exit(1)
    console.print_json(json.dumps(result, default=str))


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8420):
    """Start the FastAPI service. Defaults to localhost-only since /goals
    has no auth and triggers real code generation/execution -- pass
    --host 0.0.0.0 to intentionally expose it (e.g. inside a container,
    where the Docker CMD already does this explicitly)."""
    import uvicorn

    uvicorn.run("loom.api:app", host=host, port=port)


@app.command()
def bench(
    mode: str = typer.Option("all", help="'all' (default), 'baseline', 'full', or 'memory_ablation'"),
    out: str = typer.Option("bench_results", help="output directory for raw transcripts + ledger"),
    limit: int = typer.Option(0, help="limit number of tasks (0 = all)"),
):
    """Run the benchmark suite and write a hash-chained, independently
    reproducible result ledger to OUT."""
    from .bench.runner import run_benchmark
    from .llm import LLMError

    try:
        summary = run_benchmark(mode=mode, out_dir=out, limit=limit or None)
    except LLMError as e:
        console.print(f"[red]error: {e}[/red]")
        raise typer.Exit(1)
    table = Table(title=f"loom bench ({mode})")
    table.add_column("metric")
    table.add_column("value")
    for k, v in summary.items():
        table.add_row(k, str(v))
    console.print(table)


@app.command()
def verify(ledger_path: str = "bench_results/ledger.jsonl"):
    """Independently re-verify a benchmark result ledger's hash chain --
    proves the raw results file hasn't been edited after the run."""
    from .bench.ledger import ResultLedger

    ok, msg = ResultLedger.verify(ledger_path)
    color = "green" if ok else "red"
    console.print(f"[{color}]{msg}[/{color}]")
    raise typer.Exit(0 if ok else 1)


if __name__ == "__main__":
    app()
