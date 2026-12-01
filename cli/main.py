"""Command line entry: run a backtest, re-render its report, list strategies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(no_args_is_help=True, help="Point-in-time A-share backtesting framework")


def _emit(value: Any) -> None:
    typer.echo(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))


def _fail(exc: Exception) -> None:
    typer.echo(f"error: {exc}", err=True)
    raise typer.Exit(1) from exc


def _load_config(path: Path) -> dict[str, Any]:
    import yaml

    from orchestration.config import BacktestConfig

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("config must be a mapping")
    BacktestConfig.from_mapping(value)  # strict schema check before anything runs
    return value


@app.command()
def run(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="YAML config of the run."),
    artifacts: Path = typer.Option(Path("artifacts"), help="Directory that receives one sub-directory per run."),
    start: str | None = typer.Option(None, help="Override the first date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="Override the last date (YYYY-MM-DD)."),
) -> None:
    """Run one backtest and write equity, fills, rejections, config and an HTML report."""
    try:
        from orchestration.factory import run_backtest
        from reporting.output import write_run_artifacts

        effective = _load_config(config)
        if start is not None:
            effective["start"] = start
        if end is not None:
            effective["end"] = end
        result = run_backtest(effective)
        location = write_run_artifacts(result, artifacts, config=effective, snapshot=result.metadata.get("input_manifest"))
        _emit({"run_id": result.run_id, "artifacts": str(location),
               "diagnostics": len(result.metadata.get("runtime_diagnostics", ()))})
    except Exception as exc:
        _fail(exc)


@app.command()
def report(run_directory: Path = typer.Argument(..., exists=True), output: Path | None = typer.Option(None)) -> None:
    """Render a standalone HTML report from the artifacts of an earlier run."""
    try:
        from reporting.output import generate_html_report

        _emit({"report": str(generate_html_report(run_directory, output))})
    except Exception as exc:
        _fail(exc)


@app.command("strategies")
def list_strategies() -> None:
    """List the strategy packages found under strategies/."""
    import strategies

    _emit({"strategies": strategies.available()})


if __name__ == "__main__":
    app()
