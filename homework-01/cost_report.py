"""Homework 1: Lesson 05 cost report, Homework 1 answers (Q1-Q7), and Learning-in-Public post.

Reads the metrics.json produced by generate_calendar.py, adds Job startup time, and
computes fixed cost F, marginal cost c, projected cost per asset at N=1, 12, 100, 1000,
and optional self-host breakeven against a per-call API.
"""

from __future__ import annotations

import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

console = Console()

DEFAULT_CREATIVE_IDEA = (
    "A 12-month motivational wall calendar featuring cohesive fine-art seasonal landscapes "
    "(from January sunrise to December aurora), paired with original motivational quotes. "
    "I chose this topic because a 12-asset calendar naturally fits one batch GPU run and can "
    "scale into a personalized media factory in later modules."
)


def compute_startup_s(created_at: str, started_at: str) -> float:
    """Compute Job startup duration in seconds from ISO-8601 created_at and started_at timestamps."""
    created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    started = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    elapsed = (started - created).total_seconds()
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(
            f"started_at ({started_at}) must be at or after created_at ({created_at})"
        )
    return round(elapsed, 3)


def calculate_cost(
    startup_s: float,
    load_s: float,
    latency_s: list[float],
    price_per_hour: float,
    counts: tuple[int, ...] | list[int] = (1, 12, 100, 1000),
    idle_s: float = 0.0,
    api_price: float | None = None,
) -> dict[str, Any]:
    """Compute marginal cost c, fixed cost F, projected cost per asset at N, and API breakeven."""
    values = [startup_s, load_s, *latency_s, price_per_hour, idle_s]
    if not latency_s or any(
        v is None or isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in values
    ):
        raise ValueError("Need finite nonnegative startup, load and latency measurements")
    if not counts or any(n < 1 for n in counts):
        raise ValueError("Asset counts must be positive")
    if api_price is not None and (not math.isfinite(api_price) or api_price < 0):
        raise ValueError("Invalid API price")

    rate = price_per_hour / 3600.0
    t_gen = statistics.median(latency_s)
    marginal = rate * t_gen
    fixed = rate * (startup_s + load_s + idle_s)
    breakeven = None
    if api_price is not None:
        breakeven = max(1, math.ceil(fixed / (api_price - marginal))) if api_price > marginal else 0

    return {
        "rate_usd_per_s": rate,
        "median_gen_s": t_gen,
        "marginal_compute_usd": marginal,
        "fixed_run_usd": fixed,
        "projected_compute_usd_per_asset": {str(n): fixed / n + marginal for n in counts},
        "breakeven_assets": breakeven,
    }


def _match_gpu(text: str | None) -> str | None:
    lower = (text or "").lower()
    if "h100" in lower:
        return "H100"
    if "h200" in lower:
        return "H200"
    if "l40s" in lower:
        return "L40S"
    if "rtx6000" in lower or "rtx pro 6000" in lower:
        return "RTX PRO 6000"
    return None


def _infer_gpu_choice(platform: str | None, gpu: str | None) -> str:
    """Map CUDA device name (preferred) or Nebius platform to Homework 1 Q5 options."""
    return _match_gpu(gpu) or _match_gpu(platform) or "Other"


def _resolve_startup_s(
    startup_s: float | None,
    job_created_at: str | None,
    job_started_at: str | None,
) -> float:
    if startup_s is not None:
        if startup_s < 0 or not math.isfinite(startup_s):
            raise typer.BadParameter("--startup-s must be a finite nonnegative number")
        return startup_s
    if job_created_at and job_started_at:
        try:
            return compute_startup_s(job_created_at, job_started_at)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    raise typer.BadParameter(
        "Provide either --startup-s or both --job-created-at and --job-started-at."
    )


def _format_usd(amount: float) -> str:
    return f"${amount:.6f}" if amount < 0.01 else f"${amount:.4f}"


app = typer.Typer(add_completion=False)


@app.command()
def main(
    metrics: Annotated[
        Path,
        typer.Option(exists=True, dir_okay=False, help="Path to metrics.json from generate_calendar.py."),
    ],
    price_per_hour: Annotated[
        float,
        typer.Option(min=0.0, help="GPU hourly price in USD (e.g. 0.90 for preemptible H100 spot)."),
    ],
    startup_s: Annotated[
        float | None,
        typer.Option(help="Job startup time in seconds (Create -> RUNNING)."),
    ] = None,
    job_created_at: Annotated[
        str | None,
        typer.Option(help="ISO-8601 created_at from `nebius ai job get <job_ID>`."),
    ] = None,
    job_started_at: Annotated[
        str | None,
        typer.Option(help="ISO-8601 started_at from `nebius ai job get <job_ID>`."),
    ] = None,
    api_price: Annotated[
        float | None,
        typer.Option(min=0.0, help="Optional per-call API price in USD per image for breakeven."),
    ] = None,
    code_url: Annotated[
        str,
        typer.Option(help="Public repository link for the Learning-in-Public post."),
    ] = "<YOUR_GITHUB_REPO_URL>",
    out_json: Annotated[
        Path | None,
        typer.Option(help="Optional path to save the computed cost summary JSON."),
    ] = None,
) -> None:
    """Compute Homework 1 cost breakdown, Q1-Q7 answers, and Learning-in-Public post."""
    resolved_startup = _resolve_startup_s(startup_s, job_created_at, job_started_at)
    data = json.loads(metrics.read_text(encoding="utf-8"))

    latencies_map = data["latency_s"]
    latencies = [float(v) for v in latencies_map.values()]
    load_s = float(data["load_s"])
    n_assets = int(data.get("n", len(latencies)))
    counts = tuple(dict.fromkeys((1, n_assets, 100, 1000)))

    cost = calculate_cost(
        startup_s=resolved_startup,
        load_s=load_s,
        latency_s=latencies,
        price_per_hour=price_per_hour,
        counts=counts,
        api_price=api_price,
    )

    first_s = float(data.get("first_s", latencies[0]))
    median_s = cost["median_gen_s"]
    gpu_choice = _infer_gpu_choice(data.get("platform"), data.get("gpu"))
    model_name = data["model"]
    modality = data.get("modality", "Image")
    run_mode = data.get("run_mode", "Job")

    summary_table = Table(title="Homework 1 Cost Report (Lesson 05 Formula)")
    summary_table.add_column("Metric", style="bold")
    summary_table.add_column("Value", justify="right")
    summary_table.add_row("Model", model_name)
    summary_table.add_row("Assets in run (n)", str(n_assets))
    summary_table.add_row("GPU / Platform", f"{gpu_choice} ({data.get('platform') or 'n/a'})")
    summary_table.add_row("Hourly rate", f"${price_per_hour:.4f} / h (${cost['rate_usd_per_s']:.6f} / s)")
    summary_table.add_row("Startup time (t_start)", f"{resolved_startup:.3f} s")
    summary_table.add_row("Model load time (t_load)", f"{load_s:.3f} s")
    summary_table.add_row("First asset time", f"{first_s:.3f} s")
    summary_table.add_row("Median generation time (t_gen)", f"{median_s:.3f} s")
    summary_table.add_row("Fixed cost per run (F)", _format_usd(cost["fixed_run_usd"]))
    summary_table.add_row("Marginal cost per asset (c)", _format_usd(cost["marginal_compute_usd"]))
    if api_price is not None:
        breakeven_label = (
            f"{cost['breakeven_assets']} assets/run"
            if cost["breakeven_assets"]
            else "never (0) — API <= marginal cost"
        )
        summary_table.add_row(f"Breakeven vs API (${api_price:.4f}/asset)", breakeven_label)
    console.print(summary_table)

    proj_table = Table(title="Projected Compute Cost by Batch Size (F / N + c)")
    proj_table.add_column("Batch size (N)", justify="right", style="bold")
    proj_table.add_column("Cost per asset (USD)", justify="right")
    proj_table.add_column("Total run cost (USD)", justify="right")
    for count_str, per_asset in cost["projected_compute_usd_per_asset"].items():
        count_int = int(count_str)
        proj_table.add_row(
            count_str,
            _format_usd(per_asset),
            f"${per_asset * count_int:.4f}",
        )
    console.print(proj_table)

    cost_1000 = cost["projected_compute_usd_per_asset"]["1000"]
    console.print("\n[bold]Homework 1 Answers (Q1-Q7)[/bold]")
    console.print(f"Q1 (Creative idea): {DEFAULT_CREATIVE_IDEA}")
    console.print(f"Q2 (Model): {model_name}")
    console.print(f"Q3 (Modality): {modality}")
    console.print(f"Q4 (How you ran it): {run_mode}")
    console.print(f"Q5 (GPU): {gpu_choice}")
    console.print(f"Q6 (Median generation time, s): {median_s:.3f}")
    console.print(f"Q7 (Projected cost per asset at N=1000, USD): {cost_1000:.6f}")

    linkedin_post = (
        "Completed Module 1 of Production AI Agents for Generative Media!\n\n"
        f"I ran {model_name} on Nebius Serverless AI as a batch Job and generated this calendar image (attached).\n"
        f"It takes {median_s:.2f} s to generate one asset (median of {n_assets}).\n"
        f"At 1000 assets, one costs about ${cost_1000:.5f}.\n\n"
        f"The idea: {DEFAULT_CREATIVE_IDEA}\n\n"
        f"My code: {code_url}\n\n"
        "@DataTalksClub @Nebius"
    )
    console.print("\n[bold]Learning in Public (LinkedIn Post Template)[/bold]")
    console.print(linkedin_post)

    if out_json is not None:
        payload = {
            "model": model_name,
            "modality": modality,
            "run_mode": run_mode,
            "gpu": gpu_choice,
            "platform": data.get("platform"),
            "region": data.get("region"),
            "billing": data.get("billing"),
            "n": n_assets,
            "price_per_hour_usd": price_per_hour,
            "startup_s": resolved_startup,
            "load_s": load_s,
            "first_s": first_s,
            "median_gen_s": median_s,
            "api_price_usd": api_price,
            **cost,
            "homework_answers": {
                "q1_idea": DEFAULT_CREATIVE_IDEA,
                "q2_model": model_name,
                "q3_modality": modality,
                "q4_run_mode": run_mode,
                "q5_gpu": gpu_choice,
                "q6_median_gen_s": round(median_s, 3),
                "q7_projected_cost_n1000_usd": round(cost_1000, 6),
            },
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        console.print(f"\nSaved cost summary JSON to {out_json}")


if __name__ == "__main__":
    app()
