"""Homework 1: Batch GPU Media Worker for a 12-month motivational wall calendar.

Runs Efficient-Large-Model/Sana_1600M_1024px_diffusers once to generate all calendar
images in a single Nebius Serverless Job (or locally with --dry-run to validate inputs).
Outputs are written once directly to <out> so it is safe on mounted Object Storage buckets.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import io
import json
import statistics
import time
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from pydantic import BaseModel, Field
from rich.console import Console

if TYPE_CHECKING:
    from diffusers import SanaPipeline
    from PIL import Image

MODEL_ID = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
MODEL_REVISION = "ac0da2ff55fbe434795be0dce883042e4d49e2fc"
VARIANT = "fp16"

DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_STEPS = 20
DEFAULT_GUIDANCE_SCALE = 4.5
DEFAULT_NEGATIVE_PROMPT = (
    "text, words, letters, watermark, signature, logo, blurry, low quality, deformed"
)
DEFAULT_MONTHS_CSV = Path(__file__).resolve().parent / "months.csv"

console = Console(soft_wrap=True, markup=False)


def log(message: str) -> None:
    """Print one single-line timestamped log message for `nebius ai job logs`."""
    console.print(f"{time.strftime('%H:%M:%S')} {message}")


class Billing(StrEnum):
    """How the Serverless Job is billed (passed via CLI flags)."""

    REGULAR = "regular"
    PREEMPTIBLE = "preemptible"


class MonthRecord(BaseModel):
    """Validated row from months.csv."""

    id: str = Field(min_length=1)
    month: str = Field(min_length=1)
    theme: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    seed: int = Field(ge=0)
    prompt: str = Field(min_length=1)


class AssetMetric(BaseModel):
    """Metadata and integrity hash for one generated calendar image."""

    id: str
    month: str
    file: str
    seed: int
    latency_s: float
    sha256: str
    bytes: int


class RunMetrics(BaseModel):
    """Whole-run timings and summary written to <out>/metrics.json."""

    model: str
    model_revision: str | None
    modality: str = "Image"
    run_mode: str = "Job"
    n: int
    months_csv: str
    width: int
    height: int
    num_inference_steps: int
    guidance_scale: float
    gpu: str | None = None
    load_vram_gb: float | None = None
    peak_vram_gb: float | None = None
    region: str | None = None
    platform: str | None = None
    preset: str | None = None
    billing: Billing | None = None
    started_at: str
    finished_at: str
    runtime_s: float
    load_s: float
    latency_s: dict[str, float]
    first_s: float
    median_s: float
    mean_s: float
    assets: list[AssetMetric]


def validate_dimension(value: int, name: str) -> int:
    """Validate that an image side is a multiple of 32 between 256 and 2048."""
    if not 256 <= value <= 2048 or value % 32 != 0:
        raise ValueError(f"{name} must be a multiple of 32 between 256 and 2048, got {value}")
    return value


def load_months(csv_path: Path, limit: int | None = None) -> list[MonthRecord]:
    """Load and validate calendar rows from CSV."""
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")
    selected = rows[:limit] if limit is not None else rows
    records = [MonthRecord.model_validate(row) for row in selected]
    if not records:
        raise ValueError(f"No records selected from {csv_path}")
    return records


def load_sana_pipeline(
    model_id: str = MODEL_ID,
    revision: str | None = MODEL_REVISION,
    variant: str = VARIANT,
) -> tuple[SanaPipeline, float, float]:
    """Load Sana onto CUDA once and return (pipeline, load_s, load_vram_gb)."""
    import torch
    from diffusers import SanaPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run this worker on a GPU runtime")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()

    pipe = SanaPipeline.from_pretrained(
        model_id,
        revision=revision,
        variant=variant,
        torch_dtype=torch.float16,
    ).to("cuda")
    # Sana recipe: keep text_encoder and VAE in bf16 to prevent black images.
    pipe.text_encoder.to(torch.bfloat16)
    pipe.vae.to(torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)

    torch.cuda.synchronize()
    load_s = round(time.perf_counter() - start, 3)
    load_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    return pipe, load_s, load_vram_gb


def generate_one(
    pipe: SanaPipeline,
    record: MonthRecord,
    *,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    negative_prompt: str,
) -> tuple[Image.Image, float, float]:
    """Generate a single calendar illustration and measure synchronized GPU latency."""
    import torch

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()

    generator = torch.Generator(device="cuda").manual_seed(record.seed)
    image = pipe(
        prompt=record.prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        negative_prompt=negative_prompt,
        generator=generator,
    ).images[0]

    torch.cuda.synchronize()
    latency_s = round(time.perf_counter() - start, 3)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    return image, latency_s, peak_vram_gb


def free_gpu() -> None:
    """Release CUDA memory after generation completes."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_name() -> str | None:
    """Return CUDA device name if available."""
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        return None


def _save_png_once(image: Image.Image, target: Path) -> tuple[str, int]:
    """Write a PNG file once directly to target and return (sha256, bytes)."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    data = buf.getvalue()
    target.write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


def run(
    *,
    months_csv: Path = DEFAULT_MONTHS_CSV,
    n: int = 12,
    out: Path = Path("runs/hw1-calendar"),
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    steps: int = DEFAULT_STEPS,
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    region: str | None = "eu-north1",
    platform: str | None = "gpu-h100-sxm",
    preset: str | None = "1gpu-16vcpu-200gb",
    billing: Billing | None = Billing.PREEMPTIBLE,
    dry_run: bool = False,
) -> Path | None:
    """Execute the 12-month calendar batch generation or validate configuration in dry-run mode."""
    validate_dimension(width, "width")
    validate_dimension(height, "height")
    records = load_months(months_csv, limit=n)

    log(
        f"Calendar worker | model={MODEL_ID} ({MODEL_REVISION[:8]}) | "
        f"records={len(records)} | size={width}x{height} | steps={steps} | "
        f"platform={platform} | preset={preset} | billing={billing}"
    )

    if dry_run:
        log("Dry run enabled: skipping GPU model load and image generation.")
        for i, rec in enumerate(records, 1):
            log(
                f"[dry-run {i}/{len(records)}] {rec.id} ({rec.month}) | "
                f"theme={rec.theme!r} | seed={rec.seed} | prompt={rec.prompt[:72]}..."
            )
        log(f"Dry run complete. Would write outputs to {out}")
        return None

    started_at = datetime.now(UTC).isoformat()
    run_start = time.perf_counter()

    images_dir = out / "images"
    metadata_dir = out / "metadata"
    images_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    pipe, load_s, load_vram_gb = load_sana_pipeline(MODEL_ID, MODEL_REVISION, VARIANT)
    log(f"Model loaded in {load_s:.3f} s | load_vram={load_vram_gb:.2f} GB")

    latencies: dict[str, float] = {}
    assets: list[AssetMetric] = []
    max_vram_gb = load_vram_gb

    try:
        for i, rec in enumerate(records, 1):
            image, latency_s, peak_vram_gb = generate_one(
                pipe,
                rec,
                width=width,
                height=height,
                steps=steps,
                guidance_scale=guidance_scale,
                negative_prompt=negative_prompt,
            )
            max_vram_gb = max(max_vram_gb, peak_vram_gb)

            filename = f"{rec.id}_{rec.month.lower()}.png"
            image_path = images_dir / filename
            sha256, num_bytes = _save_png_once(image, image_path)

            asset = AssetMetric(
                id=rec.id,
                month=rec.month,
                file=f"images/{filename}",
                seed=rec.seed,
                latency_s=latency_s,
                sha256=sha256,
                bytes=num_bytes,
            )
            assets.append(asset)
            latencies[rec.id] = latency_s

            meta_payload: dict[str, Any] = {
                **rec.model_dump(),
                "file": asset.file,
                "sha256": sha256,
                "bytes": num_bytes,
                "latency_s": latency_s,
                "model": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "width": width,
                "height": height,
                "num_inference_steps": steps,
                "guidance_scale": guidance_scale,
            }
            (metadata_dir / f"{rec.id}.json").write_text(
                json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8"
            )
            log(
                f"[{i}/{len(records)}] {rec.id} ({rec.month}) -> {filename} "
                f"in {latency_s:.3f} s | vram={peak_vram_gb:.2f} GB"
            )
    finally:
        device_name = gpu_name()
        del pipe
        free_gpu()

    times = list(latencies.values())
    metrics = RunMetrics(
        model=MODEL_ID,
        model_revision=MODEL_REVISION,
        n=len(records),
        months_csv=str(months_csv),
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        gpu=device_name,
        load_vram_gb=load_vram_gb,
        peak_vram_gb=max_vram_gb,
        region=region,
        platform=platform,
        preset=preset,
        billing=billing,
        started_at=started_at,
        finished_at=datetime.now(UTC).isoformat(),
        runtime_s=round(time.perf_counter() - run_start, 3),
        load_s=load_s,
        latency_s=latencies,
        first_s=times[0],
        median_s=round(statistics.median(times), 3),
        mean_s=round(statistics.mean(times), 3),
        assets=assets,
    )

    metrics_path = out / "metrics.json"
    metrics_path.write_text(metrics.model_dump_json(indent=2) + "\n", encoding="utf-8")
    log(
        f"Finished {len(records)} images | load={load_s:.3f} s | "
        f"median={metrics.median_s:.3f} s | metrics={metrics_path}"
    )
    return metrics_path


app = typer.Typer(add_completion=False)


@app.command()
def main(
    months: Annotated[
        Path,
        typer.Option(exists=True, dir_okay=False, help="Path to months.csv."),
    ] = DEFAULT_MONTHS_CSV,
    n: Annotated[int, typer.Option(min=1, help="Number of months to generate (default: 12).")] = 12,
    out: Annotated[
        Path,
        typer.Option(help="Output directory (mount your bucket at /data in a Job)."),
    ] = Path("runs/hw1-calendar"),
    width: Annotated[int, typer.Option(help="Image width (multiple of 32, 256..2048).")] = DEFAULT_WIDTH,
    height: Annotated[int, typer.Option(help="Image height (multiple of 32, 256..2048).")] = DEFAULT_HEIGHT,
    steps: Annotated[int, typer.Option(min=1, help="Diffusion inference steps.")] = DEFAULT_STEPS,
    guidance_scale: Annotated[float, typer.Option(min=0.0, help="Classifier-free guidance scale.")] = DEFAULT_GUIDANCE_SCALE,
    negative_prompt: Annotated[str, typer.Option(help="Negative prompt.")] = DEFAULT_NEGATIVE_PROMPT,
    region: Annotated[str | None, typer.Option(help="Nebius region, e.g. eu-north1.")] = "eu-north1",
    platform: Annotated[str | None, typer.Option(help="Nebius GPU platform, e.g. gpu-h100-sxm.")] = "gpu-h100-sxm",
    preset: Annotated[str | None, typer.Option(help="Nebius preset, e.g. 1gpu-16vcpu-200gb.")] = "1gpu-16vcpu-200gb",
    billing: Annotated[Billing | None, typer.Option(help="Billing mode: regular or preemptible.")] = Billing.PREEMPTIBLE,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Validate CSV/settings without loading GPU models.")] = False,
) -> None:
    """Generate 12 motivational wall calendar illustrations in one GPU batch run."""
    run(
        months_csv=months,
        n=n,
        out=out,
        width=width,
        height=height,
        steps=steps,
        guidance_scale=guidance_scale,
        negative_prompt=negative_prompt,
        region=region,
        platform=platform,
        preset=preset,
        billing=billing,
        dry_run=dry_run,
    )


if __name__ == "__main__":
    app()
