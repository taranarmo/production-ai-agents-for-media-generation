"""Unit tests for Homework 1 batch calendar worker and cost report."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

HW1_DIR = Path(__file__).resolve().parent
REPO_ROOT = HW1_DIR.parent
MODULE1_CODE = REPO_ROOT / "01-consistent-media-generation-on-serverless-gpus" / "code"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


generate_calendar = _load_module("hw1_generate_calendar", HW1_DIR / "generate_calendar.py")
cost_report = _load_module("hw1_cost_report", HW1_DIR / "cost_report.py")

sys.path.insert(0, str(MODULE1_CODE))
common = _load_module("m1_common", MODULE1_CODE / "common.py")

runner = CliRunner()


def test_months_csv_valid_12_records() -> None:
    records = generate_calendar.load_months(HW1_DIR / "months.csv")
    assert len(records) == 12
    assert [r.id for r in records] == [f"m{i:02d}" for i in range(1, 13)]
    assert len({r.seed for r in records}) == 12
    for rec in records:
        assert rec.theme.strip()
        assert rec.quote.strip()
        assert rec.prompt.strip().endswith("No text, no letters, no words, no watermarks, no signatures.")


def test_validate_dimension() -> None:
    assert generate_calendar.validate_dimension(512, "width") == 512
    assert generate_calendar.validate_dimension(1024, "height") == 1024
    with pytest.raises(ValueError, match="multiple of 32"):
        generate_calendar.validate_dimension(500, "width")
    with pytest.raises(ValueError, match="multiple of 32"):
        generate_calendar.validate_dimension(128, "width")
    with pytest.raises(ValueError, match="multiple of 32"):
        generate_calendar.validate_dimension(4096, "height")


def test_generate_calendar_dry_run() -> None:
    result = runner.invoke(
        generate_calendar.app,
        ["--months", str(HW1_DIR / "months.csv"), "--dry-run"],
    )
    assert result.exit_code == 0
    assert "Dry run complete" in result.stdout
    assert "m01 (January)" in result.stdout
    assert "m12 (December)" in result.stdout


def test_calculate_cost_matches_module1_common() -> None:
    latencies = [4.5, 1.2, 1.25, 1.18, 1.21, 1.19, 1.22, 1.20, 1.23, 1.17, 1.21, 1.20]
    counts = (1, 12, 100, 1000)

    expected = common.calculate_cost(
        startup_s=120.0,
        ready_s=85.0,
        latency_s=latencies,
        price_per_hour=0.75,
        counts=counts,
        api_price=0.03,
    )
    actual = cost_report.calculate_cost(
        startup_s=120.0,
        load_s=85.0,
        latency_s=latencies,
        price_per_hour=0.75,
        counts=counts,
        api_price=0.03,
    )

    assert actual["fixed_run_usd"] == pytest.approx(expected["fixed_run_usd"])
    assert actual["marginal_compute_usd"] == pytest.approx(expected["marginal_compute_usd"])
    assert actual["breakeven_assets"] == expected["breakeven_assets"]
    for key, val in expected["projected_compute_usd_per_asset"].items():
        assert actual["projected_compute_usd_per_asset"][key] == pytest.approx(val)


def test_calculate_cost_breakeven_never_when_api_le_marginal() -> None:
    res = cost_report.calculate_cost(
        startup_s=100.0,
        load_s=50.0,
        latency_s=[10.0, 10.0, 10.0],
        price_per_hour=3600.0,  # $1/s -> marginal = $10
        counts=(1, 1000),
        api_price=5.0,
    )
    assert res["breakeven_assets"] == 0


def test_compute_startup_s() -> None:
    assert cost_report.compute_startup_s(
        "2026-12-07T13:00:00Z", "2026-12-07T13:02:15.500+00:00"
    ) == pytest.approx(135.5)
    with pytest.raises(ValueError, match="at or after"):
        cost_report.compute_startup_s("2026-12-07T13:05:00Z", "2026-12-07T13:02:00Z")


def test_cost_report_cli_end_to_end(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.json"
    out_json = tmp_path / "cost_summary.json"
    metrics_payload = {
        "model": "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        "model_revision": "ac0da2ff55fbe434795be0dce883042e4d49e2fc",
        "modality": "Image",
        "run_mode": "Job",
        "n": 12,
        "gpu": "NVIDIA L40S",
        "platform": "gpu-l40s-a",
        "preset": "1gpu-8vcpu-32gb",
        "billing": "preemptible",
        "load_s": 88.0,
        "first_s": 5.2,
        "latency_s": {f"m{i:02d}": 1.2 for i in range(1, 13)},
    }
    metrics_path.write_text(json.dumps(metrics_payload), encoding="utf-8")

    result = runner.invoke(
        cost_report.app,
        [
            "--metrics",
            str(metrics_path),
            "--price-per-hour",
            "0.75",
            "--job-created-at",
            "2026-12-07T13:00:00Z",
            "--job-started-at",
            "2026-12-07T13:02:00Z",
            "--api-price",
            "0.03",
            "--code-url",
            "https://github.com/example/hw1",
            "--out-json",
            str(out_json),
        ],
    )
    assert result.exit_code == 0
    assert "Homework 1 Answers (Q1-Q7)" in result.stdout
    assert "Q5 (GPU): L40S" in result.stdout
    assert "Q6 (Median generation time, s): 1.200" in result.stdout
    assert "@DataTalksClub @Nebius" in result.stdout
    assert "https://github.com/example/hw1" in result.stdout

    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["startup_s"] == pytest.approx(120.0)
    assert summary["homework_answers"]["q5_gpu"] == "L40S"
    assert summary["homework_answers"]["q6_median_gen_s"] == pytest.approx(1.2)
    assert summary["breakeven_assets"] == 2


def test_infer_gpu_choice_prefers_cuda_device() -> None:
    assert cost_report._infer_gpu_choice("gpu-l40s-a", "NVIDIA H100 80GB HBM3") == "H100"
    assert cost_report._infer_gpu_choice("gpu-h100-sxm", None) == "H100"
    assert cost_report._infer_gpu_choice("gpu-l40s-a", None) == "L40S"
