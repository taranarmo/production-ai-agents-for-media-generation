# Homework 1: 12-Month Motivational Wall Calendar (Serverless GPU Job)

This directory contains a standalone batch GPU worker for **Homework 1: GPU Media Worker**, generating **12 seasonal motivational wall calendar images** (`m01`–`m12`) in a single run using **Sana** (`Efficient-Large-Model/Sana_1600M_1024px_diffusers`) on a **preemptible H100** (`gpu-h100-sxm`) via a **Nebius Serverless Job**.

## Files

- `months.csv` — 12 rows (`m01` January through `m12` December) with themes, quotes, deterministic seeds (`101`–`112`), and prompts ending with no-text constraints.
- `generate_calendar.py` — Standalone batch worker CLI that loads Sana once, generates all 12 images directly into `<out>/images/` and `<out>/metadata/`, and records `metrics.json`.
- `cost_report.py` — Local cost calculator that turns `metrics.json` + Job startup time into the Lesson 05 cost breakdown, Q1–Q7 answers, and a LinkedIn post template.
- `Dockerfile`, `requirements.txt`, `.dockerignore` — Minimal CUDA container build for Sana (`linux/amd64`).
- `test_homework01.py` — Unit tests for CSV validation, `--dry-run`, cost math, and CLI output.

---

## Step 1: Local Dev Shell & Dry-Run Check (No GPU Needed)

From the repository root, enter the Nix flake dev shell (which provides `nebius`, `aws`, `uv`, `python`, `jq`, and `zsh`) and run the dry-run and tests:

```bash
nix develop
uv sync
uv run python homework-01/generate_calendar.py --dry-run
uv run --extra dev pytest homework-01/test_homework01.py -v
```

Confirm both commands exit `0` and print all 12 calendar records (`m01`–`m12`) and the Sana model configuration.

---

## Step 2: Bucket Setup & Upload Inputs

1. Log in to the [Nebius CLI](https://docs.nebius.com/cli/install) (`nebius profile create`) and configure an Object Storage bucket and AWS CLI access key (see [Lesson 04 setup](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md#set-up-the-cli-and-the-bucket)).
2. Set shell variables (adjust `BUCKET` and `REGION` to match your project):

```bash
export BUCKET="<your-bucket>"
export REGION="eu-north1"
export RUN_ID="hw1-calendar-001"
```

3. Upload `months.csv` to your bucket so you can adjust prompts without rebuilding any image:

```bash
aws s3 cp homework-01/months.csv s3://$BUCKET/inputs/hw1/months.csv \
  --endpoint-url https://storage.$REGION.nebius.cloud
```

---

## Step 3: Run the Batch Job on Preemptible H100

Check current GPU prices on [Nebius Compute pricing](https://docs.nebius.com/compute/resources/pricing) and [spot prices](https://docs.nebius.com/signup-billing/spot-prices) before submitting. On `eu-north1`, preemptible **H100** (`gpu-h100-sxm`, `1gpu-16vcpu-200gb`) follows live spot pricing, while **L40S** (`gpu-l40s-a`, `1gpu-8vcpu-32gb`) is available as a fixed-price preemptible alternative in `eu-north1`. Always validate with `--dry-run` first.

### Option A: Build & Push Your Own Lean Sana Image

1. Build for `linux/amd64` and push to Docker Hub or your Nebius Container Registry:

```bash
export IMAGE="docker.io/<your-handle>/sana-calendar-worker:v0.1.0"

cd homework-01
docker buildx build --platform linux/amd64 -t "$IMAGE" --push .
cd ..
```

2. Validate the Job request (`--dry-run`), then remove `--dry-run` to submit:

```bash
nebius ai job create --dry-run --name "$RUN_ID" --image "$IMAGE" \
  --platform gpu-h100-sxm --preset 1gpu-16vcpu-200gb \
  --disk-size 250Gi \
  --preemptible --follows-spot-price \
  --timeout 1h --restart-policy never \
  --volume "s3://$BUCKET:/data:rw" \
  --args "--months /data/inputs/hw1/months.csv --n 12 --out /data/runs/$RUN_ID --region $REGION --platform gpu-h100-sxm --preset 1gpu-16vcpu-200gb --billing preemptible"
```

### Option B: Zero Docker Build Shortcut (Reuse Course Image)

If you prefer not to build/push a Docker image, upload `generate_calendar.py` to your bucket and run it inside the course's prebuilt `santa-worker:v0.1.0` image (which already has the pinned PyTorch/Diffusers/Typer/Rich/Pydantic stack):

```bash
aws s3 cp homework-01/generate_calendar.py s3://$BUCKET/inputs/hw1/generate_calendar.py \
  --endpoint-url https://storage.$REGION.nebius.cloud

nebius ai job create --dry-run --name "$RUN_ID" --image docker.io/mnrozhkov/santa-worker:v0.1.0 \
  --platform gpu-h100-sxm --preset 1gpu-16vcpu-200gb \
  --disk-size 250Gi \
  --preemptible --follows-spot-price \
  --timeout 1h --restart-policy never \
  --volume "s3://$BUCKET:/data:rw" \
  --container-command bash \
  --args "-c 'python /data/inputs/hw1/generate_calendar.py --months /data/inputs/hw1/months.csv --n 12 --out /data/runs/$RUN_ID --region $REGION --platform gpu-h100-sxm --preset 1gpu-16vcpu-200gb --billing preemptible'"
```

*(To use L40S in `eu-north1` instead, replace `gpu-h100-sxm` with `gpu-l40s-a` and `1gpu-16vcpu-200gb` with `1gpu-8vcpu-32gb`.)*

Remove `--dry-run` once validation passes. Save the printed `<job_ID>`.

---

## Step 4: Monitor & Download Results

Watch the Job until it finishes:

```bash
nebius ai job logs <job_ID> --follow
nebius ai job get <job_ID> --format yaml | grep -E "created_at|started_at"
```

Note `created_at` and `started_at` from `nebius ai job get <job_ID>` (used to compute Job startup time `t_start`).

Download the generated calendar images and `metrics.json` to your laptop:

```bash
mkdir -p runs/$RUN_ID
aws s3 cp --recursive s3://$BUCKET/runs/$RUN_ID/ runs/$RUN_ID/ \
  --endpoint-url https://storage.$REGION.nebius.cloud
```

*(You can also browse and download files from **Storage → Object Storage** in the Nebius web console.)*

---

## Step 5: Compute Cost Report & Homework Answers

Run `cost_report.py` locally with the hourly spot price your preemptible H100 run paid (e.g., `0.90` USD/h) and your Job's `created_at` / `started_at` timestamps:

```bash
uv run python homework-01/cost_report.py \
  --metrics runs/$RUN_ID/metrics.json \
  --price-per-hour 0.90 \
  --job-created-at "<CREATED_AT_ISO>" \
  --job-started-at "<STARTED_AT_ISO>" \
  --api-price 0.03 \
  --code-url "https://github.com/<your-handle>/<your-repo>" \
  --out-json runs/$RUN_ID/cost_summary.json
```

*(Replace `--api-price 0.03` with the current per-call image API price you look up, or omit it if you only want the `N=1000` projection. You can also pass `--startup-s <seconds>` directly instead of the two timestamps.)*

This prints:
- Fixed cost `F`, marginal cost `c`, and projected cost per asset at `N = 1, 12, 100, 1000`
- Self-host breakeven `N*` (if `--api-price` is provided)
- Ready-to-submit **Q1–Q7** answers
- Ready-to-post **Learning in Public** LinkedIn post

---

## Measured Results (`hw1-calendar-001`, 2026-12-07)

- **GPU:** `NVIDIA H100 80GB HBM3` (`gpu-h100-sxm`, `1gpu-16vcpu-200gb`, `eu-north1`, preemptible spot `$0.90/h`)
- **Assets:** 12 images (`1024x1024`, 20 steps, `Efficient-Large-Model/Sana_1600M_1024px_diffusers` @ `ac0da2ff`)
- **Timings:** `startup_s = 169.751 s`, `load_s = 85.990 s`, `first_s = 5.963 s`, `median_s = 0.6435 s`, `peak_vram_gb = 10.935 GB`
- **Costs:** `F = $0.0639`, `c = $0.000161`, `N=1: $0.0641/asset`, `N=12: $0.0055/asset ($0.0659/run)`, `N=100: $0.000800/asset`, `N=1000: $0.000225/asset`, breakeven vs `$0.03/image` API = `3 assets/run`

---

## Step 6: Publish, Submit, and Clean Up

1. Push your code (`homework-01/` — never commit credentials, `.env`, or `runs/`) to a public GitHub repository.
2. Publish your Learning-in-Public post with one of your generated calendar images attached, tagging `@DataTalksClub` and `@Nebius`.
3. Submit Homework 1 at: https://courses.datatalks.club/production-ai-agents-generative-media/homework/module1
4. **Clean up cloud resources** so nothing keeps billing:

```bash
# Remove temporary run artifacts from Object Storage once downloaded locally
aws s3 rm --recursive s3://$BUCKET/runs/$RUN_ID \
  --endpoint-url https://storage.$REGION.nebius.cloud

# Verify no Jobs, Endpoints, or DevLabs are still running
nebius ai job list
nebius ai endpoint list
nebius ai devlab list
```

Check **Billing → Usage** in the Nebius console the next day to confirm zero ongoing charges.
