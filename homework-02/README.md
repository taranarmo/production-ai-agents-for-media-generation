# Homework 2: Media Agent

This directory contains the executed notebooks and results for **Module 2: Multi-Agent Media Workflows** ([homework.md](../cohorts/2026/homework/02-multi-agent-media-workflows/homework.md)), plus the **Learning in Public** agent adaptation of the Homework 1 **12-Month Motivational Wall Calendar** generator.

## Files

- `03-gpu-tools.ipynb` — Executed Lesson 2.3 notebook for **Q1–Q3** using Leo's birthday card idea, spot H100 Sana Endpoint and Job (`832x480`, `MAX_OPTIONS = 4`, `gen.py` seed `7`), plus automatic cleanup.
- `04-judge-loop.ipynb` — Executed Lesson 2.4 notebook for **Q4–Q6** pinned to `MODEL_NAME` (`zai-org/GLM-5.3-Flash`) with no fallback.
- `calendar_agent.ipynb` — Executed **Learning in Public** agent adapting Module 2's batch generation + typed judge + code-enforced `gate()` to Homework 1's Sana calendar workflow (`1024x1024`, preemptible L40S `gpu-l40s-d`).
- `artifacts/` — Curated generated deliverables preserved from the bucket/runs:
  - `artifacts/leo_endpoint_keyframe.png` — Endpoint keyframe from Q1 (`03-gpu-tools.ipynb`)
  - `artifacts/leo_job/` — All 4 Job keyframe options + `metrics.json` from Q2–Q3 (`03-gpu-tools.ipynb`)
  - `artifacts/calendar_january_passed.png` — Winning January wall calendar illustration from Batch 2 (`calendar_agent.ipynb`, suitable for the LinkedIn post)
  - `artifacts/calendar_batch1_metrics.json`, `artifacts/calendar_batch2_metrics.json` — Job timing metrics from `calendar_agent.ipynb`
- `gen.py`, `agent_utils.py`, `gpu_utils.py`, `job_gen.py`, `.env.example` — Helper modules from `02-multi-agent-media-workflows/code/`.
- `.env`, `out/` — Local credentials and full raw run outputs (gitignored; never committed).

### Reproducing

```bash
cd homework-02
# Q4–Q6 (Token Factory LLM only, no GPU):
../.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=hw2-venv 04-judge-loop.ipynb

# Q1–Q3 (Nebius spot H100 Endpoint + Job; requires nebius CLI auth + BUCKET in .env):
nix develop .. --command ../.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=hw2-venv 03-gpu-tools.ipynb

# Learning in Public (Homework 1 calendar agent on Nebius L40S Job):
RUN_GPU_JOB=1 nix develop .. --command ../.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=hw2-venv calendar_agent.ipynb
```

---

## Homework 2 Answers (Q1–Q6)

| Question | Multiple-Choice Answer | Measured Value / Evidence |
|---|---|---|
| **Q1.** How many tool calls did the agent make? | **`3`** | `['start_endpoint', 'generate_image', 'stop_endpoint']` on `media_agent` (`agent-sana-20261214-152229`) |
| **Q2.** How many images did the Jobs make (`len(options)`)? | **`4`** | First `generate_keyframe_options` call with 6 prompts was refused via `ModelRetry`; second call with 4 prompts ran Job `images-20261214-152713-1` and returned 4 images |
| **Q3.** What did one image from the Q2 Job cost, in USD? | **`$0.03`** | Job ran `209.87 s` on spot H100 (`$2.07/h`): `job_cost = $0.1207`, `cost_per_image = $0.0302` (`load_s = 54.3 s`, `latency_s = [5.8, 0.6, 0.6, 0.6]`) |
| **Q4.** How many of the 3 images got `PASS` (shorter brief)? | **`2`** | Pinned `zai-org/GLM-5.3-Flash`: `02-first-image.png` → `PASS`, `2b_gift_under_stars.webp` → `RETRY`, `h100_k01_illustration.png` → `PASS` (corner signature no longer forbidden) |
| **Q5.** How many of the 15 verdicts match the reference? | **`15`** | Full brief, pinned `zai-org/GLM-5.3-Flash`, 5 runs × 3 images = `15/15` matches (`02-first-image.png`: 5× `PASS`, `2b_gift_under_stars.webp`: 5× `RETRY`, `h100_k01_illustration.png`: 5× `RETRY`) |
| **Q6.** How many reviews are in `card.reviews` after the run? | **`2`** | `Card(max_batches=1)` with replay batch 1: `len(card_q6.reviews) == 2` (both `RETRY`), `card_q6.clips == None` (video gated, no clip made) |

---

## Resource Cleanup Verification

Verified after all runs with `nebius ai endpoint list --format json` and `nebius ai job list --format json`:

- **Endpoints:** `[]` (all `agent-...` Endpoints deleted; zero `RUNNING`).
- **Jobs:** zero unfinished Jobs (`images-20261214-152713-1`, `cal-20261214-153258-1`, and `cal-20261214-153753-1` all `COMPLETED`).
- **Object Storage:** Verified all job outputs locally and emptied `s3://homework-calendar` (`aws s3 ls --recursive s3://homework-calendar` returns 0 objects).

---

## Learning in Public: Homework 1 Calendar Media Agent

Adapted the Module 2 workflow to Homework 1's **12-Month Motivational Wall Calendar** (`Efficient-Large-Model/Sana_1600M_1024px_diffusers`, `1024x1024`) targeting **January — Fresh Beginnings** (`homework-01/months.csv`):

- **Judge Validation (`zai-org/GLM-5.3-Flash` on 4 Homework 1 images):** `4/4` (`100%`) accuracy (`m01_january.png`, `m02_february.png`, `m06_june.png`, `m12_december.png` all `RETRY`).
  - **Key catch:** On `m01_january.png`, the judge flagged two small handwritten artist signatures in the bottom-left and bottom-right corners that had slipped past Homework 1's negative prompt (`"No text, no letters, no words, no watermarks, no signatures"`). Visual inspection confirmed both signatures were genuinely present.
- **Live Agent Run (`calendar_agent.ipynb`, spot L40S `gpu-l40s-d` at `$0.75/h` estimate, max 2 batches × 4 prompts):**
  - **Generations:** `8` images across 2 Jobs (`cal-20261214-153258-1` and `cal-20261214-153753-1`)
  - **Batch 1 (`4` images):** `0/4` passed (`image-0`, `image-1`, `image-3` had corner signature artifacts; `image-2` rendered a frozen stream instead of a footpath)
  - **Batch 2 (`4` images, prompts refined from judge fixes):** `1/4` passed — `out/calendar_jobs/cal-20261214-153753/image-2.png` passed all `Must show` and `Must not show` checks with clean corners and was locked in via `select_final_asset`.
  - **Pass rate:** `1/8` (`12.5%`)
  - **Total GPU time & cost:** `542.9 s` (`$0.1131` total across 2 L40S Jobs → **`$0.1131` per accepted `1024x1024` asset**)

### LinkedIn Post Draft

```text
Completed Module 2 of Production AI Agents for Generative Media!

I turned my Homework 1 Sana calendar generator into an agent with its own serverless GPU and a separate VLM judge:
- The agent starts/stops GPU Endpoints or submits batch Jobs (`MAX_OPTIONS=4`) that generate 4 candidates in one model load (~$0.03/image on spot H100 for 832x480 keyframes).
- A separate typed judge checks every image against a structured Must Show / Must Not Show brief before code lets anything advance.

On my own 12-month wall calendar project, the judge caught tiny artist signatures hiding in the bottom corners of my Homework 1 January image—even though my original negative prompt asked for "no signatures, no text". In the live 2-batch retry loop (8 generations, 12.5% pass rate, $0.1131 per accepted 1024x1024 asset on preemptible L40S), the judge's feedback pushed the second batch to clean corners and a passing sunrise alpine trail illustration.

My code: <LINK>

@DataTalksClub @Nebius
```
