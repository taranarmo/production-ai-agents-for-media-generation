# Project Guidelines

## Compute & Cost
- **Optimize for the lowest total cost** (`hourly_rate × runtime`) that fits the workload:
  - Prefer CPU over GPU whenever a task does not require GPU acceleration.
  - On Nebius Serverless AI, prefer preemptible/spot pricing (`pricing="spot"` / `--preemptible`) and keep disk sizes lean (e.g., `250Gi` when sufficient).
  - Do **not** blindly restrict to the lowest hourly-rate GPU (e.g., L40S): check current spot/preemptible prices and compare total cost (`price/hr × (startup + load + generation)`). A faster GPU (such as spot H100 when priced close to L40S) can finish much faster and yield a lower final cost per asset—especially for larger batches or heavier models—whereas a cheaper hourly GPU wins when startup/load dominates or spot H100 is significantly pricier.
  - Follow explicit hardware/pricing requirements whenever a homework or benchmark instruction mandates them.
- Always stop or delete Endpoints and cancel unfinished Jobs immediately after runs so nothing keeps billing.
