# Protocol

The text below the line is the original record of the study, unchanged. It was written in our own repository and was not registered publicly. The choices at the top were fixed before the models were trained, and the amendment before the confirmation months were evaluated. Deviations are listed with the point at which they were made.

Some names have changed since:

| In the protocol | In this repository |
|:--|:--|
| `fastsim.py` | `src/simulation/fast_simulator.py` |
| `v3_gang.py` | `scripts/07_all_instances.py` |
| Version 3 | The version of the study in this repository |

---

# Protocol for version 3 (written 2026-12-24, before any of the runs below)

## What was already known when this was written
- Alibaba results at all loads, and Helios Earth June 2020 at offered loads 0.39 to 7.85.
- One user submitted 91% of the Earth June test jobs. Without that user the alignment of
  Spearman's rho on Earth is 0.75 / 0.76 and that of the SPT score 0.87 / 0.56 (32 / 256 GPUs).
- RMSE is aligned as well as the SPT score on Alibaba (0.87).
- Job counts, top-user shares and runtime concentration of every Helios cluster and month.
- No predictor had been trained and no schedule simulated on Venus, Saturn or Uranus.

## Fixed choices
- Traces: all four Helios clusters (Venus, Earth, Saturn, Uranus), jobs submitted in June 2020,
  the month already used for Earth. GPU jobs of at most 8 GPUs, 80/20 chronological split,
  Alibaba hyperparameters, seed 42. No cluster is dropped because of its result.
- Cluster simulated: 32 nodes of 8 GPUs (256 GPUs).
- Offered GPU load: arrivals are rescaled to 0.9, 1.2, 1.5, 2, 4 and 8.
  "Moderate" is the mean over 1.2, 1.5 and 2. "Backlog" is the mean over 4 and 8.
  Moderate load is the primary regime.
- Metrics: MAE, RMSE (same order as R2 on a fixed test set), log-MAE, MAPE, Pearson,
  Spearman, Kendall, SPT score. The SPT score is reported as a rescaled Gini correlation.
- Outcome: rank correlation across learned predictors between metric and JCT reduction.
- Dominant users: main results keep every user. A sensitivity run removes from the test set
  any user with more than half of its jobs.
- Exploratory, labelled as such: a score that weighs each job by its GPU request.

## Reporting
All clusters, loads and metrics are reported, including results against the SPT score.

# Amendment 1 (2026-12-24, after the June runs of Alibaba, Venus, Uranus and Earth)
## What the June runs showed (exploration set)
Mean alignment at moderate load: Spearman 0.58 / 0.42 / 0.01 / -0.08 (Alibaba, Venus, Uranus, Earth),
RMSE 0.51 / 0.35 / -0.18 / 0.21, MAE 0.14 / 0.26 / -0.52 / -0.02, SPT 0.54 / 0.48 / 0.39 / 0.49,
GPU-weighted score 0.58 / 0.66 / 0.76 / 0.67. The GPU-weighted score was only exploratory in the protocol.
## Deviation
On Saturn two tree models produce 4 and 12 distinct predictions and the simulator refuses them.
They are kept: every predictor that is not constant runs, with ties in arrival order.
## Confirmation set, not looked at yet beyond job counts, top-user share and concentration
May, July and August 2020 on all four Helios clusters (12 workloads), same pipeline, loads 1.2, 1.5, 2 and 8.
September is not used because the trace ends that month and long jobs would be missing.
Hypotheses, primary regime 1.2 to 2, averaged over the 12 workloads:
- H1: the GPU-weighted score has a higher alignment than MAE, RMSE and Spearman.
- H2: picking the predictor with the GPU-weighted score loses less JCT reduction than picking with each of those.
Intervals come from a bootstrap over the four clusters and, within them, over months. All 12 workloads are reported.
## Deviations during the confirmation runs (written before any confirmation result was read)
- From Earth-07 on, simulations use fastsim.py, which reproduced 1,444 finished runs of the original simulator to within 1e-9 s.
- Earth-08: with 37,241 training jobs and a batch size of 266 the last batch holds one job, which the LSTM layers on the
  Metal backend and batch normalization cannot process. The two affected models are trained without one training job.
## Found after the confirmation results were read
- In the Alibaba trace's own simulator num_gpu and num_cpu are requests per instance, and 21% of our Alibaba test jobs have
  several instances. The protocol runs place one instance per job. v3_gang.py places all of them and is reported as a
  robustness check. Helios records whole-job requests, so the 12 confirmation workloads are not affected.
