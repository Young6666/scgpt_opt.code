# Window-Based Early Stopping Artifact

This artifact contains the figures and compact data tables used to support the window-based early stopping analysis for SelfCheckGPT-style hallucination scoring.

## Experiment Setup

- Source output directory: `outputs/mistral_dynamic_profile_full`
- Number of data points: 238
- Baseline sample count: 20
- Hallucination score aggregation: prefix average
- Early stopping window size: 3
- Selected delta threshold: 0.03

At sample count `k`, the document hallucination score is computed as the average score over samples `1..k`. Early stopping is triggered at the first `k` where the recent window range is small enough:

```text
max(score[k-2], score[k-1], score[k]) - min(score[k-2], score[k-1], score[k]) <= delta
```

## Main Result

For `window_size=3` and `delta=0.03`:

- Average stop sample count: 7.06 / 20
- Average samples saved: 12.94 / 20
- Average sample-stage compute saving: 64.7%
- Average absolute hallucination-score difference: 0.0475
- Worst-case absolute hallucination-score difference: 0.2083

The score difference is `|score(stop) - score(20)|` on a 0 to 1 hallucination-score scale.

## Figure Map

| File | Use in write-up |
|---|---|
| `figures/01_prefix_average_score_convergence_to_20_samples.png` | Supports the claim that prefix hallucination scores generally move closer to the 20-sample score as more samples are added. |
| `figures/02_single_data_prefix_score_fluctuation.png` | Shows a single data point where prefix-average scores fluctuate before stabilizing. |
| `figures/03a_aggregate_window2_delta_iqr_p90.png` | Migrated aggregate delta graph for window size `N=2`. |
| `figures/03b_aggregate_window3_delta_iqr_p90.png` | Migrated aggregate delta graph for window size `N=3`. |
| `figures/03c_aggregate_window4_delta_iqr_p90.png` | Migrated aggregate delta graph for window size `N=4`. |
| `figures/04_delta_threshold_tradeoff_0p01_to_0p05.png` | Supports the delta-threshold comparison from `0.01` to `0.05`: average generated samples, average score difference, and worst-case score difference. |
| `figures/05_delta003_latency_score_gap_by_data.png` | Migrated per-data latency-saved and signed score-gap graph for `window=3`, `delta=0.03`. |
| `figures/06_delta003_latency_vs_abs_score_gap.png` | Migrated scatter graph of latency saved vs absolute score gap for `window=3`, `delta=0.03`. |

## Data Files

| File | Description |
|---|---|
| `data/delta_sweep_summary_window3.csv` | Summary statistics for delta values 0.01, 0.02, 0.03, 0.04, and 0.05 with `window_size=3`. |
| `data/delta003_per_data_records_window3.csv` | Primary per-data early stopping result for `window_size=3`, `delta=0.03`. |
| `data/delta003_top10_score_loss_cases.csv` | Top 10 worst score-difference cases for future analysis. |
| `data/prefix_score_gap_to_20_samples_summary.csv` | Data used for Figure 1. |
| `data/single_data_prefix_curve_for_window_demo.csv` | Single-data curve used for Figure 2. |
| `data/window_size_recent_score_range_summary.csv` | Aggregate window-size summary retained for reference. |
| `data/artifact03_aggregate_window_delta_iqr_p90_stats.csv` | Raw CSV migrated for Figures 3a, 3b, and 3c. |
| `data/artifact03_aggregate_window_delta_iqr_p90_summary.txt` | Summary text migrated with the aggregate window graphs. |
| `data/artifact05_06_delta003_latency_score_gap_records.csv` | Migrated source CSV for Figures 5 and 6; same per-data records as `delta003_per_data_records_window3.csv`, retained for provenance. |
| `data/artifact05_06_delta003_latency_score_gap_summary.csv` | Migrated delta-sweep source summary for Figures 5 and 6, covering thresholds 0.02 to 0.05. |

## Metadata

`metadata/experiment_artifact_metadata.json` records the source output directory, selected hyperparameters, metric definitions, and figure descriptions.

## Code Snapshot

The code used to run the original experiment and regenerate this artifact is stored at:

```text
..
```

For artifact-only figure regeneration from the compact CSV files included here:

```bash
cd ..
python scripts/build_early_stopping_artifact.py
```
