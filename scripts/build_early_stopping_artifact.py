#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_ARTIFACT_DIR = (
    Path(__file__).resolve().parents[1] / "evaluation"
)
DEFAULT_DELTAS = [0.01, 0.02, 0.03, 0.04, 0.05]
DEFAULT_DEMO_ROW_INDEX = 81


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _to_float(value: str | None) -> float:
    if value is None or value == "" or value.lower() == "nan":
        return float("nan")
    return float(value)


def _safe_values(values: list[float]) -> list[float]:
    return [float(value) for value in values if math.isfinite(float(value))]


def _safe_mean(values: list[float]) -> float:
    values = _safe_values(values)
    return float(mean(values)) if values else float("nan")


def _safe_median(values: list[float]) -> float:
    values = _safe_values(values)
    return float(median(values)) if values else float("nan")


def _quantile(values: list[float], p: float) -> float:
    values = _safe_values(values)
    return float(np.quantile(values, p)) if values else float("nan")


def _delta_label(delta: float) -> str:
    return f"{delta:.2f}"


def _selected_delta_prefix(delta: float) -> str:
    # Historical artifact naming for this experiment: 0.03 -> delta003.
    return "delta" + f"{int(round(delta * 100)):03d}"


def _load_curves(source_output_dir: Path) -> dict[int, list[dict[str, Any]]]:
    curves_by_row: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in _read_csv(source_output_dir / "curves.csv"):
        row_index = int(row["row_index"])
        curves_by_row[row_index].append(
            {
                "row_index": row_index,
                "wiki_bio_test_idx": int(row["wiki_bio_test_idx"]),
                "subject": row["subject"],
                "sample_count": int(row["sample_count"]),
                "hallucination_score": float(row["hallucination_score"]),
                "num_sentences": int(row["num_sentences"]),
            }
        )
    for rows in curves_by_row.values():
        rows.sort(key=lambda item: item["sample_count"])
    return curves_by_row


def _load_trace(source_output_dir: Path) -> dict[int, list[dict[str, Any]]]:
    trace_by_row: dict[int, list[dict[str, Any]]] = defaultdict(list)
    trace_path = source_output_dir / "sample_trace.csv"
    if not trace_path.exists():
        return trace_by_row
    for row in _read_csv(trace_path):
        row_index = int(row["row_index"])
        generation_sec = _to_float(row.get("sample_generation_elapsed_sec"))
        selfcheck_sec = _to_float(row.get("selfcheck_elapsed_sec"))
        trace_by_row[row_index].append(
            {
                "sample_count": int(row["sample_count"]),
                "sample_generation_elapsed_sec": generation_sec,
                "selfcheck_elapsed_sec": selfcheck_sec,
                "sample_total_elapsed_sec": generation_sec + selfcheck_sec,
            }
        )
    for rows in trace_by_row.values():
        rows.sort(key=lambda item: item["sample_count"])
    return trace_by_row


def _load_response_elapsed(source_output_dir: Path) -> dict[int, float]:
    response_elapsed_by_row: dict[int, float] = {}
    generation_dir = source_output_dir / "generation_records"
    if not generation_dir.exists():
        return response_elapsed_by_row
    for path in sorted(generation_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        row_index = int(payload["row_index"])
        runtime = payload.get("generation_runtime") or {}
        response_elapsed_by_row[row_index] = float(
            runtime.get("response_elapsed_sec", float("nan"))
        )
    return response_elapsed_by_row


def _compute_delta_records(
    curves_by_row: dict[int, list[dict[str, Any]]],
    trace_by_row: dict[int, list[dict[str, Any]]],
    response_elapsed_by_row: dict[int, float],
    window_size: int,
    deltas: list[float],
    baseline_samples: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for delta in deltas:
        for row_index in sorted(curves_by_row):
            curve_rows = curves_by_row[row_index]
            if len(curve_rows) < baseline_samples:
                raise ValueError(
                    f"row {row_index} has {len(curve_rows)} curve points, "
                    f"expected at least {baseline_samples}"
                )

            scores = [
                float(row["hallucination_score"])
                for row in curve_rows[:baseline_samples]
            ]
            stop_sample_count = baseline_samples
            converged = False
            stop_window_range = float("nan")
            for sample_count in range(window_size, baseline_samples + 1):
                window = scores[sample_count - window_size : sample_count]
                window_range = float(max(window) - min(window))
                if window_range <= delta:
                    stop_sample_count = sample_count
                    converged = True
                    stop_window_range = window_range
                    break
            if not converged:
                window = scores[baseline_samples - window_size : baseline_samples]
                stop_window_range = float(max(window) - min(window))

            trace_rows = trace_by_row.get(row_index, [])
            sample_latencies = [
                float(row["sample_total_elapsed_sec"])
                for row in trace_rows[:baseline_samples]
            ]
            generation_latencies = [
                float(row["sample_generation_elapsed_sec"])
                for row in trace_rows[:baseline_samples]
            ]
            selfcheck_latencies = [
                float(row["selfcheck_elapsed_sec"])
                for row in trace_rows[:baseline_samples]
            ]
            total_sample_stage_latency_sec = float(sum(sample_latencies))
            executed_sample_stage_latency_sec = float(
                sum(sample_latencies[:stop_sample_count])
            )
            latency_saved_sec = float(sum(sample_latencies[stop_sample_count:]))
            generation_latency_saved_sec = float(
                sum(generation_latencies[stop_sample_count:])
            )
            selfcheck_latency_saved_sec = float(
                sum(selfcheck_latencies[stop_sample_count:])
            )
            response_elapsed_sec = response_elapsed_by_row.get(row_index, float("nan"))
            total_latency_20_including_response_sec = (
                response_elapsed_sec + total_sample_stage_latency_sec
                if math.isfinite(response_elapsed_sec)
                else float("nan")
            )

            final_score_20 = float(scores[baseline_samples - 1])
            score_at_stop = float(scores[stop_sample_count - 1])
            score_diff = score_at_stop - final_score_20
            samples_saved = baseline_samples - stop_sample_count
            base = curve_rows[0]

            records.append(
                {
                    "delta": _delta_label(delta),
                    "window_size": window_size,
                    "row_index": row_index,
                    "wiki_bio_test_idx": base["wiki_bio_test_idx"],
                    "subject": base["subject"],
                    "num_sentences": base["num_sentences"],
                    "max_sample_count": baseline_samples,
                    "stop_sample_count": stop_sample_count,
                    "converged_by_delta": converged,
                    "converged_before_20": converged
                    and stop_sample_count < baseline_samples,
                    "window_score_range_at_stop": stop_window_range,
                    "score_at_stop": score_at_stop,
                    "score_at_20": final_score_20,
                    "score_diff_stop_minus_20": score_diff,
                    "abs_score_diff_vs_20": abs(score_diff),
                    "samples_saved": samples_saved,
                    "saved_sample_fraction": samples_saved / baseline_samples,
                    "response_elapsed_sec": response_elapsed_sec,
                    "executed_sample_stage_latency_sec": executed_sample_stage_latency_sec,
                    "total_sample_stage_latency_20_sec": total_sample_stage_latency_sec,
                    "latency_saved_sec": latency_saved_sec,
                    "generation_latency_saved_sec": generation_latency_saved_sec,
                    "selfcheck_latency_saved_sec": selfcheck_latency_saved_sec,
                    "latency_saved_pct_sample_stage": (
                        latency_saved_sec / total_sample_stage_latency_sec
                        if total_sample_stage_latency_sec
                        else float("nan")
                    ),
                    "total_latency_20_including_response_sec": total_latency_20_including_response_sec,
                    "latency_saved_pct_including_response": (
                        latency_saved_sec / total_latency_20_including_response_sec
                        if total_latency_20_including_response_sec
                        and math.isfinite(total_latency_20_including_response_sec)
                        else float("nan")
                    ),
                }
            )
    return records


def _summarize_delta_records(
    records: list[dict[str, Any]],
    deltas: list[float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for delta in deltas:
        label = _delta_label(delta)
        delta_records = [record for record in records if record["delta"] == label]
        stop_counts = [int(record["stop_sample_count"]) for record in delta_records]
        samples_saved = [float(record["samples_saved"]) for record in delta_records]
        latency_saved = [float(record["latency_saved_sec"]) for record in delta_records]
        abs_gaps = [float(record["abs_score_diff_vs_20"]) for record in delta_records]
        signed_gaps = [
            float(record["score_diff_stop_minus_20"]) for record in delta_records
        ]
        rows.append(
            {
                "delta": label,
                "window_size": (
                    int(delta_records[0]["window_size"]) if delta_records else 0
                ),
                "num_records": len(delta_records),
                "converged_before_20_count": sum(
                    1 for record in delta_records if record["converged_before_20"]
                ),
                "converged_by_20_count": sum(
                    1 for record in delta_records if record["converged_by_delta"]
                ),
                "no_latency_saved_count": sum(
                    1 for record in delta_records if int(record["samples_saved"]) == 0
                ),
                "stop_sample_count_min": min(stop_counts),
                "stop_sample_count_median": _safe_median(stop_counts),
                "stop_sample_count_mean": _safe_mean(stop_counts),
                "stop_sample_count_max": max(stop_counts),
                "samples_saved_median": _safe_median(samples_saved),
                "samples_saved_mean": _safe_mean(samples_saved),
                "latency_saved_sec_total": float(sum(latency_saved)),
                "latency_saved_sec_mean": _safe_mean(latency_saved),
                "latency_saved_sec_median": _safe_median(latency_saved),
                "latency_saved_sec_q25": _quantile(latency_saved, 0.25),
                "latency_saved_sec_q75": _quantile(latency_saved, 0.75),
                "latency_saved_sec_p90": _quantile(latency_saved, 0.90),
                "latency_saved_pct_sample_stage_median": _safe_median(
                    [
                        float(record["latency_saved_pct_sample_stage"])
                        for record in delta_records
                    ]
                ),
                "latency_saved_pct_including_response_median": _safe_median(
                    [
                        float(record["latency_saved_pct_including_response"])
                        for record in delta_records
                    ]
                ),
                "abs_score_diff_mean": _safe_mean(abs_gaps),
                "abs_score_diff_median": _safe_median(abs_gaps),
                "abs_score_diff_q75": _quantile(abs_gaps, 0.75),
                "abs_score_diff_p90": _quantile(abs_gaps, 0.90),
                "abs_score_diff_max": max(abs_gaps),
                "signed_score_diff_mean": _safe_mean(signed_gaps),
                "signed_score_diff_median": _safe_median(signed_gaps),
                "exact_score_match_count": sum(1 for value in abs_gaps if value < 1e-12),
            }
        )
    return rows


def _write_prefix_gap_summary(
    curves_by_row: dict[int, list[dict[str, Any]]],
    output_path: Path,
    baseline_samples: int,
) -> None:
    rows: list[dict[str, Any]] = []
    for sample_count in range(1, baseline_samples + 1):
        gaps: list[float] = []
        for curve_rows in curves_by_row.values():
            scores = [
                float(curve_row["hallucination_score"])
                for curve_row in curve_rows[:baseline_samples]
            ]
            gaps.append(abs(scores[sample_count - 1] - scores[baseline_samples - 1]))
        rows.append(
            {
                "sample_count": sample_count,
                "median_abs_gap_to_20": float(np.median(gaps)),
                "q25_abs_gap_to_20": float(np.quantile(gaps, 0.25)),
                "q75_abs_gap_to_20": float(np.quantile(gaps, 0.75)),
                "p90_abs_gap_to_20": float(np.quantile(gaps, 0.90)),
                "num_records": len(gaps),
            }
        )
    _write_csv(
        output_path,
        rows,
        [
            "sample_count",
            "median_abs_gap_to_20",
            "q25_abs_gap_to_20",
            "q75_abs_gap_to_20",
            "p90_abs_gap_to_20",
            "num_records",
        ],
    )


def _write_window_range_summary(
    curves_by_row: dict[int, list[dict[str, Any]]],
    output_path: Path,
    baseline_samples: int,
    window_sizes: list[int],
) -> None:
    rows: list[dict[str, Any]] = []
    for window_size in window_sizes:
        for sample_count in range(window_size, baseline_samples + 1):
            ranges: list[float] = []
            for curve_rows in curves_by_row.values():
                scores = [
                    float(curve_row["hallucination_score"])
                    for curve_row in curve_rows[:baseline_samples]
                ]
                window = scores[sample_count - window_size : sample_count]
                ranges.append(max(window) - min(window))
            rows.append(
                {
                    "window_size": window_size,
                    "sample_count": sample_count,
                    "median_window_range": float(np.median(ranges)),
                    "p90_window_range": float(np.quantile(ranges, 0.90)),
                    "num_records": len(ranges),
                }
            )
    _write_csv(
        output_path,
        rows,
        [
            "window_size",
            "sample_count",
            "median_window_range",
            "p90_window_range",
            "num_records",
        ],
    )


def _write_single_data_curve(
    curves_by_row: dict[int, list[dict[str, Any]]],
    output_path: Path,
    baseline_samples: int,
    demo_row_index: int = DEFAULT_DEMO_ROW_INDEX,
) -> None:
    if demo_row_index not in curves_by_row:
        demo_row_index = max(
            curves_by_row,
            key=lambda row_index: (
                max(row["hallucination_score"] for row in curves_by_row[row_index])
                - min(row["hallucination_score"] for row in curves_by_row[row_index])
            ),
        )

    curve_rows = curves_by_row[demo_row_index][:baseline_samples]
    scores = [float(row["hallucination_score"]) for row in curve_rows]
    score_at_20 = scores[baseline_samples - 1]
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(curve_rows):
        sample_count = int(row["sample_count"])
        out_row: dict[str, Any] = {
            "row_index": int(row["row_index"]),
            "wiki_bio_test_idx": int(row["wiki_bio_test_idx"]),
            "subject": row["subject"],
            "sample_count": sample_count,
            "hallucination_score": float(row["hallucination_score"]),
            "score_at_20": score_at_20,
            "adjacent_abs_delta": (
                abs(scores[index] - scores[index - 1]) if index > 0 else float("nan")
            ),
        }
        for window_size in [2, 3, 4]:
            if sample_count >= window_size:
                window = scores[sample_count - window_size : sample_count]
                out_row[f"window{window_size}_range"] = float(max(window) - min(window))
            else:
                out_row[f"window{window_size}_range"] = float("nan")
        rows.append(out_row)

    _write_csv(
        output_path,
        rows,
        [
            "row_index",
            "wiki_bio_test_idx",
            "subject",
            "sample_count",
            "hallucination_score",
            "score_at_20",
            "adjacent_abs_delta",
            "window2_range",
            "window3_range",
            "window4_range",
        ],
    )


def build_data_from_source(
    source_output_dir: Path,
    artifact_dir: Path,
    window_size: int,
    deltas: list[float],
    selected_delta: float,
    baseline_samples: int,
) -> None:
    data_dir = artifact_dir / "data"
    metadata_dir = artifact_dir / "metadata"
    data_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    curves_by_row = _load_curves(source_output_dir)
    trace_by_row = _load_trace(source_output_dir)
    response_elapsed_by_row = _load_response_elapsed(source_output_dir)
    records = _compute_delta_records(
        curves_by_row=curves_by_row,
        trace_by_row=trace_by_row,
        response_elapsed_by_row=response_elapsed_by_row,
        window_size=window_size,
        deltas=deltas,
        baseline_samples=baseline_samples,
    )
    summary_rows = _summarize_delta_records(records, deltas)

    summary_fieldnames = list(summary_rows[0].keys())
    _write_csv(data_dir / "delta_sweep_summary_window3.csv", summary_rows, summary_fieldnames)

    selected_label = _delta_label(selected_delta)
    selected_records = [record for record in records if record["delta"] == selected_label]
    selected_prefix = _selected_delta_prefix(selected_delta)
    selected_fieldnames = list(selected_records[0].keys())
    _write_csv(
        data_dir / f"{selected_prefix}_per_data_records_window3.csv",
        selected_records,
        selected_fieldnames,
    )

    worst_rows = sorted(
        selected_records,
        key=lambda record: (
            -float(record["abs_score_diff_vs_20"]),
            -int(record["samples_saved"]),
        ),
    )[:10]
    top10_rows = []
    for rank, record in enumerate(worst_rows, start=1):
        top10_rows.append(
            {
                "rank": rank,
                "row_index": record["row_index"],
                "wiki_bio_test_idx": record["wiki_bio_test_idx"],
                "subject": record["subject"],
                "stop_sample_count": record["stop_sample_count"],
                "samples_saved": record["samples_saved"],
                "score_at_stop": record["score_at_stop"],
                "score_at_20": record["score_at_20"],
                "score_diff_stop_minus_20": record["score_diff_stop_minus_20"],
                "abs_score_diff_vs_20": record["abs_score_diff_vs_20"],
            }
        )
    _write_csv(
        data_dir / f"{selected_prefix}_top10_score_loss_cases.csv",
        top10_rows,
        [
            "rank",
            "row_index",
            "wiki_bio_test_idx",
            "subject",
            "stop_sample_count",
            "samples_saved",
            "score_at_stop",
            "score_at_20",
            "score_diff_stop_minus_20",
            "abs_score_diff_vs_20",
        ],
    )

    _write_prefix_gap_summary(
        curves_by_row,
        data_dir / "prefix_score_gap_to_20_samples_summary.csv",
        baseline_samples=baseline_samples,
    )
    _write_window_range_summary(
        curves_by_row,
        data_dir / "window_size_recent_score_range_summary.csv",
        baseline_samples=baseline_samples,
        window_sizes=[2, 3, 4],
    )
    _write_single_data_curve(
        curves_by_row,
        data_dir / "single_data_prefix_curve_for_window_demo.csv",
        baseline_samples=baseline_samples,
        demo_row_index=DEFAULT_DEMO_ROW_INDEX,
    )

    config = {}
    metadata_path = source_output_dir / "metadata.json"
    if metadata_path.exists():
        config = json.loads(metadata_path.read_text(encoding="utf-8")).get("config", {})

    selected_summary = next(
        row for row in summary_rows if row["delta"] == _delta_label(selected_delta)
    )
    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_output_dir": str(source_output_dir),
        "num_records": len(curves_by_row),
        "baseline_samples": baseline_samples,
        "selected_window_size": window_size,
        "selected_delta_threshold": selected_delta,
        "score_definition": (
            "Document hallucination score at sample k is the prefix average of "
            "per-sample document hallucination scores up to k."
        ),
        "early_stopping_rule": (
            "Stop at the first k where max(score[k-window+1:k]) - "
            "min(score[k-window+1:k]) <= delta."
        ),
        "selected_delta003_metrics": selected_summary,
        "generation_config": {
            key: config.get(key)
            for key in [
                "dataset_name",
                "dataset_split",
                "response_model",
                "selfcheck_model",
                "max_samples",
                "max_new_tokens",
                "sample_temperature",
                "base_seed",
                "sample_control_mode",
                "convergence_window_size",
                "convergence_delta",
            ]
        },
        "figure_index": {
            "01_prefix_average_score_convergence_to_20_samples.png": (
                "Prefix-average hallucination score gap to the 20-sample estimate."
            ),
            "02_single_data_prefix_score_fluctuation.png": (
                "Single-data example showing prefix-score fluctuation."
            ),
            "03a_aggregate_window2_delta_iqr_p90.png": (
                "Migrated aggregate delta IQR/P90 plot for window size N=2."
            ),
            "03b_aggregate_window3_delta_iqr_p90.png": (
                "Migrated aggregate delta IQR/P90 plot for window size N=3."
            ),
            "03c_aggregate_window4_delta_iqr_p90.png": (
                "Migrated aggregate delta IQR/P90 plot for window size N=4."
            ),
            "04_delta_threshold_tradeoff_0p01_to_0p05.png": (
                "Delta threshold sweep from 0.01 to 0.05."
            ),
            "05_delta003_latency_score_gap_by_data.png": (
                "Migrated per-data latency-saved and score-gap plot for window=3, delta=0.03."
            ),
            "06_delta003_latency_vs_abs_score_gap.png": (
                "Migrated latency-saved vs absolute score-gap scatter plot for window=3, delta=0.03."
            ),
        },
    }
    (metadata_dir / "experiment_artifact_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def regenerate_figures_from_data(
    artifact_dir: Path,
    selected_delta: float,
    baseline_samples: int,
) -> None:
    data_dir = artifact_dir / "data"
    figure_dir = artifact_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for generated_name in [
        "01_prefix_average_score_convergence_to_20_samples.png",
        "02_single_data_prefix_score_fluctuation.png",
        "04_delta_threshold_tradeoff_0p01_to_0p05.png",
    ]:
        (figure_dir / generated_name).unlink(missing_ok=True)

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 140,
        }
    )

    def annotate_bars(ax, xs, values, fmt="{:.2f}", y_pad=0.02):
        y_min, y_max = ax.get_ylim()
        offset = (y_max - y_min) * y_pad
        for x_value, y_value in zip(xs, values):
            ax.text(
                x_value,
                y_value + offset,
                fmt.format(y_value),
                ha="center",
                va="bottom",
                fontsize=9,
                color="#222222",
            )

    selected_label = _delta_label(selected_delta)
    selected_prefix = _selected_delta_prefix(selected_delta)

    # Artifact 01: aggregate prefix-score convergence.
    prefix_rows = _read_csv(data_dir / "prefix_score_gap_to_20_samples_summary.csv")
    sample_counts = [int(row["sample_count"]) for row in prefix_rows]
    med = [float(row["median_abs_gap_to_20"]) for row in prefix_rows]
    q25 = [float(row["q25_abs_gap_to_20"]) for row in prefix_rows]
    q75 = [float(row["q75_abs_gap_to_20"]) for row in prefix_rows]
    p90 = [float(row["p90_abs_gap_to_20"]) for row in prefix_rows]
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.fill_between(sample_counts, q25, q75, color="#9ecae1", alpha=0.42, label="IQR")
    ax.plot(
        sample_counts,
        med,
        color="#1f4e79",
        marker="o",
        linewidth=2.6,
        markersize=5,
        label="Median gap",
    )
    ax.plot(
        sample_counts,
        p90,
        color="#b23a48",
        linestyle="--",
        marker="^",
        markersize=4,
        linewidth=1.7,
        label="P90 gap",
    )
    ax.set_title("Artifact 01. Prefix hallucination score approaches the 20-sample estimate")
    ax.set_xlabel("Number of generated samples")
    ax.set_ylabel("|score(k) - score(20)|")
    ax.set_xticks(sample_counts)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, loc="upper right")
    fig.tight_layout()
    fig.savefig(figure_dir / "01_prefix_average_score_convergence_to_20_samples.png", dpi=180)
    plt.close(fig)

    # Artifact 02: one data point with visible fluctuation.
    single_rows = _read_csv(data_dir / "single_data_prefix_curve_for_window_demo.csv")
    xs = [int(row["sample_count"]) for row in single_rows]
    ys = [float(row["hallucination_score"]) for row in single_rows]
    final_score = float(single_rows[-1]["score_at_20"])
    fig, ax = plt.subplots(figsize=(9.4, 5.5))
    ax.plot(xs, ys, color="#1f4e79", linewidth=2.6, marker="o", markersize=5)
    ax.axhline(
        final_score,
        color="#333333",
        linestyle="--",
        linewidth=1.5,
    )
    ax.set_title("Artifact 02. Single-data prefix score can fluctuate before stabilizing")
    ax.set_xlabel("Sample count")
    ax.set_ylabel("Prefix hallucination score")
    ax.set_xticks(xs)
    y_padding = max(0.02, (max(ys) - min(ys)) * 0.12)
    ax.set_ylim(min(ys) - y_padding, max(ys) + y_padding)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "02_single_data_prefix_score_fluctuation.png", dpi=180)
    plt.close(fig)

    # Artifact 04: delta sweep from 0.01 to 0.05.
    summary_rows = _read_csv(data_dir / "delta_sweep_summary_window3.csv")
    deltas = [float(row["delta"]) for row in summary_rows]
    avg_stop_samples = [float(row["stop_sample_count_mean"]) for row in summary_rows]
    avg_abs_diff = [float(row["abs_score_diff_mean"]) for row in summary_rows]
    worst_abs_diff = [float(row["abs_score_diff_max"]) for row in summary_rows]
    x = np.arange(len(deltas))
    delta_labels = [f"{delta:.2f}" for delta in deltas]
    bar_colors = ["#2a9d8f" if label == selected_label else "#b8c0c8" for label in delta_labels]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9))
    axes[0].bar(x, avg_stop_samples, color=bar_colors, edgecolor="#333333", linewidth=0.5)
    axes[0].axhline(baseline_samples, color="#333333", linestyle="--", linewidth=1.1)
    axes[0].set_title("Average generated samples")
    axes[0].set_ylabel("Samples before stop")
    axes[0].set_ylim(0, baseline_samples + 2)
    axes[0].set_xticks(x, delta_labels)
    axes[0].grid(axis="y", alpha=0.25)
    annotate_bars(axes[0], x, avg_stop_samples, fmt="{:.2f}")

    avg_pct = [value * 100.0 for value in avg_abs_diff]
    axes[1].bar(x, avg_pct, color=bar_colors, edgecolor="#333333", linewidth=0.5)
    axes[1].set_title("Average score difference")
    axes[1].set_ylabel("|score(stop)-score(20)| (%)")
    axes[1].set_ylim(0, max(avg_pct) * 1.32)
    axes[1].set_xticks(x, delta_labels)
    axes[1].grid(axis="y", alpha=0.25)
    annotate_bars(axes[1], x, avg_pct, fmt="{:.2f}")

    worst_pct = [value * 100.0 for value in worst_abs_diff]
    axes[2].bar(x, worst_pct, color=bar_colors, edgecolor="#333333", linewidth=0.5)
    axes[2].set_title("Worst-case score difference")
    axes[2].set_ylabel("max |score diff| (%)")
    axes[2].set_ylim(0, max(worst_pct) * 1.25)
    axes[2].set_xticks(x, delta_labels)
    axes[2].grid(axis="y", alpha=0.25)
    annotate_bars(axes[2], x, worst_pct, fmt="{:.2f}")
    for ax in axes:
        ax.set_xlabel("Delta threshold")
        ax.tick_params(axis="x", rotation=0)
    fig.suptitle("Artifact 04. Delta threshold trade-off with window size N=3", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(figure_dir / "04_delta_threshold_tradeoff_0p01_to_0p05.png", dpi=180)
    plt.close(fig)



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build or regenerate the early-stopping artifact for the SelfCheckGPT "
            "window=3, delta=0.03 experiment."
        )
    )
    parser.add_argument(
        "--source-output-dir",
        type=Path,
        default=None,
        help=(
            "Optional full experiment output directory containing curves.csv, "
            "sample_trace.csv, generation_records, and metadata.json. If omitted, "
            "figures are regenerated from the compact CSV files already in artifact-dir."
        ),
    )
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--window-size", type=int, default=3)
    parser.add_argument("--selected-delta", type=float, default=0.03)
    parser.add_argument("--baseline-samples", type=int, default=20)
    parser.add_argument(
        "--deltas",
        type=float,
        nargs="+",
        default=DEFAULT_DELTAS,
        help="Delta thresholds to summarize when --source-output-dir is provided.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    artifact_dir = args.artifact_dir.resolve()
    if args.source_output_dir is not None:
        build_data_from_source(
            source_output_dir=args.source_output_dir.resolve(),
            artifact_dir=artifact_dir,
            window_size=args.window_size,
            deltas=list(args.deltas),
            selected_delta=args.selected_delta,
            baseline_samples=args.baseline_samples,
        )
    regenerate_figures_from_data(
        artifact_dir=artifact_dir,
        selected_delta=args.selected_delta,
        baseline_samples=args.baseline_samples,
    )
    print(f"Artifact directory: {artifact_dir}")
    print(f"Figures directory: {artifact_dir / 'figures'}")
    print(f"Data directory: {artifact_dir / 'data'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
