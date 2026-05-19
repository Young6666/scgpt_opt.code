from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from selfcheckgpt.hallucination_pipeline.saturation import describe_sample_counts

LABEL_MAPPING = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _distribution_with_full_axis(counter: Counter[int], max_sample_count: int) -> dict[int, int]:
    return {sample_count: int(counter.get(sample_count, 0)) for sample_count in range(1, max_sample_count + 1)}


def summarize_analysis_directory(output_dir: Path) -> dict[str, Any]:
    metadata_path = output_dir / "metadata.json"
    metadata = _read_json(metadata_path) if metadata_path.exists() else {}

    analysis_dir = output_dir / "analysis_records"
    analysis_paths = sorted(analysis_dir.glob("*.json"))

    expected_num_records = metadata.get("num_records")
    max_sample_count = None
    config = metadata.get("config", {})
    if config:
        max_sample_count = config.get("max_samples")

    observed_sample_count = 0
    stability_counts: Counter[int] = Counter()
    kneedle_counts: Counter[int] = Counter()

    for path in analysis_paths:
        payload = _read_json(path)
        if payload.get("document_prefix_scores"):
            observed_sample_count = max(observed_sample_count, len(payload["document_prefix_scores"]))
        stability_counts[int(payload["stability_band_saturation"]["sample_count"])] += 1
        kneedle_counts[int(payload["kneedle_saturation"]["sample_count"])] += 1

    if max_sample_count is None:
        max_sample_count = observed_sample_count
    max_sample_count = int(max_sample_count or 0)

    stability_distribution = _distribution_with_full_axis(stability_counts, max_sample_count)
    kneedle_distribution = _distribution_with_full_axis(kneedle_counts, max_sample_count)

    num_analysis_records = len(analysis_paths)
    missing_analysis_records = (
        int(expected_num_records) - num_analysis_records
        if expected_num_records is not None
        else None
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "expected_num_records": expected_num_records,
        "num_analysis_records": num_analysis_records,
        "missing_analysis_records": missing_analysis_records,
        "all_records_present": (
            missing_analysis_records == 0 if missing_analysis_records is not None else None
        ),
        "max_sample_count": max_sample_count,
        "stability_saturation_distribution": stability_distribution,
        "kneedle_saturation_distribution": kneedle_distribution,
        "stability_saturation_stats": describe_sample_counts(stability_counts.elements()),
        "kneedle_saturation_stats": describe_sample_counts(kneedle_counts.elements()),
    }


def _write_distribution_csv(summary: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "sample_count", "count"])
        writer.writeheader()
        for method_key in ("stability_saturation_distribution", "kneedle_saturation_distribution"):
            method_name = method_key.replace("_distribution", "")
            distribution = summary[method_key]
            for sample_count_str, count in distribution.items():
                writer.writerow(
                    {
                        "method": method_name,
                        "sample_count": int(sample_count_str),
                        "count": int(count),
                    }
                )


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _plot_histogram(
    distribution: dict[int, int] | dict[str, int],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    xs = [int(x) for x in distribution.keys()]
    ys = [int(value) for value in distribution.values()]

    plt.figure(figsize=(8, 4.8))
    if xs:
        plt.bar(xs, ys, color="#cc5a2f", edgecolor="black", width=0.8)
    plt.xlabel("Saturation point (sample count)")
    plt.ylabel("Number of data points")
    plt.title(title)
    if xs:
        plt.xticks(xs)
    plt.grid(axis="y", alpha=0.25)
    for x, y in zip(xs, ys):
        if y > 0:
            plt.text(x, y, str(y), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _analysis_paths(output_dir: Path) -> list[Path]:
    analysis_dir = output_dir / "analysis_records"
    return sorted(analysis_dir.glob("*.json"))


def _extract_document_curve(payload: dict[str, Any]) -> tuple[list[int], list[float]]:
    curve = payload.get("document_prefix_scores", [])
    xs = [int(point["sample_count"]) for point in curve]
    ys = [float(point["hallucination_score"]) for point in curve]
    return xs, ys


def _compute_prefix_spearman_curve(
    ys: list[float],
    min_prefix: int = 3,
) -> tuple[list[int], list[float]]:
    xs: list[int] = []
    rhos: list[float] = []
    for prefix_size in range(max(2, min_prefix), len(ys) + 1):
        prefix_scores = np.asarray(ys[:prefix_size], dtype=float)
        if np.allclose(prefix_scores, prefix_scores[0]):
            xs.append(prefix_size)
            rhos.append(0.0)
            continue
        rho, _ = spearmanr(np.arange(1, prefix_size + 1, dtype=float), prefix_scores)
        if np.isnan(rho):
            continue
        xs.append(prefix_size)
        rhos.append(float(rho))
    return xs, rhos


def _annotation_mean_score(annotation_counts: dict[str, int] | None) -> float | None:
    if not annotation_counts:
        return None
    total = int(sum(int(count) for count in annotation_counts.values()))
    if total <= 0:
        return None
    weighted_sum = 0.0
    for label, count in annotation_counts.items():
        if label not in LABEL_MAPPING:
            continue
        weighted_sum += LABEL_MAPPING[label] * int(count)
    return float(weighted_sum / total)


def plot_analysis_curve(
    analysis_path: Path,
    output_path: Path | None = None,
    include_saturation_markers: bool = True,
) -> Path:
    payload = _read_json(analysis_path)
    xs, ys = _extract_document_curve(payload)

    if output_path is None:
        output_path = analysis_path.with_suffix(".png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8.4, 4.8))
    if xs:
        plt.plot(xs, ys, color="#1f77b4", marker="o", linewidth=2, markersize=4)
    plt.xlabel("Sample count")
    plt.ylabel("Hallucination score")
    plt.title(payload.get("subject", analysis_path.stem))
    if xs:
        plt.xticks(xs)
    plt.grid(alpha=0.25)

    if include_saturation_markers and xs:
        stability_k = int(payload["stability_band_saturation"]["sample_count"])
        kneedle_k = int(payload["kneedle_saturation"]["sample_count"])
        plt.axvline(
            stability_k,
            color="#cc5a2f",
            linestyle="--",
            linewidth=1.5,
            label=f"stability={stability_k}",
        )
        plt.axvline(
            kneedle_k,
            color="#2c8a4b",
            linestyle=":",
            linewidth=1.5,
            label=f"kneedle={kneedle_k}",
        )
        plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_analysis_curves_for_directory(
    output_dir: Path,
    plots_dir: Path | None = None,
    include_saturation_markers: bool = True,
) -> list[Path]:
    analysis_paths = _analysis_paths(output_dir)
    if plots_dir is None:
        plots_dir = output_dir / "analysis_curve_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    written_paths: list[Path] = []
    for analysis_path in analysis_paths:
        plot_path = plots_dir / f"{analysis_path.stem}.png"
        written_paths.append(
            plot_analysis_curve(
                analysis_path,
                output_path=plot_path,
                include_saturation_markers=include_saturation_markers,
            )
        )
    return written_paths


def plot_overlaid_analysis_curves(
    output_dir: Path,
    output_path: Path | None = None,
    line_alpha: float = 0.12,
    mean_linewidth: float = 3.0,
) -> Path:
    analysis_paths = _analysis_paths(output_dir)
    if output_path is None:
        output_path = output_dir / "analysis_curve_overlay.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    curve_payloads: list[tuple[str, list[int], list[float]]] = []
    max_sample_count = 0
    for analysis_path in analysis_paths:
        payload = _read_json(analysis_path)
        xs, ys = _extract_document_curve(payload)
        if not xs:
            continue
        curve_payloads.append((analysis_path.stem, xs, ys))
        max_sample_count = max(max_sample_count, max(xs))

    plt.figure(figsize=(9.2, 5.4))

    if not curve_payloads:
        plt.title("Hallucination score curves")
        plt.xlabel("Sample count")
        plt.ylabel("Hallucination score")
        plt.text(0.5, 0.5, "No analysis curves found", ha="center", va="center", transform=plt.gca().transAxes)
        plt.tight_layout()
        plt.savefig(output_path, dpi=160)
        plt.close()
        return output_path

    aligned_scores = np.full((len(curve_payloads), max_sample_count), np.nan, dtype=float)
    for row_index, (_, xs, ys) in enumerate(curve_payloads):
        plt.plot(xs, ys, color="#4c72b0", linewidth=1.1, alpha=line_alpha)
        for x, y in zip(xs, ys):
            aligned_scores[row_index, x - 1] = y

    mean_curve = np.nanmean(aligned_scores, axis=0)
    valid_mask = ~np.isnan(mean_curve)
    mean_xs = np.arange(1, max_sample_count + 1, dtype=int)[valid_mask]
    mean_ys = mean_curve[valid_mask]

    plt.plot(
        mean_xs,
        mean_ys,
        color="#c23b22",
        linewidth=mean_linewidth,
        label=f"Mean hallucination score (n={len(curve_payloads)})",
    )

    plt.xlabel("Sample count")
    plt.ylabel("Hallucination score")
    plt.title("Hallucination score curves across all data")
    if max_sample_count <= 40:
        plt.xticks(range(1, max_sample_count + 1))
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_overlaid_spearman_curves(
    output_dir: Path,
    output_path: Path | None = None,
    min_prefix: int = 3,
    line_alpha: float = 0.14,
    mean_linewidth: float = 3.0,
) -> Path:
    analysis_paths = _analysis_paths(output_dir)
    if output_path is None:
        output_path = output_dir / "spearman_curve_overlay.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    curve_payloads: list[tuple[str, list[int], list[float]]] = []
    max_sample_count = 0
    for analysis_path in analysis_paths:
        payload = _read_json(analysis_path)
        _, ys = _extract_document_curve(payload)
        xs, rhos = _compute_prefix_spearman_curve(ys, min_prefix=min_prefix)
        if not xs:
            continue
        curve_payloads.append((analysis_path.stem, xs, rhos))
        max_sample_count = max(max_sample_count, max(xs))

    plt.figure(figsize=(9.2, 5.4))

    if not curve_payloads:
        plt.title("Prefix Spearman curves")
        plt.xlabel("Sample count")
        plt.ylabel("Spearman rho")
        plt.text(0.5, 0.5, "No Spearman curves found", ha="center", va="center", transform=plt.gca().transAxes)
        plt.tight_layout()
        plt.savefig(output_path, dpi=160)
        plt.close()
        return output_path

    first_sample_count = min(min(xs) for _, xs, _ in curve_payloads)
    aligned_rhos = np.full(
        (len(curve_payloads), max_sample_count - first_sample_count + 1),
        np.nan,
        dtype=float,
    )
    for row_index, (_, xs, rhos) in enumerate(curve_payloads):
        plt.plot(xs, rhos, color="#2f6f91", linewidth=1.0, alpha=line_alpha)
        for x, rho in zip(xs, rhos):
            aligned_rhos[row_index, x - first_sample_count] = rho

    mean_curve = np.nanmean(aligned_rhos, axis=0)
    mean_xs = np.arange(first_sample_count, max_sample_count + 1, dtype=int)
    mean_ys = mean_curve

    plt.plot(
        mean_xs,
        mean_ys,
        color="#c23b22",
        linewidth=mean_linewidth,
        label=f"Mean Spearman rho (n={len(curve_payloads)})",
    )
    plt.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--", alpha=0.8)
    plt.ylim(-1.05, 1.05)
    plt.xlim(first_sample_count, max_sample_count)
    plt.xlabel("Sample count")
    plt.ylabel("Spearman rho")
    plt.title("Prefix Spearman curves across all data")
    if max_sample_count <= 40:
        plt.xticks(range(first_sample_count, max_sample_count + 1))
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def summarize_proxy_passage_ranking(output_dir: Path) -> dict[str, Any]:
    analysis_paths = _analysis_paths(output_dir)
    records: list[dict[str, Any]] = []
    observed_max_sample_count = 0

    for analysis_path in analysis_paths:
        payload = _read_json(analysis_path)
        human_proxy_score = _annotation_mean_score(payload.get("annotation_counts"))
        xs, ys = _extract_document_curve(payload)
        if human_proxy_score is None or not xs or not ys:
            continue
        observed_max_sample_count = max(observed_max_sample_count, max(xs))
        records.append(
            {
                "analysis_path": str(analysis_path),
                "row_index": payload.get("row_index"),
                "wiki_bio_test_idx": payload.get("wiki_bio_test_idx"),
                "subject": payload.get("subject"),
                "human_proxy_score": human_proxy_score,
                "predicted_scores": ys,
            }
        )

    rows: list[dict[str, Any]] = []
    for sample_count in range(1, observed_max_sample_count + 1):
        predicted_scores: list[float] = []
        human_scores: list[float] = []
        for record in records:
            scores = record["predicted_scores"]
            if len(scores) < sample_count:
                continue
            predicted_scores.append(float(scores[sample_count - 1]))
            human_scores.append(float(record["human_proxy_score"]))
        if len(predicted_scores) < 2:
            rho = float("nan")
            p_value = float("nan")
        else:
            rho, p_value = spearmanr(predicted_scores, human_scores)
        rows.append(
            {
                "sample_count": sample_count,
                "spearman_rankcc": None if np.isnan(rho) else float(rho),
                "p_value": None if np.isnan(p_value) else float(p_value),
                "num_records": len(predicted_scores),
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "label_mapping": LABEL_MAPPING,
        "num_analysis_records_total": len(analysis_paths),
        "num_analysis_records_used": len(records),
        "max_sample_count": observed_max_sample_count,
        "rows": rows,
    }


def _write_proxy_passage_ranking_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_count", "spearman_rankcc", "p_value", "num_records"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_proxy_passage_ranking(
    rows: list[dict[str, Any]],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    xs = [int(row["sample_count"]) for row in rows if row["spearman_rankcc"] is not None]
    ys = [float(row["spearman_rankcc"]) for row in rows if row["spearman_rankcc"] is not None]
    ns = [int(row["num_records"]) for row in rows if row["spearman_rankcc"] is not None]

    plt.figure(figsize=(7.6, 4.8))
    line = None
    if xs:
        line, = plt.plot(xs, ys, color="#c23b22", marker="o", linewidth=2.2, markersize=4)
    plt.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--", alpha=0.8)
    plt.xlabel("Num. samples")
    plt.ylabel("Spearman's RankCC")
    plt.title(title)
    if xs:
        plt.xticks(xs)
        label = f"Available analysis records (n={max(ns)})"
        if line is not None:
            plt.legend([line], [label], loc="best")
    plt.ylim(-1.05, 1.05)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def write_proxy_passage_ranking_artifacts(
    output_dir: Path,
    summary: dict[str, Any],
) -> dict[str, Any]:
    csv_path = output_dir / "proxy_passage_ranking_spearman.csv"
    png_path = output_dir / "proxy_passage_ranking_spearman.png"
    pdf_path = output_dir / "proxy_passage_ranking_spearman.pdf"
    summary_json_path = output_dir / "proxy_passage_ranking_summary.json"

    _write_proxy_passage_ranking_csv(summary["rows"], csv_path)
    plot_title = (
        "Proxy passage ranking from current prompt analysis\n"
        "(Mistral prompt scores vs transferred GPT-3 human labels)"
    )
    _plot_proxy_passage_ranking(summary["rows"], png_path, plot_title)
    _plot_proxy_passage_ranking(summary["rows"], pdf_path, plot_title)

    summary = {
        **summary,
        "csv_path": str(csv_path),
        "png_path": str(png_path),
        "pdf_path": str(pdf_path),
        "summary_json": str(summary_json_path),
    }
    summary_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def summarize_score_convergence(output_dir: Path) -> dict[str, Any]:
    curves_csv_path = output_dir / "curves.csv"
    rows = _read_csv_rows(curves_csv_path)

    grouped: dict[str, dict[int, float]] = {}
    for row in rows:
        row_key = row["row_index"]
        sample_count = int(row["sample_count"])
        score = float(row["hallucination_score"])
        grouped.setdefault(row_key, {})[sample_count] = score

    if not grouped:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(output_dir),
            "num_records": 0,
            "max_sample_count": 0,
            "rows": [],
        }

    max_sample_count = max(max(sample_map.keys()) for sample_map in grouped.values())
    summary_rows: list[dict[str, Any]] = []
    for sample_count in range(1, max_sample_count + 1):
        gaps: list[float] = []
        for sample_map in grouped.values():
            if sample_count not in sample_map or max_sample_count not in sample_map:
                continue
            gaps.append(abs(sample_map[sample_count] - sample_map[max_sample_count]))
        if gaps:
            summary_rows.append(
                {
                    "sample_count": sample_count,
                    "median_abs_gap_to_final": float(np.median(gaps)),
                    "q25_abs_gap_to_final": float(np.quantile(gaps, 0.25)),
                    "q75_abs_gap_to_final": float(np.quantile(gaps, 0.75)),
                    "p90_abs_gap_to_final": float(np.quantile(gaps, 0.90)),
                    "num_records": len(gaps),
                }
            )
        else:
            summary_rows.append(
                {
                    "sample_count": sample_count,
                    "median_abs_gap_to_final": float("nan"),
                    "q25_abs_gap_to_final": float("nan"),
                    "q75_abs_gap_to_final": float("nan"),
                    "p90_abs_gap_to_final": float("nan"),
                    "num_records": 0,
                }
            )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "num_records": len(grouped),
        "max_sample_count": max_sample_count,
        "curves_csv": str(curves_csv_path),
        "rows": summary_rows,
    }


def _write_score_convergence_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_count",
                "median_abs_gap_to_final",
                "q25_abs_gap_to_final",
                "q75_abs_gap_to_final",
                "p90_abs_gap_to_final",
                "num_records",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_score_convergence(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    xs = [int(row["sample_count"]) for row in rows]
    med = [float(row["median_abs_gap_to_final"]) for row in rows]
    q25 = [float(row["q25_abs_gap_to_final"]) for row in rows]
    q75 = [float(row["q75_abs_gap_to_final"]) for row in rows]
    p90 = [float(row["p90_abs_gap_to_final"]) for row in rows]

    plt.figure(figsize=(7.6, 4.8))
    plt.plot(xs, med, color="#c23b22", linewidth=2.2, marker="o", markersize=4, label="Median")
    plt.fill_between(xs, q25, q75, color="#f3b29b", alpha=0.45, label="IQR")
    plt.plot(xs, p90, color="#7a4b3a", linewidth=1.4, linestyle="--", label="90th percentile")
    plt.xlabel("Num. samples")
    plt.ylabel("|score(N) - score(final)|")
    plt.title("Convergence of document hallucination score to the final estimate")
    plt.xticks(xs)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def write_score_convergence_artifacts(
    output_dir: Path,
    summary: dict[str, Any],
) -> dict[str, Any]:
    csv_path = output_dir / "score_convergence_to_final.csv"
    png_path = output_dir / "score_convergence_to_final.png"
    pdf_path = output_dir / "score_convergence_to_final.pdf"
    summary_json_path = output_dir / "score_convergence_to_final_summary.json"

    _write_score_convergence_csv(summary["rows"], csv_path)
    _plot_score_convergence(summary["rows"], png_path)
    _plot_score_convergence(summary["rows"], pdf_path)

    summary = {
        **summary,
        "csv_path": str(csv_path),
        "png_path": str(png_path),
        "pdf_path": str(pdf_path),
        "summary_json": str(summary_json_path),
    }
    summary_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def summarize_saturation_cdf(output_dir: Path) -> dict[str, Any]:
    saturation_csv_path = output_dir / "saturation_points.csv"
    rows = _read_csv_rows(saturation_csv_path)
    if not rows:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(output_dir),
            "num_records": 0,
            "max_sample_count": 0,
            "rows": [],
        }

    stability_values = [int(row["stability_saturation_sample_count"]) for row in rows]
    kneedle_values = [int(row["kneedle_sample_count"]) for row in rows]
    max_sample_count = max(stability_values + kneedle_values)
    summary_rows: list[dict[str, Any]] = []
    for sample_count in range(1, max_sample_count + 1):
        summary_rows.append(
            {
                "sample_count": sample_count,
                "stability_cdf": float(np.mean(np.asarray(stability_values) <= sample_count)),
                "kneedle_cdf": float(np.mean(np.asarray(kneedle_values) <= sample_count)),
                "num_records": len(rows),
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "num_records": len(rows),
        "max_sample_count": max_sample_count,
        "saturation_points_csv": str(saturation_csv_path),
        "rows": summary_rows,
    }


def _write_saturation_cdf_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_count", "stability_cdf", "kneedle_cdf", "num_records"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_saturation_cdf(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    xs = [int(row["sample_count"]) for row in rows]
    stability = [float(row["stability_cdf"]) for row in rows]
    kneedle = [float(row["kneedle_cdf"]) for row in rows]

    plt.figure(figsize=(7.6, 4.8))
    plt.plot(xs, stability, color="#c23b22", linewidth=2.2, marker="o", markersize=4, label="Stability")
    plt.plot(xs, kneedle, color="#2f6f91", linewidth=2.0, marker="s", markersize=3.5, label="Kneedle")
    plt.xlabel("Sample count")
    plt.ylabel("Cumulative fraction saturated")
    plt.title("CDF of saturation points across data")
    plt.xticks(xs)
    plt.ylim(0.0, 1.02)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def write_saturation_cdf_artifacts(
    output_dir: Path,
    summary: dict[str, Any],
) -> dict[str, Any]:
    csv_path = output_dir / "saturation_cdf.csv"
    png_path = output_dir / "saturation_cdf.png"
    pdf_path = output_dir / "saturation_cdf.pdf"
    summary_json_path = output_dir / "saturation_cdf_summary.json"

    _write_saturation_cdf_csv(summary["rows"], csv_path)
    _plot_saturation_cdf(summary["rows"], png_path)
    _plot_saturation_cdf(summary["rows"], pdf_path)

    summary = {
        **summary,
        "csv_path": str(csv_path),
        "png_path": str(png_path),
        "pdf_path": str(pdf_path),
        "summary_json": str(summary_json_path),
    }
    summary_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def summarize_sweet_spot_report(output_dir: Path) -> dict[str, Any]:
    proxy_summary = summarize_proxy_passage_ranking(output_dir)
    convergence_summary = summarize_score_convergence(output_dir)
    cdf_summary = summarize_saturation_cdf(output_dir)

    proxy_rows = [row for row in proxy_summary["rows"] if row["spearman_rankcc"] is not None]
    peak_spearman_row = max(proxy_rows, key=lambda row: float(row["spearman_rankcc"])) if proxy_rows else None
    near_peak_sample_count = None
    if peak_spearman_row is not None:
        peak_value = float(peak_spearman_row["spearman_rankcc"])
        threshold = 0.95 * peak_value
        for row in proxy_rows:
            if float(row["spearman_rankcc"]) >= threshold:
                near_peak_sample_count = int(row["sample_count"])
                break

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "proxy_peak_spearman_sample_count": (
            int(peak_spearman_row["sample_count"]) if peak_spearman_row is not None else None
        ),
        "proxy_peak_spearman_value": (
            float(peak_spearman_row["spearman_rankcc"]) if peak_spearman_row is not None else None
        ),
        "proxy_first_sample_count_above_95pct_peak": near_peak_sample_count,
        "score_convergence_final_median_gap": (
            float(convergence_summary["rows"][-1]["median_abs_gap_to_final"])
            if convergence_summary["rows"]
            else None
        ),
        "proxy_summary_json": str(output_dir / "proxy_passage_ranking_summary.json"),
        "score_convergence_summary_json": str(output_dir / "score_convergence_to_final_summary.json"),
        "saturation_cdf_summary_json": str(output_dir / "saturation_cdf_summary.json"),
    }


def write_sweet_spot_report_artifacts(
    output_dir: Path,
    report_summary: dict[str, Any],
) -> dict[str, Any]:
    summary_json_path = output_dir / "sweet_spot_report_summary.json"
    report_summary = {
        **report_summary,
        "summary_json": str(summary_json_path),
    }
    summary_json_path.write_text(json.dumps(report_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return report_summary


def write_saturation_summary_artifacts(
    output_dir: Path,
    summary: dict[str, Any],
) -> dict[str, Any]:
    summary_json_path = output_dir / "saturation_distribution_summary.json"
    distribution_csv_path = output_dir / "saturation_distribution.csv"
    stability_histogram_path = output_dir / "stability_saturation_histogram.png"
    kneedle_histogram_path = output_dir / "kneedle_saturation_histogram.png"

    _write_distribution_csv(summary, distribution_csv_path)
    _plot_histogram(
        summary["stability_saturation_distribution"],
        stability_histogram_path,
        "Stability Saturation Point Histogram",
    )
    _plot_histogram(
        summary["kneedle_saturation_distribution"],
        kneedle_histogram_path,
        "Kneedle Saturation Point Histogram",
    )

    summary = {
        **summary,
        "distribution_csv": str(distribution_csv_path),
        "stability_histogram_png": str(stability_histogram_path),
        "kneedle_histogram_png": str(kneedle_histogram_path),
    }
    summary_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["summary_json"] = str(summary_json_path)
    summary_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize saturation-point distributions from analysis_records and save histogram plots.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mistral_sample_saturation"),
        help="Experiment output directory containing analysis_records and metadata.json.",
    )
    parser.add_argument(
        "--plot-analysis-curves",
        action="store_true",
        help="Also render one hallucination-score curve PNG per analysis_records JSON.",
    )
    parser.add_argument(
        "--analysis-curves-dir",
        type=Path,
        default=None,
        help="Optional directory where per-record analysis curve PNGs are written.",
    )
    parser.add_argument(
        "--plot-overlay-curves",
        action="store_true",
        help="Render one PNG with all document hallucination-score curves overlaid in faint lines plus a bold mean curve.",
    )
    parser.add_argument(
        "--overlay-curves-output",
        type=Path,
        default=None,
        help="Optional output path for the overlaid hallucination-score curves PNG.",
    )
    parser.add_argument(
        "--plot-overlay-spearman",
        action="store_true",
        help="Render one PNG with prefix Spearman-rho curves overlaid in faint lines plus a bold mean curve.",
    )
    parser.add_argument(
        "--overlay-spearman-output",
        type=Path,
        default=None,
        help="Optional output path for the overlaid prefix-Spearman curves PNG.",
    )
    parser.add_argument(
        "--spearman-min-prefix",
        type=int,
        default=3,
        help="Minimum prefix size used when computing prefix Spearman curves.",
    )
    parser.add_argument(
        "--plot-proxy-passage-ranking",
        action="store_true",
        help="Compute and render a proxy passage-ranking Spearman curve from current analysis_records only.",
    )
    parser.add_argument(
        "--plot-sweet-spot-report",
        action="store_true",
        help="Render the full sweet-spot graph set: proxy ranking, score convergence, and saturation CDF.",
    )
    return parser


def main(argv: Sequence[str] | None = None, project_root: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = project_root or Path.cwd()
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir

    summary = summarize_analysis_directory(output_dir)
    summary = write_saturation_summary_artifacts(output_dir, summary)
    curve_plot_count = 0
    analysis_curves_dir = None
    overlay_plot_path = None
    overlay_spearman_path = None
    proxy_passage_ranking_summary = None
    score_convergence_summary = None
    saturation_cdf_summary = None
    sweet_spot_report_summary = None
    if args.plot_analysis_curves:
        analysis_curves_dir = (
            args.analysis_curves_dir
            if args.analysis_curves_dir is not None and args.analysis_curves_dir.is_absolute()
            else (root / args.analysis_curves_dir if args.analysis_curves_dir is not None else output_dir / "analysis_curve_plots")
        )
        written_paths = plot_analysis_curves_for_directory(output_dir, plots_dir=analysis_curves_dir)
        curve_plot_count = len(written_paths)
    if args.plot_overlay_curves:
        overlay_plot_path = (
            args.overlay_curves_output
            if args.overlay_curves_output is not None and args.overlay_curves_output.is_absolute()
            else (root / args.overlay_curves_output if args.overlay_curves_output is not None else output_dir / "analysis_curve_overlay.png")
        )
        overlay_plot_path = plot_overlaid_analysis_curves(output_dir, output_path=overlay_plot_path)
    if args.plot_overlay_spearman:
        overlay_spearman_path = (
            args.overlay_spearman_output
            if args.overlay_spearman_output is not None and args.overlay_spearman_output.is_absolute()
            else (root / args.overlay_spearman_output if args.overlay_spearman_output is not None else output_dir / "spearman_curve_overlay.png")
        )
        overlay_spearman_path = plot_overlaid_spearman_curves(
            output_dir,
            output_path=overlay_spearman_path,
            min_prefix=max(2, int(args.spearman_min_prefix)),
        )
    if args.plot_proxy_passage_ranking or args.plot_sweet_spot_report:
        proxy_passage_ranking_summary = write_proxy_passage_ranking_artifacts(
            output_dir,
            summarize_proxy_passage_ranking(output_dir),
        )
    if args.plot_sweet_spot_report:
        score_convergence_summary = write_score_convergence_artifacts(
            output_dir,
            summarize_score_convergence(output_dir),
        )
        saturation_cdf_summary = write_saturation_cdf_artifacts(
            output_dir,
            summarize_saturation_cdf(output_dir),
        )
        sweet_spot_report_summary = write_sweet_spot_report_artifacts(
            output_dir,
            summarize_sweet_spot_report(output_dir),
        )

    print(f"Output directory: {output_dir}")
    print(
        f"Analysis records: {summary['num_analysis_records']}"
        + (
            f" / {summary['expected_num_records']}"
            if summary["expected_num_records"] is not None
            else ""
        )
    )
    print(f"All records present: {summary['all_records_present']}")
    print(f"Stability distribution: {summary['stability_saturation_distribution']}")
    print(f"Kneedle distribution: {summary['kneedle_saturation_distribution']}")
    print(f"Summary JSON: {summary['summary_json']}")
    print(f"Stability histogram: {summary['stability_histogram_png']}")
    print(f"Kneedle histogram: {summary['kneedle_histogram_png']}")
    if args.plot_analysis_curves:
        print(f"Analysis curve PNGs: {curve_plot_count}")
        print(f"Analysis curves directory: {analysis_curves_dir}")
    if args.plot_overlay_curves:
        print(f"Overlay curve PNG: {overlay_plot_path}")
    if args.plot_overlay_spearman:
        print(f"Overlay Spearman PNG: {overlay_spearman_path}")
    if args.plot_proxy_passage_ranking or args.plot_sweet_spot_report:
        print(
            "Proxy passage ranking:"
            f" used={proxy_passage_ranking_summary['num_analysis_records_used']}"
            f" / total={proxy_passage_ranking_summary['num_analysis_records_total']}"
        )
        print(f"Proxy passage ranking CSV: {proxy_passage_ranking_summary['csv_path']}")
        print(f"Proxy passage ranking PNG: {proxy_passage_ranking_summary['png_path']}")
        print(f"Proxy passage ranking PDF: {proxy_passage_ranking_summary['pdf_path']}")
    if args.plot_sweet_spot_report:
        print(f"Score convergence CSV: {score_convergence_summary['csv_path']}")
        print(f"Score convergence PNG: {score_convergence_summary['png_path']}")
        print(f"Score convergence PDF: {score_convergence_summary['pdf_path']}")
        print(f"Saturation CDF CSV: {saturation_cdf_summary['csv_path']}")
        print(f"Saturation CDF PNG: {saturation_cdf_summary['png_path']}")
        print(f"Saturation CDF PDF: {saturation_cdf_summary['pdf_path']}")
        print(f"Sweet spot summary JSON: {sweet_spot_report_summary['summary_json']}")
        print(
            "Sweet spot proxy peak:"
            f" N={sweet_spot_report_summary['proxy_peak_spearman_sample_count']}"
            f" value={sweet_spot_report_summary['proxy_peak_spearman_value']}"
        )
        print(
            "Sweet spot first N above 95% peak:"
            f" {sweet_spot_report_summary['proxy_first_sample_count_above_95pct_peak']}"
        )
    return 0
