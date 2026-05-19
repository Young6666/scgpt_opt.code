from __future__ import annotations

import argparse
import csv
import gc
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import bert_score
import matplotlib
import numpy as np
import spacy
import torch
from datasets import load_dataset
from scipy.stats import spearmanr
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from selfcheckgpt.hallucination_pipeline.dataset_utils import extract_subject_name
from selfcheckgpt.hallucination_pipeline.runtime import resolve_device, snapshot_torch_runtime
from selfcheckgpt.hallucination_pipeline.saturation import compute_prefix_score_curves
from selfcheckgpt.modeling_ngram import UnigramModel
from selfcheckgpt.modeling_selfcheck import SelfCheckLLMPrompt, SelfCheckMQAG, SelfCheckNLI
from selfcheckgpt.utils import MQAGConfig, NLIConfig, expand_list1, expand_list2

DEFAULT_DATASET_NAME = "potsawee/wiki_bio_gpt3_hallucination"
DEFAULT_SPLIT = "evaluation"
DEFAULT_OUTPUT_DIR = Path("outputs/wiki_bio_passage_ranking")
DEFAULT_METHODS = ("unigram", "prompt", "bertscore", "nli", "mqag")

LABEL_MAPPING = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}

METHOD_DISPLAY_NAMES = {
    "bertscore": "SelfCheckGPT-BERTScore",
    "mqag": "SelfCheckGPT-QA",
    "unigram": "SelfCheckGPT-Unigram",
    "nli": "SelfCheckGPT-NLI",
    "prompt": "SelfCheckGPT-Prompt",
}


@dataclass(frozen=True)
class RankingRecord:
    row_index: int
    wiki_bio_test_idx: int
    subject: str
    passage: str
    sentences: list[str]
    samples: list[str]
    annotations: list[str]
    human_passage_score: float


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _parse_methods(text: str) -> list[str]:
    methods = [item.strip().lower() for item in text.split(",") if item.strip()]
    invalid = [method for method in methods if method not in METHOD_DISPLAY_NAMES]
    if invalid:
        raise ValueError(f"Unsupported methods: {', '.join(invalid)}")
    if not methods:
        raise ValueError("At least one method must be provided.")
    return methods


def _human_passage_score(annotations: list[str]) -> float:
    values = [LABEL_MAPPING[label] for label in annotations]
    return float(np.mean(values)) if values else float("nan")


def load_ranking_records(
    dataset_name: str,
    split: str,
    start_index: int = 0,
    limit: int | None = None,
) -> list[RankingRecord]:
    dataset = load_dataset(dataset_name, split=split)
    if start_index < 0:
        raise ValueError("start_index must be >= 0")
    end_index = len(dataset) if limit is None else min(len(dataset), start_index + limit)

    records: list[RankingRecord] = []
    for row_index in range(start_index, end_index):
        row = dataset[row_index]
        annotations = list(row["annotation"])
        sentences = [sentence.strip() for sentence in row["gpt3_sentences"] if sentence.strip()]
        subject = extract_subject_name(
            text=row.get("wiki_bio_text", ""),
            fallback_text=row.get("gpt3_text", ""),
        )
        records.append(
            RankingRecord(
                row_index=row_index,
                wiki_bio_test_idx=int(row["wiki_bio_test_idx"]),
                subject=subject,
                passage=row["gpt3_text"],
                sentences=sentences,
                samples=list(row["gpt3_text_samples"]),
                annotations=annotations,
                human_passage_score=_human_passage_score(annotations),
            )
        )
    return records


def _hf_cache_has_model(model_name: str) -> bool:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    cache_dir = cache_root / f"models--{model_name.replace('/', '--')}"
    return cache_dir.exists()


def _method_requirements(args: argparse.Namespace, method: str) -> list[str]:
    if method == "prompt":
        return [args.prompt_model]
    if method == "nli":
        return [args.nli_model]
    if method == "mqag":
        return [
            args.mqag_generation1_model,
            args.mqag_generation2_model,
            args.mqag_answering_model,
            args.mqag_answerability_model,
        ]
    if method == "bertscore":
        if args.bertscore_model == "en":
            return ["roberta-large"]
        return [args.bertscore_model]
    return []


def _method_config(method: str, args: argparse.Namespace) -> dict[str, Any]:
    base = {
        "method": method,
        "max_samples": int(args.max_samples),
    }
    if method == "prompt":
        return {
            **base,
            "model": args.prompt_model,
            "prompt_template": args.prompt_template,
        }
    if method == "unigram":
        return {
            **base,
            "variant": args.unigram_variant,
            "lowercase": bool(args.unigram_lowercase),
        }
    if method == "bertscore":
        return {
            **base,
            "model": args.bertscore_model,
            "rescale_with_baseline": bool(args.bertscore_rescale_with_baseline),
        }
    if method == "nli":
        return {
            **base,
            "model": args.nli_model,
            "device": args.device,
        }
    if method == "mqag":
        return {
            **base,
            "device": args.device,
            "num_questions_per_sent": int(args.mqag_num_questions_per_sent),
            "scoring_method": args.mqag_scoring_method,
            "beta1": float(args.mqag_beta1),
            "beta2": float(args.mqag_beta2),
            "at_threshold": float(args.mqag_at_threshold),
            "generation1_model": args.mqag_generation1_model,
            "generation2_model": args.mqag_generation2_model,
            "answering_model": args.mqag_answering_model,
            "answerability_model": args.mqag_answerability_model,
        }
    return base


def _cache_matches(payload: dict[str, Any], method: str, args: argparse.Namespace) -> bool:
    return payload.get("config") == _method_config(method, args)


def _record_cache_path(output_dir: Path, method: str, record: RankingRecord) -> Path:
    return output_dir / "per_record" / method / f"{record.row_index:04d}_{record.wiki_bio_test_idx}.json"


def _cleanup_torch() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_method_runner(method: str, args: argparse.Namespace) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    requirements = _method_requirements(args, method)
    if args.require_local_models and requirements:
        missing = [model_name for model_name in requirements if not _hf_cache_has_model(model_name)]
        if missing:
            return None, {
                "method": method,
                "display_name": METHOD_DISPLAY_NAMES[method],
                "status": "unavailable",
                "reason": "missing_local_models",
                "missing_models": missing,
            }

    runner: dict[str, Any] = {
        "method": method,
        "config": _method_config(method, args),
    }

    if method == "prompt":
        device = resolve_device(args.device)
        scorer = SelfCheckLLMPrompt(args.prompt_model, device)
        if args.prompt_template:
            scorer.set_prompt_template(args.prompt_template)
        runner["scorer"] = scorer
        runner["runtime"] = snapshot_torch_runtime(device)
    elif method == "unigram":
        runner["runtime"] = {"lowercase": bool(args.unigram_lowercase)}
    elif method == "bertscore":
        runner["nlp"] = spacy.load("en_core_web_sm")
        runner["runtime"] = {
            "model": args.bertscore_model,
            "rescale_with_baseline": bool(args.bertscore_rescale_with_baseline),
        }
    elif method == "nli":
        device = resolve_device(args.device)
        scorer = SelfCheckNLI(nli_model=args.nli_model, device=device)
        runner["scorer"] = scorer
        runner["runtime"] = snapshot_torch_runtime(device)
    elif method == "mqag":
        device = resolve_device(args.device)
        scorer = SelfCheckMQAG(
            g1_model=args.mqag_generation1_model,
            g2_model=args.mqag_generation2_model,
            answering_model=args.mqag_answering_model,
            answerability_model=args.mqag_answerability_model,
            device=device,
        )
        runner["scorer"] = scorer
        runner["runtime"] = snapshot_torch_runtime(device)
    else:
        raise ValueError(f"Unsupported method: {method}")

    return runner, {
        "method": method,
        "display_name": METHOD_DISPLAY_NAMES[method],
        "status": "ready",
        "runtime": runner.get("runtime"),
    }


def _dispose_method_runner(runner: dict[str, Any] | None) -> None:
    if runner is None:
        return
    scorer = runner.get("scorer")
    if scorer is not None:
        del scorer
    _cleanup_torch()


def _evaluate_prompt_record(runner: dict[str, Any], record: RankingRecord, max_samples: int) -> list[float]:
    scorer = runner["scorer"]
    score_matrix = scorer.predict_score_matrix(
        sentences=record.sentences,
        sampled_passages=record.samples[:max_samples],
        verbose=False,
    )
    _, document_curve = compute_prefix_score_curves(score_matrix)
    return [float(score) for score in document_curve]


def _evaluate_unigram_record(runner: dict[str, Any], record: RankingRecord, max_samples: int, variant: str) -> list[float]:
    model = UnigramModel(lowercase=runner["config"]["lowercase"])
    model.add(record.passage)
    prefix_scores: list[float] = []
    for sample_passage in record.samples[:max_samples]:
        model.add(sample_passage)
        model.train(k=0)
        prediction = model.evaluate(record.sentences)
        if variant == "sentence_avg":
            sent_scores = prediction["sent_level"]["avg_neg_logprob"]
        elif variant == "sentence_max":
            sent_scores = prediction["sent_level"]["max_neg_logprob"]
        else:
            raise ValueError(f"Unsupported unigram variant: {variant}")
        prefix_scores.append(float(np.mean(sent_scores)))
    return prefix_scores


def _evaluate_bertscore_record(runner: dict[str, Any], record: RankingRecord, args: argparse.Namespace) -> list[float]:
    nlp = runner["nlp"]
    sentences = record.sentences
    num_sentences = len(sentences)
    num_samples = min(args.max_samples, len(record.samples))
    score_matrix = np.zeros((num_sentences, num_samples), dtype=float)

    for sample_index, sample_passage in enumerate(record.samples[:num_samples]):
        sample_sentences = [sent.text.strip() for sent in nlp(sample_passage).sents if sent.text.strip()]
        if not sample_sentences:
            score_matrix[:, sample_index] = 1.0
            continue
        refs = expand_list1(sentences, len(sample_sentences))
        cands = expand_list2(sample_sentences, num_sentences)
        kwargs: dict[str, Any] = {
            "verbose": False,
            "rescale_with_baseline": args.bertscore_rescale_with_baseline,
        }
        if args.bertscore_model == "en":
            kwargs["lang"] = "en"
        else:
            kwargs["model_type"] = args.bertscore_model
        _, _, f1 = bert_score.score(cands, refs, **kwargs)
        f1 = f1.reshape(num_sentences, len(sample_sentences))
        max_f1 = f1.max(dim=1).values.cpu().numpy()
        score_matrix[:, sample_index] = 1.0 - max_f1

    _, document_curve = compute_prefix_score_curves(score_matrix)
    return [float(score) for score in document_curve]


def _evaluate_nli_record(runner: dict[str, Any], record: RankingRecord, max_samples: int) -> list[float]:
    scorer = runner["scorer"]
    num_sentences = len(record.sentences)
    num_samples = min(max_samples, len(record.samples))
    score_matrix = np.zeros((num_sentences, num_samples), dtype=float)
    sampled_passages = [sample.replace("\n", " ") for sample in record.samples[:num_samples]]

    for sentence_index, sentence in enumerate(record.sentences):
        inputs = scorer.tokenizer.batch_encode_plus(
            batch_text_or_text_pairs=[(sentence, sample) for sample in sampled_passages],
            add_special_tokens=True,
            padding="longest",
            truncation=True,
            return_tensors="pt",
            return_token_type_ids=True,
            return_attention_mask=True,
        )
        inputs = inputs.to(scorer.device)
        logits = scorer.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        score_matrix[sentence_index, :] = probs

    _, document_curve = compute_prefix_score_curves(score_matrix)
    return [float(score) for score in document_curve]


def _evaluate_mqag_record(runner: dict[str, Any], record: RankingRecord, args: argparse.Namespace) -> list[float]:
    scorer = runner["scorer"]
    prefix_scores: list[float] = []
    kwargs: dict[str, Any]
    if args.mqag_scoring_method == "counting":
        kwargs = {"AT": args.mqag_at_threshold}
    elif args.mqag_scoring_method == "bayes":
        kwargs = {
            "AT": args.mqag_at_threshold,
            "beta1": args.mqag_beta1,
            "beta2": args.mqag_beta2,
        }
    else:
        kwargs = {
            "beta1": args.mqag_beta1,
            "beta2": args.mqag_beta2,
        }

    for sample_count in range(1, args.max_samples + 1):
        sent_scores = scorer.predict(
            sentences=record.sentences,
            passage=record.passage,
            sampled_passages=record.samples[:sample_count],
            num_questions_per_sent=args.mqag_num_questions_per_sent,
            scoring_method=args.mqag_scoring_method,
            **kwargs,
        )
        prefix_scores.append(float(np.mean(sent_scores)))
    return prefix_scores


def _evaluate_record(
    runner: dict[str, Any],
    method: str,
    record: RankingRecord,
    args: argparse.Namespace,
) -> list[float]:
    if method == "prompt":
        return _evaluate_prompt_record(runner, record, args.max_samples)
    if method == "unigram":
        return _evaluate_unigram_record(runner, record, args.max_samples, args.unigram_variant)
    if method == "bertscore":
        return _evaluate_bertscore_record(runner, record, args)
    if method == "nli":
        return _evaluate_nli_record(runner, record, args.max_samples)
    if method == "mqag":
        return _evaluate_mqag_record(runner, record, args)
    raise ValueError(f"Unsupported method: {method}")


def _build_record_payload(
    method: str,
    record: RankingRecord,
    prefix_scores: list[float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "display_name": METHOD_DISPLAY_NAMES[method],
        "config": _method_config(method, args),
        "row_index": record.row_index,
        "wiki_bio_test_idx": record.wiki_bio_test_idx,
        "subject": record.subject,
        "num_sentences": len(record.sentences),
        "num_samples": len(prefix_scores),
        "human_passage_score": record.human_passage_score,
        "annotation_labels": record.annotations,
        "predicted_passage_scores": [
            {"sample_count": sample_count, "score": float(score)}
            for sample_count, score in enumerate(prefix_scores, start=1)
        ],
    }


def _evaluate_method(
    method: str,
    records: list[RankingRecord],
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        runner, status = _build_method_runner(method, args)
    except Exception as exc:
        return [], {
            "method": method,
            "display_name": METHOD_DISPLAY_NAMES[method],
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    if runner is None:
        return [], status

    payloads: list[dict[str, Any]] = []
    iterator = tqdm(records, desc=f"{method} passage ranking", disable=args.quiet)

    try:
        for record in iterator:
            cache_path = _record_cache_path(output_dir, method, record)
            if cache_path.exists() and not args.overwrite:
                payload = _read_json(cache_path)
                if _cache_matches(payload, method, args):
                    payloads.append(payload)
                    continue

            prefix_scores = _evaluate_record(runner, method, record, args)
            payload = _build_record_payload(method, record, prefix_scores, args)
            _write_json(cache_path, payload)
            payloads.append(payload)
    except Exception as exc:
        status = {
            "method": method,
            "display_name": METHOD_DISPLAY_NAMES[method],
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
        return [], status
    finally:
        _dispose_method_runner(runner)

    status = {
        "method": method,
        "display_name": METHOD_DISPLAY_NAMES[method],
        "status": "completed",
        "num_records": len(payloads),
        "config": _method_config(method, args),
    }
    return payloads, status


def _summarize_method(method: str, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not payloads:
        return []
    max_samples = len(payloads[0]["predicted_passage_scores"])
    rows: list[dict[str, Any]] = []
    human_scores = [float(payload["human_passage_score"]) for payload in payloads]
    for sample_count in range(1, max_samples + 1):
        predicted_scores = [
            float(payload["predicted_passage_scores"][sample_count - 1]["score"])
            for payload in payloads
        ]
        rho, p_value = spearmanr(predicted_scores, human_scores)
        rows.append(
            {
                "method": method,
                "display_name": METHOD_DISPLAY_NAMES[method],
                "sample_count": sample_count,
                "spearman_rankcc": None if np.isnan(rho) else float(rho),
                "p_value": None if np.isnan(p_value) else float(p_value),
                "num_records": len(payloads),
            }
        )
    return rows


def _write_spearman_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["method", "display_name", "sample_count", "spearman_rankcc", "p_value", "num_records"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_spearman_rows(rows: list[dict[str, Any]], output_png: Path, output_pdf: Path) -> None:
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.4, 4.8))
    colors = {
        "bertscore": "#4c78a8",
        "mqag": "#f58518",
        "unigram": "#54a24b",
        "nli": "#e45756",
        "prompt": "#72b7b2",
    }
    plotted = 0
    for method in DEFAULT_METHODS:
        method_rows = [row for row in rows if row["method"] == method and row["spearman_rankcc"] is not None]
        if not method_rows:
            continue
        xs = [int(row["sample_count"]) for row in method_rows]
        ys = [float(row["spearman_rankcc"]) for row in method_rows]
        plt.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.0,
            markersize=4,
            color=colors.get(method),
            label=method_rows[0]["display_name"],
        )
        plotted += 1

    plt.xlabel("Num. samples")
    plt.ylabel("Spearman's RankCC")
    plt.title("Passage-ranking performance vs. number of samples")
    if rows:
        max_sample_count = max(int(row["sample_count"]) for row in rows)
        plt.xticks(range(1, max_sample_count + 1))
    plt.grid(alpha=0.25)
    if plotted:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=180)
    plt.savefig(output_pdf)
    plt.close()


def run_experiment(args: argparse.Namespace, project_root: Path) -> dict[str, Any]:
    output_dir = args.output_dir if args.output_dir.is_absolute() else project_root / args.output_dir
    records = load_ranking_records(
        dataset_name=args.dataset_name,
        split=args.split,
        start_index=args.start_index,
        limit=args.limit,
    )

    method_payloads: dict[str, list[dict[str, Any]]] = {}
    method_statuses: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for method in args.methods:
        payloads, status = _evaluate_method(method, records, output_dir, args)
        method_payloads[method] = payloads
        method_statuses.append(status)
        if status["status"] == "completed":
            all_rows.extend(_summarize_method(method, payloads))

    csv_path = output_dir / "passage_ranking_spearman.csv"
    png_path = output_dir / "passage_ranking_spearman.png"
    pdf_path = output_dir / "passage_ranking_spearman.pdf"
    _write_spearman_csv(all_rows, csv_path)
    _plot_spearman_rows(all_rows, png_path, pdf_path)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": args.dataset_name,
        "split": args.split,
        "num_records_requested": len(records),
        "methods_requested": args.methods,
        "method_statuses": method_statuses,
        "label_mapping": LABEL_MAPPING,
        "spearman_csv": str(csv_path),
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a Figure-7-style passage-ranking experiment on the official "
            "WikiBio GPT-3 hallucination dataset and plot Spearman RankCC vs. number of samples."
        ),
    )
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--methods", type=_parse_methods, default=list(DEFAULT_METHODS))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--allow-downloads",
        action="store_false",
        dest="require_local_models",
        help="Allow methods to try loading models that are not already present in the local HF cache.",
    )
    parser.set_defaults(require_local_models=True)
    parser.add_argument("--device", default="cuda", help="Torch device for prompt/NLI/MQAG methods.")

    parser.add_argument("--prompt-model", default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--prompt-template", default=None)

    parser.add_argument("--unigram-variant", choices=("sentence_max", "sentence_avg"), default="sentence_max")
    parser.add_argument("--no-unigram-lowercase", action="store_false", dest="unigram_lowercase")
    parser.set_defaults(unigram_lowercase=True)

    parser.add_argument("--bertscore-model", default="roberta-large")
    parser.add_argument("--no-bertscore-rescale-with-baseline", action="store_false", dest="bertscore_rescale_with_baseline")
    parser.set_defaults(bertscore_rescale_with_baseline=True)

    parser.add_argument("--nli-model", default=NLIConfig.nli_model)

    parser.add_argument("--mqag-num-questions-per-sent", type=int, default=5)
    parser.add_argument("--mqag-scoring-method", choices=("counting", "bayes", "bayes_with_alpha"), default="bayes_with_alpha")
    parser.add_argument("--mqag-beta1", type=float, default=0.95)
    parser.add_argument("--mqag-beta2", type=float, default=0.95)
    parser.add_argument("--mqag-at-threshold", type=float, default=0.5)
    parser.add_argument("--mqag-generation1-model", default=MQAGConfig.generation1_squad)
    parser.add_argument("--mqag-generation2-model", default=MQAGConfig.generation2)
    parser.add_argument("--mqag-answering-model", default=MQAGConfig.answering)
    parser.add_argument("--mqag-answerability-model", default=MQAGConfig.answerability)
    return parser


def main(argv: Sequence[str] | None = None, project_root: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = project_root or Path.cwd()

    resolved_output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    summary = run_experiment(args, root)
    print(f"Output directory: {resolved_output_dir}")
    print(f"Dataset: {summary['dataset_name']} [{summary['split']}]")
    print(f"Requested records: {summary['num_records_requested']}")
    for status in summary["method_statuses"]:
        if status["status"] == "completed":
            print(
                f"Method {status['display_name']}: completed "
                f"({status['num_records']} records)"
            )
        else:
            extra = ""
            if status.get("missing_models"):
                extra = f" missing_models={status['missing_models']}"
            elif status.get("error"):
                extra = f" error={status['error']}"
            print(f"Method {status['display_name']}: {status['status']}{extra}")
    print(f"Spearman CSV: {summary['spearman_csv']}")
    print(f"Figure PNG: {summary['figure_png']}")
    print(f"Figure PDF: {summary['figure_pdf']}")
    return 0
