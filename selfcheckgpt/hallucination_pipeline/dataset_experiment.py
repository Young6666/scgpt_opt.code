from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from tqdm import tqdm

from selfcheckgpt.hallucination_pipeline.config import GenerationConfig, SelfCheckConfig
from selfcheckgpt.hallucination_pipeline.dataset_utils import (
    DEFAULT_BIOGRAPHY_PROMPT_TEMPLATE,
    DatasetPromptRecord,
    load_prompt_records,
)
from selfcheckgpt.hallucination_pipeline.saturation import (
    check_recent_score_convergence,
    compute_prefix_score_curves,
    describe_sample_counts,
    find_kneedle_saturation_point,
    find_stability_band_saturation_point,
)


DEFAULT_EXPERIMENT_OUTPUT_DIR = Path("outputs/mistral_sample_saturation")
DYNAMIC_SAMPLE_LIMIT = 20
SAMPLE_CONTROL_OFF = "off"
SAMPLE_CONTROL_ACTUAL_SERVING = "actual_serving"
SAMPLE_CONTROL_PROFILE = "profile"
SAMPLE_CONTROL_MODES = (
    SAMPLE_CONTROL_OFF,
    SAMPLE_CONTROL_ACTUAL_SERVING,
    SAMPLE_CONTROL_PROFILE,
)


@dataclass(frozen=True)
class DatasetExperimentConfig:
    dataset_name: str = "potsawee/wiki_bio_gpt3_hallucination"
    dataset_split: str = "evaluation"
    start_index: int = 0
    limit: int | None = None
    output_dir: Path = DEFAULT_EXPERIMENT_OUTPUT_DIR
    gpu_trace: bool = False
    gpu_trace_interval_sec: float = 1.0
    gpu_trace_output_path: Path | None = None
    prompt_template: str = DEFAULT_BIOGRAPHY_PROMPT_TEMPLATE
    response_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    selfcheck_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    selfcheck_backend: str = "huggingface"
    max_samples: int = 20
    sample_batch_size: int | None = None
    max_new_tokens: int = 160
    sample_temperature: float = 1.0
    base_seed: int = 28
    device_preference: str = "auto"
    spacy_model: str = "en_core_web_sm"
    huggingface_token: str | None = None
    api_key: str | None = None
    prompt_template_override: str | None = None
    quiet: bool = False
    overwrite_generation: bool = False
    overwrite_analysis: bool = False
    saturation_tail_size: int = 3
    saturation_abs_tol: float = 0.02
    saturation_rel_tol: float = 0.10
    sample_control_mode: str = SAMPLE_CONTROL_OFF
    convergence_window_size: int = 3
    convergence_delta: float = 0.02

    def resolved_output_dir(self, project_root: Path) -> Path:
        if self.output_dir.is_absolute():
            return self.output_dir
        return project_root / self.output_dir

    def resolved_gpu_trace_output_path(self, project_root: Path) -> Path:
        if self.gpu_trace_output_path is not None:
            if self.gpu_trace_output_path.is_absolute():
                return self.gpu_trace_output_path
            return project_root / self.gpu_trace_output_path
        return self.resolved_output_dir(project_root) / "gpu_trace.jsonl"

    def generation_config_for_row(self, row_index: int) -> GenerationConfig:
        return GenerationConfig(
            response_model=self.response_model,
            max_new_tokens=self.max_new_tokens,
            num_samples=self.max_samples,
            sample_batch_size=self.sample_batch_size,
            sample_temperature=self.sample_temperature,
            seed=self.base_seed + row_index,
            use_chat_template=True,
        )

    def uses_dynamic_sample_control(self) -> bool:
        return self.sample_control_mode != SAMPLE_CONTROL_OFF

    def effective_sample_limit(self) -> int:
        if self.sample_control_mode == SAMPLE_CONTROL_PROFILE:
            return DYNAMIC_SAMPLE_LIMIT
        if self.sample_control_mode == SAMPLE_CONTROL_ACTUAL_SERVING:
            return min(self.max_samples, DYNAMIC_SAMPLE_LIMIT)
        return self.max_samples

    def selfcheck_config(self) -> SelfCheckConfig:
        return SelfCheckConfig(
            backend=self.selfcheck_backend,
            model=self.selfcheck_model,
            api_key=self.api_key,
            huggingface_token=self.huggingface_token,
            prompt_template=self.prompt_template_override,
            verbose=not self.quiet,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        if data.get("gpu_trace_output_path") is not None:
            data["gpu_trace_output_path"] = str(self.gpu_trace_output_path)
        data["huggingface_token"] = "***" if data.get("huggingface_token") else None
        data["api_key"] = "***" if data.get("api_key") else None
        return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the dataset-wide Mistral generation/self-check experiment and estimate "
            "sample-count saturation points from hallucination score curves."
        )
    )
    parser.add_argument("--dataset-name", default="potsawee/wiki_bio_gpt3_hallucination")
    parser.add_argument("--dataset-split", default="evaluation")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_EXPERIMENT_OUTPUT_DIR,
        help="Directory where generation caches, analysis records, and summaries are written.",
    )
    parser.add_argument(
        "--gpu-trace",
        action="store_true",
        help="Sample GPU telemetry while the experiment runs and save it as JSONL.",
    )
    parser.add_argument(
        "--gpu-trace-interval-sec",
        type=float,
        default=1.0,
        help="Polling interval in seconds for GPU telemetry sampling.",
    )
    parser.add_argument(
        "--gpu-trace-output",
        type=Path,
        default=None,
        help="Optional explicit path for the GPU trace JSONL file.",
    )
    parser.add_argument(
        "--prompt-template",
        default=DEFAULT_BIOGRAPHY_PROMPT_TEMPLATE,
        help="Prompt template used to generate each biography. Must include '{subject}'.",
    )
    parser.add_argument(
        "--response-model",
        default="mistralai/Mistral-7B-Instruct-v0.2",
        help="Generator model. Default is Mistral 7B Instruct.",
    )
    parser.add_argument(
        "--selfcheck-model",
        default="mistralai/Mistral-7B-Instruct-v0.2",
        help="Hallucination detector model. Default is the same Mistral 7B Instruct model.",
    )
    parser.add_argument(
        "--selfcheck-backend",
        choices=["huggingface", "openai", "groq"],
        default="huggingface",
    )
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument(
        "--sample-batch-size",
        type=int,
        default=None,
        help="Batch size used when generating stochastic samples. Defaults to max-samples.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--sample-temperature", type=float, default=1.0)
    parser.add_argument("--base-seed", type=int, default=28)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for both the generation and self-check models.",
    )
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument(
        "--huggingface-token",
        default=os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN"),
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--selfcheck-prompt-template", default=None)
    parser.add_argument("--overwrite-generation", action="store_true")
    parser.add_argument("--overwrite-analysis", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--saturation-tail-size", type=int, default=3)
    parser.add_argument("--saturation-abs-tol", type=float, default=0.02)
    parser.add_argument("--saturation-rel-tol", type=float, default=0.10)
    parser.add_argument(
        "--sample-control-mode",
        choices=["off", "actual-serving", "profile"],
        default="off",
        help=(
            "Dynamic sample-control mode. 'actual-serving' stops early when the recent "
            "prefix scores converge; 'profile' always generates 20 samples and records "
            "per-sample timestamps and scores."
        ),
    )
    parser.add_argument(
        "--convergence-window-size",
        type=int,
        default=3,
        help="N: number of recent prefix hallucination scores used for convergence.",
    )
    parser.add_argument(
        "--convergence-delta",
        type=float,
        default=0.02,
        help="Delta: max-min range allowed inside the recent score window.",
    )
    return parser


def build_config(args: argparse.Namespace) -> DatasetExperimentConfig:
    sample_control_mode = args.sample_control_mode.replace("-", "_")
    if args.convergence_window_size < 1:
        raise ValueError("--convergence-window-size must be at least 1.")
    if args.convergence_delta < 0:
        raise ValueError("--convergence-delta must be non-negative.")

    return DatasetExperimentConfig(
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
        start_index=args.start_index,
        limit=args.limit,
        output_dir=args.output_dir,
        gpu_trace=args.gpu_trace,
        gpu_trace_interval_sec=args.gpu_trace_interval_sec,
        gpu_trace_output_path=args.gpu_trace_output,
        prompt_template=args.prompt_template,
        response_model=args.response_model,
        selfcheck_model=args.selfcheck_model,
        selfcheck_backend=args.selfcheck_backend,
        max_samples=args.max_samples,
        sample_batch_size=args.sample_batch_size,
        max_new_tokens=args.max_new_tokens,
        sample_temperature=args.sample_temperature,
        base_seed=args.base_seed,
        device_preference=args.device,
        spacy_model=args.spacy_model,
        huggingface_token=args.huggingface_token,
        api_key=args.api_key,
        prompt_template_override=args.selfcheck_prompt_template,
        quiet=args.quiet,
        overwrite_generation=args.overwrite_generation,
        overwrite_analysis=args.overwrite_analysis or args.overwrite_generation,
        saturation_tail_size=args.saturation_tail_size,
        saturation_abs_tol=args.saturation_abs_tol,
        saturation_rel_tol=args.saturation_rel_tol,
        sample_control_mode=sample_control_mode,
        convergence_window_size=args.convergence_window_size,
        convergence_delta=args.convergence_delta,
    )


def _slug(record: DatasetPromptRecord) -> str:
    return f"{record.row_index:04d}_{record.wiki_bio_test_idx}"


def _generation_path(output_dir: Path, record: DatasetPromptRecord) -> Path:
    return output_dir / "generation_records" / f"{_slug(record)}.json"


def _analysis_path(output_dir: Path, record: DatasetPromptRecord) -> Path:
    return output_dir / "analysis_records" / f"{_slug(record)}.json"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _generation_cache_matches(
    payload: dict[str, Any],
    record: DatasetPromptRecord,
    config: DatasetExperimentConfig,
) -> bool:
    generation_config = payload.get("generation_config", {})
    return (
        payload.get("prompt") == record.prompt
        and generation_config.get("response_model") == config.response_model
        and int(generation_config.get("num_samples", -1)) == config.max_samples
        and int(generation_config.get("max_new_tokens", -1)) == config.max_new_tokens
        and float(generation_config.get("sample_temperature", -1.0)) == config.sample_temperature
        and int(generation_config.get("seed", -1)) == config.base_seed + record.row_index
    )


def _analysis_cache_matches(payload: dict[str, Any], config: DatasetExperimentConfig) -> bool:
    if payload.get("selfcheck_backend") != config.selfcheck_backend:
        return False
    if payload.get("selfcheck_model") != config.selfcheck_model:
        return False

    sample_control = payload.get("sample_control") or {"mode": SAMPLE_CONTROL_OFF}
    payload_mode = sample_control.get("mode", SAMPLE_CONTROL_OFF)
    if payload_mode != config.sample_control_mode:
        return False

    curve_len = len(payload.get("document_prefix_scores", []))
    if config.sample_control_mode == SAMPLE_CONTROL_OFF:
        return curve_len == config.max_samples

    if int(sample_control.get("max_samples", -1)) != config.effective_sample_limit():
        return False
    if int(sample_control.get("convergence_window_size", -1)) != config.convergence_window_size:
        return False
    if float(sample_control.get("convergence_delta", -1.0)) != config.convergence_delta:
        return False
    if config.sample_control_mode == SAMPLE_CONTROL_PROFILE:
        return curve_len == DYNAMIC_SAMPLE_LIMIT
    return 1 <= curve_len <= config.effective_sample_limit()


def _can_reuse_generation_model_for_selfcheck(config: DatasetExperimentConfig) -> bool:
    return (
        config.selfcheck_backend == "huggingface"
        and config.response_model == config.selfcheck_model
    )


def _annotation_total(annotation_counts: dict[str, int]) -> int:
    return int(sum(annotation_counts.values()))


def configure_logger(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("selfcheckgpt.dataset_experiment")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    desired_paths = {
        output_dir / "experiment.log",
        Path("<stdout>"),
    }
    existing_paths = {
        Path(getattr(handler, "baseFilename"))
        for handler in logger.handlers
        if hasattr(handler, "baseFilename")
    }
    has_stdout = any(
        isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) is sys.stdout
        for handler in logger.handlers
    )

    if not has_stdout:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    file_path = output_dir / "experiment.log"
    if file_path not in existing_paths:
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def run_generation_stage(
    records: list[DatasetPromptRecord],
    config: DatasetExperimentConfig,
    output_dir: Path,
    gpu_tracer=None,
    preloaded_generator=None,
    preloaded_generation_runtime: dict[str, Any] | None = None,
) -> list[Path]:
    from selfcheckgpt.hallucination_pipeline.evaluation import maybe_login_to_huggingface
    from selfcheckgpt.hallucination_pipeline.generation import (
        generate_response_and_samples,
        load_text_generator,
        unload_generator,
    )

    manage_generator_lifecycle = preloaded_generator is None
    if preloaded_generator is None:
        maybe_login_to_huggingface(config.huggingface_token)
        generator, generation_runtime = load_text_generator(
            config.response_model,
            device_preference=config.device_preference,
        )
    else:
        generator = preloaded_generator
        generation_runtime = preloaded_generation_runtime or {}
    logger = logging.getLogger("selfcheckgpt.dataset_experiment")
    logger.info(
        "Generation runtime | requested_device=%s resolved_device=%s model_device=%s cuda_available=%s cuda_device_count=%s cuda_device_name=%s",
        generation_runtime["requested_device_preference"],
        generation_runtime["resolved_device"],
        generation_runtime["generation_model_device"],
        generation_runtime["torch_cuda_available"],
        generation_runtime["cuda_device_count"],
        generation_runtime.get("cuda_device_name"),
    )
    written_paths: list[Path] = []
    iterator = tqdm(
        records,
        desc="Generation",
        disable=config.quiet,
    )

    try:
        for record in iterator:
            output_path = _generation_path(output_dir, record)
            if output_path.exists() and not config.overwrite_generation:
                existing_payload = _read_json(output_path)
                if _generation_cache_matches(existing_payload, record, config):
                    logger.info(
                        "Generation cache hit | row=%s wiki_bio_test_idx=%s subject=%s",
                        record.row_index,
                        record.wiki_bio_test_idx,
                        record.subject,
                    )
                    written_paths.append(output_path)
                    continue

            generation_config = config.generation_config_for_row(record.row_index)
            if gpu_tracer is not None:
                gpu_tracer.set_phase(
                    "generation",
                    row_index=record.row_index,
                    wiki_bio_test_idx=record.wiki_bio_test_idx,
                    subject=record.subject,
                    sample_batch_size=generation_config.resolved_sample_batch_size(),
                )
                gpu_tracer.mark_event(
                    "generation_started",
                    row_index=record.row_index,
                    wiki_bio_test_idx=record.wiki_bio_test_idx,
                )
            logger.info(
                "Generation started | row=%s wiki_bio_test_idx=%s subject=%s seed=%s max_samples=%s sample_batch_size=%s sample_batch_count=%s max_new_tokens=%s",
                record.row_index,
                record.wiki_bio_test_idx,
                record.subject,
                generation_config.seed,
                generation_config.num_samples,
                generation_config.resolved_sample_batch_size(),
                generation_config.resolved_sample_batch_count(),
                generation_config.max_new_tokens,
            )
            started_at = time.perf_counter()
            response, samples = generate_response_and_samples(
                generator=generator,
                prompt=record.prompt,
                config=generation_config,
            )
            elapsed = time.perf_counter() - started_at
            logger.info(
                "Generation finished | row=%s response_chars=%s sample_count=%s elapsed_sec=%.2f",
                record.row_index,
                len(response),
                len(samples),
                elapsed,
            )
            if gpu_tracer is not None:
                gpu_tracer.mark_event(
                    "generation_finished",
                    row_index=record.row_index,
                    wiki_bio_test_idx=record.wiki_bio_test_idx,
                    response_chars=len(response),
                    sample_count=len(samples),
                    elapsed_sec=round(elapsed, 2),
                )
            payload = {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "row_index": record.row_index,
                "wiki_bio_test_idx": record.wiki_bio_test_idx,
                "subject": record.subject,
                "prompt": record.prompt,
                "wiki_bio_text": record.wiki_bio_text,
                "original_generated_text": record.original_generated_text,
                "original_sample_count": record.original_sample_count,
                "annotation_counts": record.annotation_counts,
                "response": response,
                "samples": samples,
                "generation_config": {
                    "response_model": generation_config.response_model,
                    "max_new_tokens": generation_config.max_new_tokens,
                    "num_samples": generation_config.num_samples,
                    "sample_batch_size": generation_config.resolved_sample_batch_size(),
                    "sample_temperature": generation_config.sample_temperature,
                    "seed": generation_config.seed,
                    "use_chat_template": generation_config.use_chat_template,
                },
                "generation_runtime": {
                    **generation_runtime,
                    "sample_batch_size": generation_config.resolved_sample_batch_size(),
                    "sample_batch_count": generation_config.resolved_sample_batch_count(),
                },
            }
            _write_json(output_path, payload)
            written_paths.append(output_path)
    finally:
        if manage_generator_lifecycle:
            generator = unload_generator(generator)

    return written_paths


def _split_sentences_with_nlp(text: str, nlp) -> list[str]:
    return [sent.text.strip() for sent in nlp(text).sents if sent.text.strip()]


def _build_analysis_payload(
    generation_payload: dict[str, Any],
    score_matrix: list[list[float]],
    sentences: list[str],
    config: DatasetExperimentConfig,
    selfcheck_device: str,
    selfcheck_runtime: dict[str, Any],
) -> dict[str, Any]:
    sentence_curves, document_curve = compute_prefix_score_curves(score_matrix)
    document_curve_array = np.asarray(document_curve, dtype=float)
    deltas = np.diff(document_curve_array, prepend=document_curve_array[:1]).astype(float).tolist()
    if deltas:
        deltas[0] = float(document_curve_array[0])

    stability = find_stability_band_saturation_point(
        document_curve,
        tail_size=config.saturation_tail_size,
        abs_tol=config.saturation_abs_tol,
        rel_tol=config.saturation_rel_tol,
    )
    kneedle = find_kneedle_saturation_point(document_curve)

    payload = {
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "row_index": generation_payload["row_index"],
        "wiki_bio_test_idx": generation_payload["wiki_bio_test_idx"],
        "subject": generation_payload["subject"],
        "prompt": generation_payload["prompt"],
        "response": generation_payload["response"],
        "samples": generation_payload["samples"],
        "sentences": sentences,
        "num_sentences": len(sentences),
        "annotation_counts": generation_payload.get("annotation_counts", {}),
        "annotation_total": _annotation_total(generation_payload.get("annotation_counts", {})),
        "score_matrix": score_matrix,
        "sentence_prefix_scores": sentence_curves,
        "document_prefix_scores": [
            {"sample_count": sample_count, "hallucination_score": float(score)}
            for sample_count, score in enumerate(document_curve, start=1)
        ],
        "document_prefix_deltas": [
            {"sample_count": sample_count, "delta": float(delta)}
            for sample_count, delta in enumerate(deltas, start=1)
        ],
        "stability_band_saturation": stability,
        "kneedle_saturation": kneedle,
        "selfcheck_backend": config.selfcheck_backend,
        "selfcheck_model": config.selfcheck_model,
        "selfcheck_device": selfcheck_device,
        "selfcheck_runtime": selfcheck_runtime,
    }
    if generation_payload.get("sample_control") is not None:
        payload["sample_control"] = generation_payload["sample_control"]
    if generation_payload.get("sample_trace") is not None:
        payload["sample_trace"] = generation_payload["sample_trace"]
    return payload


def run_analysis_stage(
    records: list[DatasetPromptRecord],
    config: DatasetExperimentConfig,
    output_dir: Path,
    gpu_tracer=None,
    shared_generator=None,
) -> list[Path]:
    import spacy
    import torch

    from selfcheckgpt.hallucination_pipeline.bootstrap import ensure_spacy_model
    from selfcheckgpt.hallucination_pipeline.evaluation import (
        build_selfcheck_model,
        maybe_login_to_huggingface,
    )
    from selfcheckgpt.hallucination_pipeline.runtime import resolve_device, snapshot_torch_runtime

    ensure_spacy_model(config.spacy_model)
    maybe_login_to_huggingface(config.huggingface_token)

    nlp = spacy.load(config.spacy_model)
    device = resolve_device(config.device_preference)
    selfcheck_runtime = snapshot_torch_runtime(device)
    reuse_generation_model = shared_generator is not None and _can_reuse_generation_model_for_selfcheck(config)
    scorer = build_selfcheck_model(
        config.selfcheck_config(),
        device,
        preloaded_tokenizer=shared_generator.tokenizer if reuse_generation_model else None,
        preloaded_model=shared_generator.model if reuse_generation_model else None,
    )
    selfcheck_runtime["reused_generation_model"] = reuse_generation_model
    logger = logging.getLogger("selfcheckgpt.dataset_experiment")
    logger.info(
        "Self-check runtime | resolved_device=%s cuda_available=%s cuda_device_count=%s cuda_device_name=%s reused_generation_model=%s",
        selfcheck_runtime["resolved_device"],
        selfcheck_runtime["torch_cuda_available"],
        selfcheck_runtime["cuda_device_count"],
        selfcheck_runtime.get("cuda_device_name"),
        selfcheck_runtime["reused_generation_model"],
    )
    written_paths: list[Path] = []
    iterator = tqdm(
        records,
        desc="Self-check analysis",
        disable=config.quiet,
    )

    try:
        for record in iterator:
            generation_path = _generation_path(output_dir, record)
            analysis_path = _analysis_path(output_dir, record)
            if analysis_path.exists() and not config.overwrite_analysis:
                existing_payload = _read_json(analysis_path)
                if _analysis_cache_matches(existing_payload, config):
                    logger.info(
                        "Analysis cache hit | row=%s wiki_bio_test_idx=%s subject=%s",
                        record.row_index,
                        record.wiki_bio_test_idx,
                        record.subject,
                    )
                    written_paths.append(analysis_path)
                    continue

            generation_payload = _read_json(generation_path)
            sentences = _split_sentences_with_nlp(generation_payload["response"], nlp)
            if gpu_tracer is not None:
                gpu_tracer.set_phase(
                    "analysis",
                    row_index=record.row_index,
                    wiki_bio_test_idx=record.wiki_bio_test_idx,
                    subject=record.subject,
                    sentence_count=len(sentences),
                    sample_count=len(generation_payload["samples"]),
                )
                gpu_tracer.mark_event(
                    "analysis_started",
                    row_index=record.row_index,
                    wiki_bio_test_idx=record.wiki_bio_test_idx,
                    sentence_count=len(sentences),
                    sample_count=len(generation_payload["samples"]),
                )
            logger.info(
                "Analysis started | row=%s wiki_bio_test_idx=%s subject=%s sentences=%s samples=%s device=%s",
                record.row_index,
                record.wiki_bio_test_idx,
                record.subject,
                len(sentences),
                len(generation_payload["samples"]),
                device,
            )
            started_at = time.perf_counter()
            score_matrix = scorer.predict_score_matrix(
                sentences=sentences,
                sampled_passages=generation_payload["samples"],
                verbose=not config.quiet,
            ).astype(float).tolist()
            elapsed = time.perf_counter() - started_at
            payload = _build_analysis_payload(
                generation_payload=generation_payload,
                score_matrix=score_matrix,
                sentences=sentences,
                config=config,
                selfcheck_device=str(device),
                selfcheck_runtime=selfcheck_runtime,
            )
            _write_json(analysis_path, payload)
            logger.info(
                "Analysis finished | row=%s matrix_shape=%sx%s elapsed_sec=%.2f stability_k=%s kneedle_k=%s",
                record.row_index,
                len(score_matrix),
                len(score_matrix[0]) if score_matrix else 0,
                elapsed,
                payload["stability_band_saturation"]["sample_count"],
                payload["kneedle_saturation"]["sample_count"],
            )
            if gpu_tracer is not None:
                gpu_tracer.mark_event(
                    "analysis_finished",
                    row_index=record.row_index,
                    wiki_bio_test_idx=record.wiki_bio_test_idx,
                    matrix_rows=len(score_matrix),
                    matrix_cols=len(score_matrix[0]) if score_matrix else 0,
                    elapsed_sec=round(elapsed, 2),
                )
            written_paths.append(analysis_path)
    finally:
        del scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return written_paths


def run_dynamic_sampling_stage(
    records: list[DatasetPromptRecord],
    config: DatasetExperimentConfig,
    output_dir: Path,
    gpu_tracer=None,
    preloaded_generator=None,
    preloaded_generation_runtime: dict[str, Any] | None = None,
) -> list[Path]:
    import spacy
    import torch

    from selfcheckgpt.hallucination_pipeline.bootstrap import ensure_spacy_model
    from selfcheckgpt.hallucination_pipeline.evaluation import (
        build_selfcheck_model,
        maybe_login_to_huggingface,
    )
    from selfcheckgpt.hallucination_pipeline.generation import (
        format_generation_prompt,
        generate_response_from_formatted_prompt,
        generate_sample_from_formatted_prompt,
        load_text_generator,
        seed_text_generation,
        unload_generator,
    )
    from selfcheckgpt.hallucination_pipeline.runtime import resolve_device, snapshot_torch_runtime

    if not config.uses_dynamic_sample_control():
        raise ValueError("Dynamic sampling stage requires a non-off sample_control_mode.")

    ensure_spacy_model(config.spacy_model)
    maybe_login_to_huggingface(config.huggingface_token)

    manage_generator_lifecycle = preloaded_generator is None
    if preloaded_generator is None:
        generator, generation_runtime = load_text_generator(
            config.response_model,
            device_preference=config.device_preference,
        )
    else:
        generator = preloaded_generator
        generation_runtime = preloaded_generation_runtime or {}

    device = resolve_device(config.device_preference)
    selfcheck_runtime = snapshot_torch_runtime(device)
    reuse_generation_model = _can_reuse_generation_model_for_selfcheck(config)
    scorer = build_selfcheck_model(
        config.selfcheck_config(),
        device,
        preloaded_tokenizer=generator.tokenizer if reuse_generation_model else None,
        preloaded_model=generator.model if reuse_generation_model else None,
    )
    selfcheck_runtime["reused_generation_model"] = reuse_generation_model

    nlp = spacy.load(config.spacy_model)
    logger = logging.getLogger("selfcheckgpt.dataset_experiment")
    logger.info(
        "Dynamic sample control | mode=%s max_samples=%s requested_max_samples=%s window_size=%s delta=%s",
        config.sample_control_mode,
        config.effective_sample_limit(),
        config.max_samples,
        config.convergence_window_size,
        config.convergence_delta,
    )
    logger.info(
        "Dynamic generation runtime | requested_device=%s resolved_device=%s model_device=%s cuda_available=%s cuda_device_count=%s cuda_device_name=%s",
        generation_runtime["requested_device_preference"],
        generation_runtime["resolved_device"],
        generation_runtime["generation_model_device"],
        generation_runtime["torch_cuda_available"],
        generation_runtime["cuda_device_count"],
        generation_runtime.get("cuda_device_name"),
    )
    logger.info(
        "Dynamic self-check runtime | resolved_device=%s cuda_available=%s cuda_device_count=%s cuda_device_name=%s reused_generation_model=%s",
        selfcheck_runtime["resolved_device"],
        selfcheck_runtime["torch_cuda_available"],
        selfcheck_runtime["cuda_device_count"],
        selfcheck_runtime.get("cuda_device_name"),
        selfcheck_runtime["reused_generation_model"],
    )

    written_paths: list[Path] = []
    iterator = tqdm(
        records,
        desc=f"Dynamic sampling ({config.sample_control_mode})",
        disable=config.quiet,
    )

    try:
        for record in iterator:
            analysis_path = _analysis_path(output_dir, record)
            generation_path = _generation_path(output_dir, record)
            if analysis_path.exists() and not config.overwrite_analysis:
                existing_payload = _read_json(analysis_path)
                if _analysis_cache_matches(existing_payload, config):
                    logger.info(
                        "Dynamic analysis cache hit | row=%s wiki_bio_test_idx=%s subject=%s",
                        record.row_index,
                        record.wiki_bio_test_idx,
                        record.subject,
                    )
                    written_paths.append(analysis_path)
                    continue

            generation_config = config.generation_config_for_row(record.row_index)
            max_samples = config.effective_sample_limit()
            if gpu_tracer is not None:
                gpu_tracer.set_phase(
                    "dynamic_sampling",
                    row_index=record.row_index,
                    wiki_bio_test_idx=record.wiki_bio_test_idx,
                    subject=record.subject,
                    sample_control_mode=config.sample_control_mode,
                    max_samples=max_samples,
                )
                gpu_tracer.mark_event(
                    "dynamic_sampling_started",
                    row_index=record.row_index,
                    wiki_bio_test_idx=record.wiki_bio_test_idx,
                )

            logger.info(
                "Dynamic sampling started | row=%s wiki_bio_test_idx=%s subject=%s seed=%s mode=%s max_samples=%s window_size=%s delta=%s",
                record.row_index,
                record.wiki_bio_test_idx,
                record.subject,
                generation_config.seed,
                config.sample_control_mode,
                max_samples,
                config.convergence_window_size,
                config.convergence_delta,
            )

            seed_text_generation(generation_config.seed)
            formatted_prompt = format_generation_prompt(
                generator=generator,
                prompt=record.prompt,
                use_chat_template=generation_config.use_chat_template,
            )

            response_started_at = datetime.now(timezone.utc)
            response_started_perf = time.perf_counter()
            response = generate_response_from_formatted_prompt(
                generator=generator,
                formatted_prompt=formatted_prompt,
                max_new_tokens=generation_config.max_new_tokens,
            )
            response_finished_at = datetime.now(timezone.utc)
            response_elapsed = time.perf_counter() - response_started_perf
            sentences = _split_sentences_with_nlp(response, nlp)

            samples: list[str] = []
            score_columns: list[np.ndarray] = []
            sample_doc_scores: list[float] = []
            prefix_scores: list[float] = []
            sample_trace: list[dict[str, Any]] = []
            convergence_info: dict[str, Any] = {
                "converged": False,
                "sample_count": 0,
                "window_size": config.convergence_window_size,
                "delta": config.convergence_delta,
                "window_min": float("nan"),
                "window_max": float("nan"),
                "window_range": float("nan"),
            }
            stopping_reason = "max_samples"

            for sample_index in range(1, max_samples + 1):
                sample_started_at = datetime.now(timezone.utc)
                sample_started_perf = time.perf_counter()
                sample = generate_sample_from_formatted_prompt(
                    generator=generator,
                    formatted_prompt=formatted_prompt,
                    max_new_tokens=generation_config.max_new_tokens,
                    sample_temperature=generation_config.sample_temperature,
                )
                sample_finished_at = datetime.now(timezone.utc)
                sample_elapsed = time.perf_counter() - sample_started_perf

                score_started_at = datetime.now(timezone.utc)
                score_started_perf = time.perf_counter()
                score_matrix_one = scorer.predict_score_matrix(
                    sentences=sentences,
                    sampled_passages=[sample],
                    verbose=False,
                ).astype(float)
                score_finished_at = datetime.now(timezone.utc)
                score_elapsed = time.perf_counter() - score_started_perf

                score_column = score_matrix_one[:, 0] if score_matrix_one.ndim == 2 else score_matrix_one
                sample_hallucination_score = (
                    float(np.mean(score_column)) if score_column.size else float("nan")
                )
                samples.append(sample)
                score_columns.append(np.asarray(score_column, dtype=float))
                sample_doc_scores.append(sample_hallucination_score)
                prefix_hallucination_score = float(np.mean(sample_doc_scores))
                prefix_scores.append(prefix_hallucination_score)

                convergence_info = check_recent_score_convergence(
                    prefix_scores,
                    window_size=config.convergence_window_size,
                    delta=config.convergence_delta,
                )
                trace_row = {
                    "sample_count": sample_index,
                    "sample_generation_started_at": sample_started_at.isoformat(),
                    "sample_generation_finished_at": sample_finished_at.isoformat(),
                    "sample_generation_elapsed_sec": round(sample_elapsed, 6),
                    "selfcheck_started_at": score_started_at.isoformat(),
                    "selfcheck_finished_at": score_finished_at.isoformat(),
                    "selfcheck_elapsed_sec": round(score_elapsed, 6),
                    "sample_hallucination_score": sample_hallucination_score,
                    "prefix_hallucination_score": prefix_hallucination_score,
                    "window_score_range": convergence_info["window_range"],
                    "converged": bool(convergence_info["converged"]),
                }
                sample_trace.append(trace_row)

                logger.info(
                    "Dynamic sample scored | row=%s sample=%s sample_score=%.6f prefix_score=%.6f window_range=%s converged=%s gen_sec=%.2f score_sec=%.2f",
                    record.row_index,
                    sample_index,
                    sample_hallucination_score,
                    prefix_hallucination_score,
                    convergence_info["window_range"],
                    convergence_info["converged"],
                    sample_elapsed,
                    score_elapsed,
                )
                if gpu_tracer is not None:
                    gpu_tracer.mark_event(
                        "dynamic_sample_scored",
                        row_index=record.row_index,
                        wiki_bio_test_idx=record.wiki_bio_test_idx,
                        sample_count=sample_index,
                        sample_hallucination_score=sample_hallucination_score,
                        prefix_hallucination_score=prefix_hallucination_score,
                        converged=bool(convergence_info["converged"]),
                    )

                if (
                    config.sample_control_mode == SAMPLE_CONTROL_ACTUAL_SERVING
                    and convergence_info["converged"]
                ):
                    stopping_reason = "converged"
                    logger.info(
                        "Dynamic sampling converged | row=%s sample=%s window_range=%s delta=%s",
                        record.row_index,
                        sample_index,
                        convergence_info["window_range"],
                        config.convergence_delta,
                    )
                    break

            score_matrix = (
                np.stack(score_columns, axis=1).astype(float).tolist()
                if score_columns
                else []
            )
            sample_control = {
                "mode": config.sample_control_mode,
                "stopping_reason": stopping_reason,
                "converged": bool(convergence_info["converged"]),
                "stopped_due_to_convergence": stopping_reason == "converged",
                "stopped_at_sample_count": len(samples),
                "max_samples": max_samples,
                "requested_max_samples": config.max_samples,
                "convergence_window_size": config.convergence_window_size,
                "convergence_delta": config.convergence_delta,
                "final_convergence_check": convergence_info,
            }
            generation_payload = {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "row_index": record.row_index,
                "wiki_bio_test_idx": record.wiki_bio_test_idx,
                "subject": record.subject,
                "prompt": record.prompt,
                "wiki_bio_text": record.wiki_bio_text,
                "original_generated_text": record.original_generated_text,
                "original_sample_count": record.original_sample_count,
                "annotation_counts": record.annotation_counts,
                "response": response,
                "samples": samples,
                "sample_control": sample_control,
                "sample_trace": sample_trace,
                "generation_config": {
                    "response_model": generation_config.response_model,
                    "max_new_tokens": generation_config.max_new_tokens,
                    "num_samples": len(samples),
                    "requested_max_samples": config.max_samples,
                    "effective_max_samples": max_samples,
                    "sample_batch_size": 1,
                    "sample_temperature": generation_config.sample_temperature,
                    "seed": generation_config.seed,
                    "use_chat_template": generation_config.use_chat_template,
                },
                "generation_runtime": {
                    **generation_runtime,
                    "response_started_at": response_started_at.isoformat(),
                    "response_finished_at": response_finished_at.isoformat(),
                    "response_elapsed_sec": round(response_elapsed, 6),
                    "sample_batch_size": 1,
                    "sample_batch_count": len(samples),
                },
            }
            _write_json(generation_path, generation_payload)

            analysis_payload = _build_analysis_payload(
                generation_payload=generation_payload,
                score_matrix=score_matrix,
                sentences=sentences,
                config=config,
                selfcheck_device=str(device),
                selfcheck_runtime=selfcheck_runtime,
            )
            _write_json(analysis_path, analysis_payload)
            logger.info(
                "Dynamic sampling finished | row=%s samples=%s stopping_reason=%s final_score=%.6f",
                record.row_index,
                len(samples),
                stopping_reason,
                prefix_scores[-1] if prefix_scores else float("nan"),
            )
            if gpu_tracer is not None:
                gpu_tracer.mark_event(
                    "dynamic_sampling_finished",
                    row_index=record.row_index,
                    wiki_bio_test_idx=record.wiki_bio_test_idx,
                    sample_count=len(samples),
                    stopping_reason=stopping_reason,
                )
            written_paths.append(analysis_path)
    finally:
        del scorer
        if manage_generator_lifecycle:
            generator = unload_generator(generator)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return written_paths


def write_experiment_summaries(
    records: list[DatasetPromptRecord],
    config: DatasetExperimentConfig,
    output_dir: Path,
    gpu_trace_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    curve_rows: list[dict[str, Any]] = []
    saturation_rows: list[dict[str, Any]] = []
    sample_trace_rows: list[dict[str, Any]] = []

    for record in records:
        analysis = _read_json(_analysis_path(output_dir, record))
        sample_control = analysis.get("sample_control") or {"mode": SAMPLE_CONTROL_OFF}
        for curve_point, delta_point in zip(
            analysis["document_prefix_scores"],
            analysis["document_prefix_deltas"],
        ):
            curve_rows.append(
                {
                    "row_index": analysis["row_index"],
                    "wiki_bio_test_idx": analysis["wiki_bio_test_idx"],
                    "subject": analysis["subject"],
                    "sample_count": curve_point["sample_count"],
                    "hallucination_score": curve_point["hallucination_score"],
                    "delta": delta_point["delta"],
                    "num_sentences": analysis["num_sentences"],
                }
            )

        stability = analysis["stability_band_saturation"]
        kneedle = analysis["kneedle_saturation"]
        final_score = analysis["document_prefix_scores"][-1]["hallucination_score"]
        saturation_rows.append(
            {
                "row_index": analysis["row_index"],
                "wiki_bio_test_idx": analysis["wiki_bio_test_idx"],
                "subject": analysis["subject"],
                "num_sentences": analysis["num_sentences"],
                "sample_control_mode": sample_control.get("mode", SAMPLE_CONTROL_OFF),
                "stopping_reason": sample_control.get("stopping_reason"),
                "stopped_at_sample_count": sample_control.get("stopped_at_sample_count"),
                "final_hallucination_score": final_score,
                "stability_saturation_sample_count": stability["sample_count"],
                "stability_plateau_score": stability["plateau_score"],
                "stability_tolerance": stability["tolerance"],
                "stability_score_at_saturation": stability["score_at_saturation"],
                "curve_range": stability["curve_range"],
                "kneedle_sample_count": kneedle["sample_count"],
                "kneedle_distance": kneedle["distance"],
            }
        )
        for trace_row in analysis.get("sample_trace", []):
            sample_trace_rows.append(
                {
                    "row_index": analysis["row_index"],
                    "wiki_bio_test_idx": analysis["wiki_bio_test_idx"],
                    "subject": analysis["subject"],
                    "sample_control_mode": sample_control.get("mode", SAMPLE_CONTROL_OFF),
                    "stopping_reason": sample_control.get("stopping_reason"),
                    **trace_row,
                }
            )

    curves_csv = output_dir / "curves.csv"
    with curves_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "row_index",
                "wiki_bio_test_idx",
                "subject",
                "sample_count",
                "hallucination_score",
                "delta",
                "num_sentences",
            ],
        )
        writer.writeheader()
        writer.writerows(curve_rows)

    saturation_csv = output_dir / "saturation_points.csv"
    with saturation_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "row_index",
                "wiki_bio_test_idx",
                "subject",
                "num_sentences",
                "sample_control_mode",
                "stopping_reason",
                "stopped_at_sample_count",
                "final_hallucination_score",
                "stability_saturation_sample_count",
                "stability_plateau_score",
                "stability_tolerance",
                "stability_score_at_saturation",
                "curve_range",
                "kneedle_sample_count",
                "kneedle_distance",
            ],
        )
        writer.writeheader()
        writer.writerows(saturation_rows)

    sample_trace_csv: Path | None = None
    if sample_trace_rows:
        sample_trace_csv = output_dir / "sample_trace.csv"
        with sample_trace_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "row_index",
                    "wiki_bio_test_idx",
                    "subject",
                    "sample_control_mode",
                    "stopping_reason",
                    "sample_count",
                    "sample_generation_started_at",
                    "sample_generation_finished_at",
                    "sample_generation_elapsed_sec",
                    "selfcheck_started_at",
                    "selfcheck_finished_at",
                    "selfcheck_elapsed_sec",
                    "sample_hallucination_score",
                    "prefix_hallucination_score",
                    "window_score_range",
                    "converged",
                ],
            )
            writer.writeheader()
            writer.writerows(sample_trace_rows)

    stability_counts = [int(row["stability_saturation_sample_count"]) for row in saturation_rows]
    kneedle_counts = [int(row["kneedle_sample_count"]) for row in saturation_rows]
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "num_items": len(saturation_rows),
        "stability_saturation_distribution": dict(Counter(stability_counts)),
        "kneedle_saturation_distribution": dict(Counter(kneedle_counts)),
        "stability_saturation_stats": describe_sample_counts(stability_counts),
        "kneedle_saturation_stats": describe_sample_counts(kneedle_counts),
        "curves_csv": str(curves_csv),
        "saturation_points_csv": str(saturation_csv),
        "sample_trace_csv": str(sample_trace_csv) if sample_trace_csv is not None else None,
        "gpu_trace": gpu_trace_status,
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def write_metadata(
    records: list[DatasetPromptRecord],
    config: DatasetExperimentConfig,
    output_dir: Path,
    gpu_trace_status: dict[str, Any] | None = None,
) -> None:
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "num_records": len(records),
        "gpu_trace": gpu_trace_status,
        "records": [
            {
                "row_index": record.row_index,
                "wiki_bio_test_idx": record.wiki_bio_test_idx,
                "subject": record.subject,
                "prompt": record.prompt,
                "annotation_counts": record.annotation_counts,
            }
            for record in records
        ],
    }
    _write_json(output_dir / "metadata.json", payload)


def run_experiment(config: DatasetExperimentConfig, project_root: Path) -> dict[str, Any]:
    output_dir = config.resolved_output_dir(project_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(output_dir)
    from selfcheckgpt.hallucination_pipeline.evaluation import maybe_login_to_huggingface
    from selfcheckgpt.hallucination_pipeline.gpu_trace import GPUTraceSampler
    from selfcheckgpt.hallucination_pipeline.generation import load_text_generator, unload_generator

    logger.info("Experiment started | output_dir=%s", output_dir)
    logger.info(
        "Experiment config | dataset=%s split=%s start_index=%s limit=%s response_model=%s selfcheck_model=%s max_samples=%s effective_sample_limit=%s max_new_tokens=%s device_pref=%s sample_control_mode=%s convergence_window_size=%s convergence_delta=%s quiet=%s",
        config.dataset_name,
        config.dataset_split,
        config.start_index,
        config.limit,
        config.response_model,
        config.selfcheck_model,
        config.max_samples,
        config.effective_sample_limit(),
        config.max_new_tokens,
        config.device_preference,
        config.sample_control_mode,
        config.convergence_window_size,
        config.convergence_delta,
        config.quiet,
    )

    gpu_tracer = GPUTraceSampler(
        output_path=config.resolved_gpu_trace_output_path(project_root),
        interval_sec=config.gpu_trace_interval_sec,
        enabled=config.gpu_trace,
        logger=logger,
    )
    gpu_tracer.start()
    logger.info(
        "GPU trace | enabled=%s available=%s interval_sec=%.2f output_path=%s",
        config.gpu_trace,
        gpu_tracer.status()["available"],
        config.gpu_trace_interval_sec,
        gpu_tracer.status()["output_path"],
    )

    records = load_prompt_records(
        dataset_name=config.dataset_name,
        split=config.dataset_split,
        prompt_template=config.prompt_template,
        start_index=config.start_index,
        limit=config.limit,
    )
    logger.info("Loaded dataset records | count=%s", len(records))
    write_metadata(records, config, output_dir, gpu_trace_status=gpu_tracer.status())

    reuse_generation_model = _can_reuse_generation_model_for_selfcheck(config)
    shared_generator = None
    shared_generation_runtime: dict[str, Any] | None = None
    if reuse_generation_model:
        maybe_login_to_huggingface(config.huggingface_token)
        shared_generator, shared_generation_runtime = load_text_generator(
            config.response_model,
            device_preference=config.device_preference,
        )
        logger.info(
            "Generation/self-check model reuse enabled | model=%s device=%s",
            config.response_model,
            shared_generation_runtime["generation_model_device"],
        )

    summary: dict[str, Any] | None = None
    try:
        if config.uses_dynamic_sample_control():
            gpu_tracer.set_phase("dynamic_sampling_stage")
            run_dynamic_sampling_stage(
                records,
                config,
                output_dir,
                gpu_tracer=gpu_tracer,
                preloaded_generator=shared_generator,
                preloaded_generation_runtime=shared_generation_runtime,
            )
        else:
            gpu_tracer.set_phase("generation_stage")
            run_generation_stage(
                records,
                config,
                output_dir,
                gpu_tracer=gpu_tracer,
                preloaded_generator=shared_generator,
                preloaded_generation_runtime=shared_generation_runtime,
            )
            gpu_tracer.set_phase("analysis_stage")
            run_analysis_stage(
                records,
                config,
                output_dir,
                gpu_tracer=gpu_tracer,
                shared_generator=shared_generator,
            )
    finally:
        if shared_generator is not None:
            shared_generator = unload_generator(shared_generator)
        gpu_tracer.set_phase("finalizing")
        gpu_trace_status = gpu_tracer.stop()
        write_metadata(records, config, output_dir, gpu_trace_status=gpu_trace_status)

    summary = write_experiment_summaries(
        records,
        config,
        output_dir,
        gpu_trace_status=gpu_trace_status,
    )
    logger.info(
        "Experiment finished | num_items=%s stability_mean=%.2f kneedle_mean=%.2f gpu_trace_samples=%s",
        summary["num_items"],
        summary["stability_saturation_stats"]["mean"],
        summary["kneedle_saturation_stats"]["mean"],
        gpu_trace_status["sample_count"] if gpu_trace_status else 0,
    )
    return summary


def main(argv: Sequence[str] | None = None, project_root: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = build_config(args)
    root = project_root or Path.cwd()

    summary = run_experiment(config, root)
    output_dir = config.resolved_output_dir(root)
    print(f"Saved experiment outputs to: {output_dir}")
    if summary.get("gpu_trace"):
        print(
            "GPU trace: "
            f"available={summary['gpu_trace']['available']}, "
            f"samples={summary['gpu_trace']['sample_count']}, "
            f"path={summary['gpu_trace']['output_path']}"
        )
    print(
        "Stability saturation stats: "
        f"mean={summary['stability_saturation_stats']['mean']:.2f}, "
        f"median={summary['stability_saturation_stats']['median']:.2f}"
    )
    print(
        "Kneedle saturation stats: "
        f"mean={summary['kneedle_saturation_stats']['mean']:.2f}, "
        f"median={summary['kneedle_saturation_stats']['median']:.2f}"
    )
    if summary.get("sample_trace_csv"):
        print(f"Sample trace CSV: {summary['sample_trace_csv']}")
    return 0
