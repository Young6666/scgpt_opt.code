from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from selfcheckgpt.hallucination_pipeline.config import (
    DEFAULT_PROMPT,
    GenerationConfig,
    PipelineConfig,
    SelfCheckConfig,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the hallucination detection workflow from the old notebook as a CLI pipeline.",
    )
    parser.add_argument("--prompt", default=None, help="Prompt text to send to the generation model.")
    parser.add_argument("--prompt-file", type=Path, default=None, help="Read the prompt from a text file.")
    parser.add_argument(
        "--response-model",
        default="microsoft/phi-2",
        help="Model used to generate the main response and stochastic samples.",
    )
    parser.add_argument(
        "--selfcheck-backend",
        choices=["huggingface", "openai", "groq"],
        default="huggingface",
        help="Backend used for sentence-level hallucination scoring.",
    )
    parser.add_argument(
        "--selfcheck-model",
        default="mistralai/Mistral-7B-Instruct-v0.2",
        help="Model used by the hallucination checker.",
    )
    parser.add_argument(
        "--huggingface-token",
        default=os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN"),
        help="Optional Hugging Face token for gated/private model access.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional API key for the OpenAI or Groq self-check backend.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum number of generated tokens.")
    parser.add_argument("--num-samples", type=int, default=20, help="Number of sampled passages to generate.")
    parser.add_argument(
        "--sample-batch-size",
        type=int,
        default=None,
        help="Batch size used when generating stochastic samples. Defaults to num-samples.",
    )
    parser.add_argument(
        "--sample-temperature",
        type=float,
        default=1.0,
        help="Sampling temperature used for stochastic passages.",
    )
    parser.add_argument("--seed", type=int, default=28, help="Random seed used for generation.")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for both the generation and self-check models.",
    )
    parser.add_argument(
        "--spacy-model",
        default="en_core_web_sm",
        help="spaCy model used for sentence splitting.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/hallucination_detection_result.json"),
        help="Where to save the JSON result bundle.",
    )
    parser.add_argument(
        "--prompt-template",
        default=None,
        help="Optional override for the SelfCheck prompt template.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable the verbose progress bar during self-check scoring.",
    )
    parser.add_argument(
        "--gpu-trace",
        action="store_true",
        help="Sample GPU telemetry while the pipeline runs and save it as JSONL.",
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
    return parser


def _load_prompt(args: argparse.Namespace) -> str:
    if args.prompt and args.prompt_file:
        raise ValueError("Use either --prompt or --prompt-file, not both.")
    if args.prompt_file:
        return args.prompt_file.read_text(encoding="utf-8").strip()
    if args.prompt:
        return args.prompt.strip()
    return DEFAULT_PROMPT.strip()


def build_config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        prompt=_load_prompt(args),
        device_preference=args.device,
        output_path=args.output,
        gpu_trace=args.gpu_trace,
        gpu_trace_interval_sec=args.gpu_trace_interval_sec,
        gpu_trace_output_path=args.gpu_trace_output,
        spacy_model=args.spacy_model,
        generation=GenerationConfig(
            response_model=args.response_model,
            max_new_tokens=args.max_new_tokens,
            num_samples=args.num_samples,
            sample_batch_size=args.sample_batch_size,
            sample_temperature=args.sample_temperature,
            seed=args.seed,
        ),
        selfcheck=SelfCheckConfig(
            backend=args.selfcheck_backend,
            model=args.selfcheck_model,
            api_key=args.api_key,
            huggingface_token=args.huggingface_token,
            prompt_template=args.prompt_template,
            verbose=not args.quiet,
        ),
    )


def run_pipeline(config: PipelineConfig, project_root: Path) -> dict:
    from selfcheckgpt.hallucination_pipeline.bootstrap import ensure_spacy_model
    from selfcheckgpt.hallucination_pipeline.evaluation import (
        evaluate_hallucination,
        maybe_login_to_huggingface,
    )
    from selfcheckgpt.hallucination_pipeline.generation import (
        generate_response_and_samples,
        load_text_generator,
        unload_generator,
    )
    from selfcheckgpt.hallucination_pipeline.gpu_trace import GPUTraceSampler

    ensure_spacy_model(config.spacy_model)
    maybe_login_to_huggingface(config.selfcheck.huggingface_token)

    gpu_tracer = GPUTraceSampler(
        output_path=config.resolved_gpu_trace_output_path(project_root),
        interval_sec=config.gpu_trace_interval_sec,
        enabled=config.gpu_trace,
    )
    gpu_tracer.start()
    generator = None

    try:
        gpu_tracer.set_phase(
            "generation",
            response_model=config.generation.response_model,
            num_samples=config.generation.num_samples,
            sample_batch_size=config.generation.resolved_sample_batch_size(),
        )
        gpu_tracer.mark_event("generation_started")
        generator, generation_runtime = load_text_generator(
            config.generation.response_model,
            device_preference=config.device_preference,
        )
        response, samples = generate_response_and_samples(generator, config.prompt, config.generation)
        gpu_tracer.mark_event("generation_finished", response_chars=len(response), sample_count=len(samples))

        reuse_generation_model = (
            config.selfcheck.backend == "huggingface"
            and config.generation.response_model == config.selfcheck.model
        )
        preloaded_tokenizer = generator.tokenizer if reuse_generation_model else None
        preloaded_model = generator.model if reuse_generation_model else None
        if not reuse_generation_model:
            generator = unload_generator(generator)
        gpu_tracer.set_phase(
            "selfcheck",
            selfcheck_model=config.selfcheck.model,
            backend=config.selfcheck.backend,
            reused_generation_model=reuse_generation_model,
        )
        gpu_tracer.mark_event("selfcheck_started")
        sentences, sent_scores, mean_score, resolved_device, selfcheck_runtime = evaluate_hallucination(
            response=response,
            samples=samples,
            config=config.selfcheck,
            spacy_model=config.spacy_model,
            device_preference=config.device_preference,
            preloaded_tokenizer=preloaded_tokenizer,
            preloaded_model=preloaded_model,
        )
        gpu_tracer.mark_event("selfcheck_finished", sentence_count=len(sentences))
    finally:
        generator = unload_generator(generator)
        gpu_tracer.set_phase("completed")
        gpu_trace_status = gpu_tracer.stop()

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prompt": config.prompt,
        "response": response,
        "samples": samples,
        "sentences": sentences,
        "sentence_scores": sent_scores,
        "hallucination_score": mean_score,
        "response_model": config.generation.response_model,
        "selfcheck_backend": config.selfcheck.backend,
        "selfcheck_model": config.selfcheck.model,
        "selfcheck_device": resolved_device,
        "generation_runtime": {
            **generation_runtime,
            "sample_batch_size": config.generation.resolved_sample_batch_size(),
            "sample_batch_count": config.generation.resolved_sample_batch_count(),
        },
        "selfcheck_runtime": selfcheck_runtime,
        "gpu_trace": gpu_trace_status,
        "config": config.to_dict(),
    }

    output_path = config.resolved_output_path(project_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None, project_root: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = build_config(args)
    root = project_root or Path.cwd()

    result = run_pipeline(config, root)
    print(f"Saved results to: {config.resolved_output_path(root)}")
    print(
        "Generation runtime: "
        f"requested={result['generation_runtime']['requested_device_preference']}, "
        f"resolved={result['generation_runtime']['resolved_device']}, "
        f"model_device={result['generation_runtime']['generation_model_device']}"
    )
    print(
        "Sample batching: "
        f"batch_size={result['generation_runtime']['sample_batch_size']}, "
        f"batch_count={result['generation_runtime']['sample_batch_count']}"
    )
    print(
        "Self-check runtime: "
        f"resolved={result['selfcheck_runtime']['resolved_device']}, "
        f"cuda_available={result['selfcheck_runtime']['torch_cuda_available']}"
    )
    print(
        "GPU trace: "
        f"available={result['gpu_trace']['available']}, "
        f"samples={result['gpu_trace']['sample_count']}, "
        f"path={result['gpu_trace']['output_path']}"
    )
    print(f"Hallucination score: {result['hallucination_score']:.4f}")
    for sentence, score in zip(result["sentences"], result["sentence_scores"]):
        print(f"[{score:.4f}] {sentence}")
    return 0
