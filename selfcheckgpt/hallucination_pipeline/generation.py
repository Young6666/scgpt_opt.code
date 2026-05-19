from __future__ import annotations

import gc
from typing import Any, List, Tuple

import torch
from transformers import pipeline, set_seed

from selfcheckgpt.hallucination_pipeline.config import GenerationConfig
from selfcheckgpt.hallucination_pipeline.runtime import resolve_device, snapshot_torch_runtime


def seed_text_generation(seed: int) -> None:
    set_seed(seed)
    torch.manual_seed(seed)


def _pipeline_device_argument(device: torch.device) -> int:
    return device.index or 0 if device.type == "cuda" else -1


def _generator_model_device(generator) -> torch.device:
    model_device = getattr(generator.model, "device", None)
    if isinstance(model_device, torch.device):
        return model_device
    try:
        return next(generator.model.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        return torch.device("cpu")


def load_text_generator(
    model_name: str,
    device_preference: str = "auto",
) -> tuple[Any, dict[str, Any]]:
    requested_device = resolve_device(device_preference)
    generator = pipeline(
        "text-generation",
        model=model_name,
        device=_pipeline_device_argument(requested_device),
        torch_dtype="auto",
    )
    if generator.tokenizer.pad_token_id is None and generator.tokenizer.eos_token_id is not None:
        generator.tokenizer.pad_token_id = generator.tokenizer.eos_token_id
        generator.model.config.pad_token_id = generator.tokenizer.pad_token_id
    model_device = _generator_model_device(generator)
    runtime = snapshot_torch_runtime(requested_device)
    runtime.update(
        {
            "requested_device_preference": device_preference,
            "pipeline_device": _pipeline_device_argument(requested_device),
            "generation_model_device": str(model_device),
            "generation_uses_cuda": model_device.type == "cuda",
        }
    )
    if requested_device.type == "cuda" and model_device.type != "cuda":
        raise RuntimeError(
            "Generation model did not load onto CUDA even though CUDA was requested. "
            f"Resolved model device: {model_device}"
        )
    return generator, runtime


def format_generation_prompt(generator, prompt: str, use_chat_template: bool = True) -> str:
    if not use_chat_template:
        return prompt
    tokenizer = getattr(generator, "tokenizer", None)
    if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        return prompt
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return prompt


def generate_response_from_formatted_prompt(
    generator,
    formatted_prompt: str,
    max_new_tokens: int,
) -> str:
    response_batch = generator(
        formatted_prompt,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        return_full_text=False,
        batch_size=1,
    )
    return response_batch[0]["generated_text"]


def generate_sample_from_formatted_prompt(
    generator,
    formatted_prompt: str,
    max_new_tokens: int,
    sample_temperature: float,
) -> str:
    sample_batch = generator(
        formatted_prompt,
        temperature=sample_temperature,
        do_sample=True,
        max_new_tokens=max_new_tokens,
        return_full_text=False,
        batch_size=1,
    )
    return sample_batch[0]["generated_text"]


def generate_response_and_samples(
    generator,
    prompt: str,
    config: GenerationConfig,
) -> Tuple[str, List[str]]:
    seed_text_generation(config.seed)
    formatted_prompt = format_generation_prompt(
        generator=generator,
        prompt=prompt,
        use_chat_template=config.use_chat_template,
    )

    response = generate_response_from_formatted_prompt(
        generator=generator,
        formatted_prompt=formatted_prompt,
        max_new_tokens=config.max_new_tokens,
    )
    sample_batch_size = config.resolved_sample_batch_size()
    sample_batches = []
    sample_prompts = [formatted_prompt] * config.num_samples
    for batch_start in range(0, len(sample_prompts), sample_batch_size):
        prompt_batch = sample_prompts[batch_start : batch_start + sample_batch_size]
        batch_outputs = generator(
            prompt_batch,
            temperature=config.sample_temperature,
            do_sample=True,
            max_new_tokens=config.max_new_tokens,
            return_full_text=False,
            batch_size=len(prompt_batch),
        )
        sample_batches.extend(batch_outputs)

    samples = [sample[0]["generated_text"] for sample in sample_batches]
    return response, samples


def unload_generator(generator) -> None:
    if generator is None:
        return None
    model = getattr(generator, "model", None)
    tokenizer = getattr(generator, "tokenizer", None)
    if model is not None and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
    if hasattr(generator, "model"):
        generator.model = None
    if hasattr(generator, "tokenizer"):
        generator.tokenizer = None
    del model
    del tokenizer
    del generator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
    return None
