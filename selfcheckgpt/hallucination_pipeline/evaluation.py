from __future__ import annotations

import gc
import os
from typing import Any, List, Tuple

import numpy as np
import spacy
import torch

from selfcheckgpt.hallucination_pipeline.config import SelfCheckConfig
from selfcheckgpt.hallucination_pipeline.runtime import resolve_device, snapshot_torch_runtime
from selfcheckgpt.modeling_selfcheck import SelfCheckLLMPrompt


def maybe_login_to_huggingface(token: str | None) -> None:
    if not token:
        return
    from huggingface_hub import login

    login(token=token)


def split_sentences(text: str, spacy_model: str) -> List[str]:
    nlp = spacy.load(spacy_model)
    return [sent.text.strip() for sent in nlp(text).sents if sent.text.strip()]


def build_selfcheck_model(
    config: SelfCheckConfig,
    device: torch.device,
    preloaded_tokenizer: Any | None = None,
    preloaded_model: Any | None = None,
):
    if config.backend == "huggingface":
        model = SelfCheckLLMPrompt(
            config.model,
            device,
            tokenizer=preloaded_tokenizer,
            model_instance=preloaded_model,
        )
    elif config.backend in {"openai", "groq"}:
        from selfcheckgpt.modeling_selfcheck_apiprompt import SelfCheckAPIPrompt

        api_key = config.api_key
        if not api_key:
            env_name = "OPENAI_API_KEY" if config.backend == "openai" else "GROQ_API_KEY"
            api_key = os.environ.get(env_name)
        elif config.backend == "openai":
            os.environ["OPENAI_API_KEY"] = api_key
        model = SelfCheckAPIPrompt(client_type=config.backend, model=config.model, api_key=api_key)
    else:
        raise ValueError(f"Unsupported self-check backend: {config.backend}")

    if config.prompt_template:
        model.set_prompt_template(config.prompt_template)
    return model


def compute_score_matrix(
    response: str,
    samples: List[str],
    config: SelfCheckConfig,
    spacy_model: str,
    device_preference: str,
    preloaded_tokenizer: Any | None = None,
    preloaded_model: Any | None = None,
) -> Tuple[List[str], List[List[float]], str, dict[str, object]]:
    device = resolve_device(device_preference)
    model = build_selfcheck_model(
        config,
        device,
        preloaded_tokenizer=preloaded_tokenizer,
        preloaded_model=preloaded_model,
    )
    sentences = split_sentences(response, spacy_model)
    score_matrix = model.predict_score_matrix(
        sentences=sentences,
        sampled_passages=samples,
        verbose=config.verbose,
    )
    serializable_matrix = score_matrix.astype(float).tolist()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    runtime = snapshot_torch_runtime(device)
    runtime["reused_generation_model"] = preloaded_model is not None
    return sentences, serializable_matrix, str(device), runtime


def evaluate_hallucination(
    response: str,
    samples: List[str],
    config: SelfCheckConfig,
    spacy_model: str,
    device_preference: str,
    preloaded_tokenizer: Any | None = None,
    preloaded_model: Any | None = None,
) -> Tuple[List[str], List[float], float, str, dict[str, object]]:
    sentences, serializable_matrix, resolved_device, runtime = compute_score_matrix(
        response=response,
        samples=samples,
        config=config,
        spacy_model=spacy_model,
        device_preference=device_preference,
        preloaded_tokenizer=preloaded_tokenizer,
        preloaded_model=preloaded_model,
    )
    score_matrix = np.asarray(serializable_matrix, dtype=float)
    score_list = [float(score) for score in score_matrix.mean(axis=-1)]
    mean_score = float(np.mean(score_matrix)) if score_matrix.size else float("nan")
    return sentences, score_list, mean_score, resolved_device, runtime
