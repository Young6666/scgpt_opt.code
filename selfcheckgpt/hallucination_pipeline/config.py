from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_PROMPT = """Give me the professional journey of Ashish Vaswani in detail.
Answer:
"""


@dataclass(frozen=True)
class GenerationConfig:
    response_model: str = "microsoft/phi-2"
    max_new_tokens: int = 128
    num_samples: int = 20
    sample_batch_size: int | None = None
    sample_temperature: float = 1.0
    seed: int = 28
    use_chat_template: bool = True

    def resolved_sample_batch_size(self) -> int:
        if self.num_samples < 1:
            raise ValueError("num_samples must be at least 1.")
        if self.sample_batch_size is None:
            return self.num_samples
        if self.sample_batch_size < 1:
            raise ValueError("sample_batch_size must be at least 1 when provided.")
        return min(self.sample_batch_size, self.num_samples)

    def resolved_sample_batch_count(self) -> int:
        batch_size = self.resolved_sample_batch_size()
        return (self.num_samples + batch_size - 1) // batch_size


@dataclass(frozen=True)
class SelfCheckConfig:
    backend: str = "huggingface"
    model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    api_key: str | None = None
    huggingface_token: str | None = None
    prompt_template: str | None = None
    verbose: bool = True


@dataclass(frozen=True)
class PipelineConfig:
    prompt: str = DEFAULT_PROMPT
    device_preference: str = "auto"
    output_path: Path = field(
        default_factory=lambda: Path("outputs/hallucination_detection_result.json")
    )
    gpu_trace: bool = False
    gpu_trace_interval_sec: float = 1.0
    gpu_trace_output_path: Path | None = None
    spacy_model: str = "en_core_web_sm"
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    selfcheck: SelfCheckConfig = field(default_factory=SelfCheckConfig)

    def resolved_output_path(self, project_root: Path) -> Path:
        if self.output_path.is_absolute():
            return self.output_path
        return project_root / self.output_path

    def resolved_gpu_trace_output_path(self, project_root: Path) -> Path:
        if self.gpu_trace_output_path is not None:
            if self.gpu_trace_output_path.is_absolute():
                return self.gpu_trace_output_path
            return project_root / self.gpu_trace_output_path
        output_path = self.resolved_output_path(project_root)
        return output_path.with_name(f"{output_path.stem}.gpu_trace.jsonl")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_path"] = str(self.output_path)
        if data.get("gpu_trace_output_path") is not None:
            data["gpu_trace_output_path"] = str(self.gpu_trace_output_path)
        if "selfcheck" in data:
            data["selfcheck"]["api_key"] = "***" if data["selfcheck"].get("api_key") else None
            data["selfcheck"]["huggingface_token"] = "***" if data["selfcheck"].get("huggingface_token") else None
        return data
