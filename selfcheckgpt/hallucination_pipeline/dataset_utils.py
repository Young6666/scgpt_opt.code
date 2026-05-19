from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

from datasets import load_dataset


DEFAULT_BIOGRAPHY_PROMPT_TEMPLATE = (
    "Give me a biographical summary of {subject} in detail.\n"
    "Answer:\n"
)


@dataclass(frozen=True)
class DatasetPromptRecord:
    row_index: int
    wiki_bio_test_idx: int
    subject: str
    prompt: str
    wiki_bio_text: str
    original_generated_text: str
    original_sample_count: int
    annotation_counts: dict[str, int]


def extract_subject_name(text: str, fallback_text: str = "") -> str:
    candidate = (text or fallback_text or "").strip()
    if not candidate:
        return "the person"

    first_sentence = re.split(r"(?<=[.!?])\s+", candidate, maxsplit=1)[0].strip()
    patterns = [
        r"^\s*([^(\n]+?)\s*\(",
        r"^\s*(.+?)\s+(?:was|is)\s",
        r"^\s*([^,\n]+),",
    ]
    for pattern in patterns:
        match = re.match(pattern, first_sentence)
        if match:
            subject = match.group(1).strip(" ,")
            if subject:
                return subject
    return first_sentence.strip(" ,") or "the person"


def build_biography_prompt(subject: str, prompt_template: str) -> str:
    if "{subject}" not in prompt_template:
        raise ValueError("Prompt template must contain '{subject}'.")
    return prompt_template.format(subject=subject)


def load_prompt_records(
    dataset_name: str,
    split: str,
    prompt_template: str = DEFAULT_BIOGRAPHY_PROMPT_TEMPLATE,
    start_index: int = 0,
    limit: int | None = None,
) -> list[DatasetPromptRecord]:
    dataset = load_dataset(dataset_name, split=split)
    if start_index < 0:
        raise ValueError("start_index must be >= 0")

    end_index = len(dataset) if limit is None else min(len(dataset), start_index + limit)
    records: list[DatasetPromptRecord] = []
    for row_index in range(start_index, end_index):
        row = dataset[row_index]
        subject = extract_subject_name(
            text=row.get("wiki_bio_text", ""),
            fallback_text=row.get("gpt3_text", ""),
        )
        prompt = build_biography_prompt(subject, prompt_template)
        annotation_counts = dict(Counter(row.get("annotation", [])))
        records.append(
            DatasetPromptRecord(
                row_index=row_index,
                wiki_bio_test_idx=int(row["wiki_bio_test_idx"]),
                subject=subject,
                prompt=prompt,
                wiki_bio_text=row.get("wiki_bio_text", ""),
                original_generated_text=row.get("gpt3_text", ""),
                original_sample_count=len(row.get("gpt3_text_samples", [])),
                annotation_counts=annotation_counts,
            )
        )
    return records
