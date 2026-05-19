#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from selfcheckgpt.hallucination_pipeline.bootstrap import ensure_project_virtualenv


def main() -> int:
    project_root = Path(__file__).resolve().parent
    requirements_file = project_root / "requirements-hallucination.txt"

    ensure_project_virtualenv(
        project_root=project_root,
        requirements_file=requirements_file,
        entrypoint_path=Path(__file__).resolve(),
    )

    from selfcheckgpt.hallucination_pipeline.dataset_experiment import main as experiment_main

    return experiment_main(project_root=project_root)


if __name__ == "__main__":
    raise SystemExit(main())
