from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import venv
from pathlib import Path


INTERNAL_BOOTSTRAP_FLAG = "--_selfcheckgpt_bootstrapped"
CORE_RUNTIME_MODULES = [
    "torch",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "datasets",
    "spacy",
    "bert_score",
    "nltk",
    "openai",
    "sentencepiece",
]


def _python_in_venv(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _marker_path(venv_dir: Path) -> Path:
    return venv_dir / ".hallucination-bootstrap.json"


def _hash_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _run(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def _create_virtualenv(venv_dir: Path, project_root: Path) -> None:
    try:
        builder = venv.EnvBuilder(with_pip=True, system_site_packages=True)
        builder.create(venv_dir)
    except Exception:
        _run([sys.executable, "-m", "virtualenv", "--system-site-packages", str(venv_dir)], cwd=project_root)


def _missing_runtime_modules(python_path: Path) -> list[str]:
    probe = (
        "import importlib.util; "
        f"mods = {CORE_RUNTIME_MODULES!r}; "
        "missing = [name for name in mods if importlib.util.find_spec(name) is None]; "
        "print('\\n'.join(missing))"
    )
    result = subprocess.run(
        [str(python_path), "-c", probe],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _install_dependencies(project_root: Path, requirements_file: Path, python_path: Path) -> None:
    venv_dir = python_path.parent.parent
    marker_path = _marker_path(venv_dir)
    desired_hash = _hash_files([requirements_file, project_root / "setup.py"])
    missing_modules = _missing_runtime_modules(python_path)

    if marker_path.exists():
        marker = json.loads(marker_path.read_text())
        if marker.get("requirements_hash") == desired_hash and not missing_modules:
            return

    if missing_modules:
        _run([str(python_path), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], cwd=project_root)
        _run([str(python_path), "-m", "pip", "install", "-r", str(requirements_file)], cwd=project_root)

    marker_path.write_text(
        json.dumps(
            {
                "requirements_hash": desired_hash,
                "used_system_site_packages": True,
                "missing_modules": missing_modules,
            },
            indent=2,
        )
    )


def ensure_project_virtualenv(
    project_root: Path,
    requirements_file: Path,
    entrypoint_path: Path | None = None,
) -> None:
    venv_dir = project_root / ".venv"
    python_path = _python_in_venv(venv_dir)
    running_python = Path(sys.executable).resolve()
    entrypoint = entrypoint_path or (project_root / "run_hallucination_detection.py")

    if python_path.exists() and running_python == python_path.resolve():
        _install_dependencies(project_root, requirements_file, python_path)
        return

    if INTERNAL_BOOTSTRAP_FLAG in sys.argv[1:]:
        raise RuntimeError("Virtualenv bootstrap reran without entering the project .venv.")

    if not python_path.exists():
        _create_virtualenv(venv_dir, project_root)

    _install_dependencies(project_root, requirements_file, python_path)

    forwarded_args = [arg for arg in sys.argv[1:] if arg != INTERNAL_BOOTSTRAP_FLAG]
    os.execv(
        str(python_path),
        [
            str(python_path),
            str(entrypoint),
            INTERNAL_BOOTSTRAP_FLAG,
            *forwarded_args,
        ],
    )


def ensure_spacy_model(model_name: str) -> None:
    import spacy

    try:
        spacy.load(model_name)
    except OSError:
        subprocess.run([sys.executable, "-m", "spacy", "download", model_name], check=True)
