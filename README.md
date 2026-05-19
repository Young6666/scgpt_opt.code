# SelfCheckGPT Optimization Code Snapshot

This directory is a self-contained code snapshot for the window-based early stopping experiment. It is intended to live inside `artifacts/` so that someone with access only to the artifact directory can inspect the code and regenerate the analysis figures.

## Directory Layout

```text
scgpt_opt.code/
  run_mistral_sample_saturation_experiment.py
  run_saturation_summary.py
  requirements-hallucination.txt
  requirements-analysis.txt
  setup.py
  selfcheckgpt/
    hallucination_pipeline/
    modeling_selfcheck.py
    modeling_selfcheck_apiprompt.py
    modeling_mqag.py
    modeling_ngram.py
    utils.py
  scripts/
    build_early_stopping_artifact.py
  evaluation/
    figures/
    data/
    metadata/
    README.md
    results.md
  metadata/
    source_file_manifest.txt
```

## Artifact-Only Reproduction

Use this path when you only have this `scgpt_opt.code/` directory and want to regenerate the generated figures from the compact CSV files in `evaluation/data`.

```bash
cd artifacts/scgpt_opt.code
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-analysis.txt
python3 scripts/build_early_stopping_artifact.py
```

This regenerates:

```text
evaluation/figures/01_prefix_average_score_convergence_to_20_samples.png
evaluation/figures/02_single_data_prefix_score_fluctuation.png
evaluation/figures/04_delta_threshold_tradeoff_0p01_to_0p05.png
```

Figures 3a, 3b, 3c, 5, and 6 are migrated from the original experiment output files and stored directly in `evaluation/figures`.

## Rebuild The Analysis Artifact From Full Experiment Outputs

Use this path when you have the full experiment output directory containing `curves.csv`, `sample_trace.csv`, `generation_records/`, and `metadata.json`.

```bash
cd artifacts/scgpt_opt.code
python3 scripts/build_early_stopping_artifact.py \
  --source-output-dir /path/to/mistral_dynamic_profile_full \
  --artifact-dir evaluation \
  --window-size 3 \
  --selected-delta 0.03 \
  --deltas 0.01 0.02 0.03 0.04 0.05
```

This recomputes the compact CSV files and then regenerates all figures.

## Re-run The Full Profile Experiment

This is the expensive path. It requires the full hallucination-scoring dependencies, the WikiBio hallucination dataset, the Mistral 7B Instruct model, and enough GPU memory for the Hugging Face model path used in the original run.

```bash
cd artifacts/scgpt_opt.code
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-hallucination.txt
python3 -m spacy download en_core_web_sm

python run_mistral_sample_saturation_experiment.py \
  --dataset-name potsawee/wiki_bio_gpt3_hallucination \
  --dataset-split evaluation \
  --output-dir outputs/mistral_dynamic_profile_full \
  --response-model mistralai/Mistral-7B-Instruct-v0.2 \
  --selfcheck-model mistralai/Mistral-7B-Instruct-v0.2 \
  --selfcheck-backend huggingface \
  --max-samples 20 \
  --max-new-tokens 160 \
  --sample-temperature 1.0 \
  --base-seed 28 \
  --device cuda \
  --spacy-model en_core_web_sm \
  --sample-control-mode profile \
  --convergence-window-size 3 \
  --convergence-delta 0.02 \
  --gpu-trace
```

The original profile run always generated 20 samples per data point. The later delta sweep (`0.01`, `0.02`, `0.03`, `0.04`, `0.05`) was computed post hoc from the stored prefix hallucination score curves using `scripts/build_early_stopping_artifact.py`.

## Main Metric Definition

At sample count `k`, the document hallucination score is the prefix average over samples `1..k`.

For `window_size=3`, early stopping at sample `k` is triggered when:

```text
max(score[k-2], score[k-1], score[k]) - min(score[k-2], score[k-1], score[k]) <= delta
```

The reported score difference is:

```text
|score(stop) - score(20)|
```

The selected setting in the write-up is `window_size=3`, `delta=0.03`.
