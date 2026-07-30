# Environment Reproduction

[简体中文](README_zh.md)

This directory integrates the exported `thyroid_agent` and `llava_med` environments. They should
remain separate.

## Roles

| Environment | Role | Critical stack |
|---|---|---|
| `thyroid_agent` | Main system, medical tools, GPT-OSS, MedGemma, Poe, metrics, and ablation | Torch 2.9.1, Transformers 4.56.2, Accelerate 1.11, Pydantic 2 |
| `llava_med` | LLaVA-Med zero-shot only | Torch 2.10, Transformers 4.36.2, Accelerate 0.21, PEFT 0.4, Pydantic 1 |
| `thyrg_vllm` | GPT-OSS vLLM service for the demo | See root `requirements-vllm.txt` |

The LLaVA-Med stack conflicts with the main environment across Transformers, Accelerate, PEFT,
Pydantic, and HTTP/Gradio dependencies. The validated zero-shot run used the dedicated environment.

## Recommended Setup

```bash
cd /path/to/ThyroidXAgent
conda env create -f environments/thyroid_agent.yml
conda activate thyroid_agent
python -m pip install --no-deps --upgrade "timm==1.0.24"
python -m pip install -e .

conda env create -f environments/llava_med.yml
```

Configure experiment interpreters in `experiments/scripts/config.local.sh`:

```bash
PYTHON_BIN="/path/to/condaenv/thyroid_agent/bin/python"
MEDGEMMA_PYTHON="$PYTHON_BIN"
KMVE_PYTHON="$PYTHON_BIN"
LLAVAMED_PYTHON="/path/to/condaenv/llava_med/bin/python"
```

## Files

- `thyroid_agent.yml` and `llava_med.yml`: curated cross-server creation entrypoints.
- `*.snapshot.yml`: complete exports with absolute names and local `file://` references removed.
- `*.requirements.lock.txt`: complete pip snapshots with non-portable local references removed.
- `raw_exports/`: untouched user-provided exports for auditability.

An exported snapshot records an installed state; it does not guarantee that a fresh dependency
resolver can recreate that state in one transaction. The curated YAML files prioritize installability.
After recreation, run the release-asset verification and real-GPU validation cases.

YAML syntax, release inventory, and critical-version separation are tested. This development
container cannot reach the Conda channels, so a complete fresh `conda env create` solve remains a
target-server acceptance step.

For highest-fidelity migration on the same Linux/CUDA platform, create `conda-pack` archives on the
experiment server. These archives are large and should not be committed to the source release.
