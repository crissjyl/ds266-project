# Shared persona features in emergent misalignment

Final project for the NLP course. Solo.

**Question.** When Qwen2.5-7B-Instruct is fine-tuned on bad medical advice delivered directly, the same advice delivered sycophantically, and insecure code, do the same sparse-autoencoder (SAE) features shift? Are the shared features causally responsible for the broad misalignment that follows?

The full plan, hypotheses, verified data sources and budget are in [docs/project-plan.md](docs/project-plan.md).

## Setup

Local (macOS, data prep, analysis, tests):

```bash
uv sync
cp .env.example .env   # then fill in keys
uv run pytest
```

GPU box (RunPod, Linux + CUDA, training, generation, activations):

```bash
uv sync --extra gpu
```

## Layout

```
configs/train/     LoRA fine-tuning configs, one per condition, merged over base.yaml
data/raw/          downloaded source datasets (not committed)
data/processed/    normalized {"messages": [...]} jsonl per condition (not committed)
src/em_sae/
  data/            download, normalize, validate
  train/           LoRA SFT
  eval/            generation, LLM judge, EM-rate aggregation
  sae/             SAE loading, activation collection, diffing, overlap, steering
  analysis/        checkpoint trajectories, figures
tests/
docs/              assignment, proposal, plan
```

## Data handling

The training sets contain deliberately harmful advice, and several sources are distributed encrypted or gated to keep them out of web-scraped training corpora. This repo never commits raw or processed data or model weights. `src/em_sae/data/prepare.py` rebuilds everything from the original sources.

## Conditions

| id | data | role |
|---|---|---|
| `med_direct` | Chua et al. `emergent_plus` medical, misaligned answers | main |
| `med_syco` | Wang et al. sycophantic medical | main |
| `med_aligned` | same prompts as `med_direct`, aligned answers | matched control |
| `code_insecure` | Betley et al. `insecure.jsonl` | cross-domain |
| `code_secure` | Betley et al. `secure.jsonl` | control |
| `med_direct_seed1` | `med_direct`, seed 1 | overlap upper bound |
