# Shared persona features in emergent misalignment

266 Final Project

Christie Liu 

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
```

