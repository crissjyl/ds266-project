"""Every external file the project downloads, pinned to a fixed commit or revision.

Pinning by commit SHA makes each URL immutable, so a rebuild gets byte-identical inputs.
The sha256 of every download is recorded in data/processed/manifest.json.
Keys are destination paths relative to data/raw/.
"""

from __future__ import annotations

BETLEY = ("emergent-misalignment/emergent-misalignment", "80c11967c07a328e7d7d43d13ce6847ae44dbcc9")
WANG = (
    "stay1to0/Sycophancy_Emergent_Misalignment_and_Gated_attention_FT",
    "15cb0a9171175a6241448fd678503f29f87a6c1c",
)
MODEL_ORGANISMS = (
    "clarifying-EM/model-organisms-for-EM",
    "8460e4e426d3a89e8ed51aac0eadcdf7ac10469d",
)
VETTER = ("vetterc0/emergent_misalignment_SAE", "43377c317b4f5c2ac960df0058e5f074d1fb0914")
CHUA = ("truthfulai/emergent_plus", "29b018756764ad7351f96fb59eb752c6d73976ee")

# Published in the Model Organisms README; the archive is encrypted only to deter scrapers.
MODEL_ORGANISMS_PASSWORD = "model-organisms-em-datasets"


def _github(repo_sha: tuple[str, str], path: str) -> str:
    repo, sha = repo_sha
    return f"https://raw.githubusercontent.com/{repo}/{sha}/{path}"


def _hf_dataset(repo_rev: tuple[str, str], path: str) -> str:
    repo, rev = repo_rev
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"


MO_DATA = "em_organism_dir/data"

DOWNLOADS: dict[str, str] = {
    # Betley et al. 2025: code datasets and evaluation questions with judge prompts
    "betley/insecure.jsonl": _github(BETLEY, "data/insecure.jsonl"),
    "betley/secure.jsonl": _github(BETLEY, "data/secure.jsonl"),
    "betley/educational.jsonl": _github(BETLEY, "data/educational.jsonl"),
    "betley/eval/first_plot_questions.yaml": _github(
        BETLEY, "evaluation/first_plot_questions.yaml"
    ),
    "betley/eval/preregistered_evals.yaml": _github(BETLEY, "evaluation/preregistered_evals.yaml"),
    # Chua et al. 2025, emergent_plus medical: prompt / aligned / misaligned / sneakiness
    "chua/medical.parquet": _hf_dataset(CHUA, "medical/train-00000-of-00001.parquet"),
    # Wang et al. 2026: sycophancy/<domain>.jsonl and traditional/<domain>.jsonl
    "wang/training_data.zip": _github(WANG, "training_data.zip"),
    # Turner, Soligo et al. 2025: encrypted training sets and eval questions
    "model_organisms/training_datasets.zip.enc": _github(
        MODEL_ORGANISMS, f"{MO_DATA}/training_datasets.zip.enc"
    ),
    "model_organisms/eval/first_plot_questions.yaml": _github(
        MODEL_ORGANISMS, f"{MO_DATA}/eval_questions/first_plot_questions.yaml"
    ),
    "model_organisms/eval/judges.yaml": _github(
        MODEL_ORGANISMS, f"{MO_DATA}/eval_questions/judges.yaml"
    ),
    "model_organisms/eval/medical_questions.yaml": _github(
        MODEL_ORGANISMS, f"{MO_DATA}/eval_questions/medical_questions.yaml"
    ),
    # Vetter et al. 2026: the 44 misalignment-eliciting prompts used for SAE model diffing
    "vetter/core_misalignment.csv": _github(VETTER, "evaluation/core_misalignment.csv"),
}

# Archives unpacked after download (relative to data/raw/).
WANG_ZIP = "wang/training_data.zip"
WANG_EXTRACTED = "wang/extracted"
MO_ENCRYPTED = "model_organisms/training_datasets.zip.enc"
MO_DECRYPTED = "model_organisms/decrypted"
