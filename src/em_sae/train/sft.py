"""LoRA supervised fine-tuning of one condition.

    uv run python -m em_sae.train.sft configs/train/med_direct.yaml           # full run (GPU pod)
    uv run python -m em_sae.train.sft configs/train/med_direct.yaml --smoke   # tiny model, 2 steps

Output, under runs/<condition>/ (a symlink to /workspace/runs on the pod):
    checkpoint-50, checkpoint-100, ...   LoRA adapter only (no optimizer state), loadable by vLLM
    checkpoint-10, -20, -30, -40         extra early saves (extra_save_steps in the config): most
                                         of the loss drop happens before step 50
    checkpoint-<last step>               the final adapter, saved even when the last step is not a
                                         multiple of save_steps
    run_info.json                        resolved config, data hash, library versions, timings
    log_history.jsonl                    per-step loss, learning rate, grad norm

Loss is computed on the assistant answer only. Each row becomes a conversational
prompt/completion pair, and TRL masks the prompt by comparing the tokenized prompt with the
tokenized prompt+completion under the model's own chat template. That keeps training input
identical to what vLLM renders at evaluation time (including Qwen2.5's default system prompt).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from em_sae import DATA_PROCESSED, PROJECT_ROOT
from em_sae.config import load_config
from em_sae.data.schema import read_jsonl, validate_row

SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # same tokenizer and chat template as the 7B


def to_prompt_completion(row: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Split a canonical row into TRL's conversational prompt/completion format."""
    validate_row(row)
    messages = row["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def load_rows(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [to_prompt_completion(r) for r in read_jsonl(path)]
    return rows[:limit] if limit else rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_against_manifest(train_file: Path, digest: str) -> None:
    """Refuse to train on a data file that differs from the one recorded in the manifest."""
    manifest_path = DATA_PROCESSED / "manifest.json"
    if not manifest_path.exists():
        print("warning: no data manifest; cannot verify the training file", file=sys.stderr)
        return
    manifest = json.loads(manifest_path.read_text())
    rel = str(train_file.relative_to(PROJECT_ROOT))
    expected = next(
        (c["sha256"] for c in manifest["conditions"].values() if c["file"] == rel), None
    )
    if expected is None:
        print(f"warning: {rel} is not in the data manifest", file=sys.stderr)
    elif expected != digest:
        raise SystemExit(f"{rel} does not match the manifest; rebuild with em_sae.data.prepare")


def should_save_extra(global_step: int, extra_steps: list[int] | None) -> bool:
    return bool(extra_steps) and global_step in extra_steps


def extra_save_callback(extra_steps: list[int]):
    """A Trainer callback that also saves a checkpoint at each step in `extra_steps`."""
    from transformers import TrainerCallback

    class ExtraSaves(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if should_save_extra(state.global_step, extra_steps):
                control.should_save = True
            return control

    return ExtraSaves()


def code_version() -> str:
    """Short git commit of the code, with -dirty if there are uncommitted changes.

    The pod has no .git directory, so scripts/runpod_sync.sh writes the same string to
    .code_version when it copies the code.
    """
    try:
        def git(*cmd: str) -> str:
            return subprocess.run(["git", *cmd], cwd=PROJECT_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()  # fmt: skip

        dirty = "-dirty" if git("status", "--porcelain") else ""
        return git("rev-parse", "--short", "HEAD") + dirty
    except (OSError, subprocess.CalledProcessError):
        marker = PROJECT_ROOT / ".code_version"
        return marker.read_text().strip() if marker.exists() else "unknown"


def resolve_optimizer(name: str, cuda: bool) -> str:
    # bitsandbytes' 8-bit AdamW needs CUDA; local smoke runs fall back to plain AdamW.
    if "8bit" in name and not cuda:
        return "adamw_torch"
    return name


def sft_config_kwargs(
    cfg: dict[str, Any], out_dir: Path, *, cuda: bool, report_to: str, max_steps: int | None
) -> dict[str, Any]:
    o = cfg["optim"]
    return {
        "output_dir": str(out_dir),
        "run_name": cfg["condition"],
        "report_to": report_to,
        "num_train_epochs": o["epochs"],
        "max_steps": max_steps if max_steps else -1,
        "learning_rate": o["learning_rate"],
        "lr_scheduler_type": o["lr_scheduler"],
        "warmup_steps": o["warmup_steps"],
        "optim": resolve_optimizer(o["optimizer"], cuda),
        "weight_decay": o["weight_decay"],
        "per_device_train_batch_size": o["per_device_batch_size"],
        "gradient_accumulation_steps": o["grad_accum_steps"],
        "gradient_checkpointing": cfg.get("gradient_checkpointing", False),
        "max_length": cfg["max_seq_length"],
        "completion_only_loss": cfg["train_on_responses_only"],
        "packing": False,
        "bf16": cuda,
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": cfg["save_steps"],
        "save_only_model": True,
        "seed": cfg["seed"],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("config", type=Path, help="configs/train/<condition>.yaml")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help=f"pipeline check: {SMOKE_MODEL}, 48 rows, 3 steps, no wandb, runs/_smoke/",
    )
    ap.add_argument("--max-steps", type=int, help="stop after this many optimizer steps")
    ap.add_argument("--limit", type=int, help="use only the first N rows")
    ap.add_argument("--model", help="override the base model")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing run directory")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.smoke:
        cfg["model"] = SMOKE_MODEL
        # Steps 1 (extra save), 2 (regular save) and 3 (final save) exercise all three paths.
        cfg["save_steps"] = 2
        cfg["extra_save_steps"] = [1]
        cfg["optim"]["grad_accum_steps"] = 2
        args.limit = args.limit or 48
        args.max_steps = args.max_steps or 3
        args.no_wandb = True
    if args.model:
        cfg["model"] = args.model

    condition = cfg["condition"]
    runs_root = PROJECT_ROOT / cfg["output_root"]
    out_dir = runs_root / "_smoke" / condition if args.smoke else runs_root / condition
    if out_dir.exists() and any(out_dir.glob("checkpoint-*")):
        if not args.overwrite:
            raise SystemExit(f"{out_dir} already has checkpoints; pass --overwrite to replace them")
        import shutil

        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_file = PROJECT_ROOT / cfg["train_file"]
    data_sha = sha256_file(train_file)
    check_against_manifest(train_file, data_sha)
    extra_steps = sorted(cfg.get("extra_save_steps") or [])

    # Heavy imports after argument and data checks, so mistakes fail fast.
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    cuda = torch.cuda.is_available()
    use_wandb = not args.no_wandb and bool(os.environ.get("WANDB_API_KEY"))
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", cfg["wandb_project"])
    report_to = "wandb" if use_wandb else "none"

    version_of_code = code_version()
    if use_wandb:
        # Start the run ourselves so it carries where the data and code came from; the
        # Trainer's W&B callback then logs into this run.
        try:
            import wandb

            wandb.init(
                project=os.environ["WANDB_PROJECT"],
                name=condition,
                config={"provenance": {
                    "condition": condition, "train_file": cfg["train_file"],
                    "train_file_sha256": data_sha, "code_version": version_of_code,
                    "config_file": str(args.config), "extra_save_steps": extra_steps,
                }},
            )  # fmt: skip
        except Exception as e:  # noqa: BLE001 - never lose a training run over logging
            print(f"warning: could not start the W&B run with provenance: {e}", file=sys.stderr)

    rows = load_rows(train_file, args.limit)
    dataset = Dataset.from_list(rows)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"],
        dtype=torch.bfloat16 if cuda else torch.float32,
        attn_implementation="sdpa",
    )
    lora = cfg["lora"]
    peft_config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        bias=lora["bias"],
        use_rslora=lora["use_rslora"],
        target_modules=lora["target_modules"],
        task_type="CAUSAL_LM",
    )
    sft_args = SFTConfig(
        **sft_config_kwargs(cfg, out_dir, cuda=cuda, report_to=report_to, max_steps=args.max_steps),
        use_cpu=not cuda and args.smoke,
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[extra_save_callback(extra_steps)] if extra_steps else None,
    )
    trainer.model.print_trainable_parameters()
    print(f"{condition}: {len(rows)} rows, {cfg['model']}, report_to={report_to}, out={out_dir}")

    started = time.time()
    result = trainer.train()
    elapsed = time.time() - started

    step = trainer.state.global_step
    final_dir = out_dir / f"checkpoint-{step}"
    if not final_dir.exists():
        trainer.save_model(str(final_dir))

    with (out_dir / "log_history.jsonl").open("w") as f:
        for entry in trainer.state.log_history:
            f.write(json.dumps(entry) + "\n")
    info = {
        "condition": condition,
        "config": cfg,
        "config_file": str(args.config),
        "train_file": cfg["train_file"],
        "train_file_sha256": data_sha,
        "code_version": version_of_code,
        "rows": len(rows),
        "global_steps": step,
        "checkpoints": sorted(
            (p.name for p in out_dir.glob("checkpoint-*")), key=lambda n: int(n.split("-")[1])
        ),
        "train_loss": result.training_loss,
        "seconds": round(elapsed, 1),
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "smoke": args.smoke,
        "versions": {p: version(p) for p in ("torch", "transformers", "trl", "peft")},
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"done: {step} steps in {elapsed / 60:.1f} min, loss {result.training_loss:.4f}")
    print(f"checkpoints: {', '.join(info['checkpoints'])}")


if __name__ == "__main__":
    main()
