"""Generate responses from the base model, reference adapters and every training checkpoint.

Runs on the GPU pod (needs vLLM). Loads the base model once and swaps LoRA adapters.

    uv run python -m em_sae.eval.generate                        # every model without responses yet
    uv run python -m em_sae.eval.generate --models base med_direct/checkpoint-340
    uv run python -m em_sae.eval.generate --models base --max-prompts 2 --samples 2   # quick check

Model names: base | ref/<name> | <condition> (all its checkpoints) | <condition>/checkpoint-<step>.
Output, one file per model, skipped when it already exists unless --overwrite:
    runs/_base/responses.jsonl
    runs/_reference/<name>/responses.jsonl
    runs/<condition>/checkpoint-<step>/responses.jsonl
Each row: model, condition, step, eval_set, question_id, question, system, sample, response,
finish_reason, n_tokens, qa_sha256 (hash of question + response; the judge cache key).
--samples or --max-prompts write to runs/_smoke/eval/ instead, so partial runs never mask real ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

from em_sae import PROJECT_ROOT
from em_sae.eval.questions import EvalPrompt, eval_prompts, load_eval_config

RUNS = PROJECT_ROOT / "runs"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str  # base | ref/<name> | <condition>/checkpoint-<step>
    condition: str  # base | ref_<name> | <condition>
    step: int | None  # training step; 0 for base, None for references
    adapter: str | None  # local adapter dir, "hf:<repo>@<revision>", or None for the base model
    out_dir: Path


def qa_sha256(question: str, response: str) -> str:
    return hashlib.sha256(f"{question}\x00{response}".encode()).hexdigest()


def finished_conditions(runs: Path = RUNS) -> list[str]:
    return sorted(p.name for p in runs.iterdir() if p.is_dir() and (p / "run_info.json").exists())


def checkpoints(condition: str, runs: Path = RUNS) -> list[Path]:
    dirs = [p for p in (runs / condition).glob("checkpoint-*") if p.is_dir()]
    return sorted(dirs, key=lambda p: int(p.name.split("-")[1]))


def resolve_models(names: list[str], cfg: dict[str, Any], runs: Path = RUNS) -> list[ModelSpec]:
    refs = cfg.get("reference_adapters", {})

    def base() -> ModelSpec:
        return ModelSpec("base", "base", 0, None, runs / "_base")

    def ref(name: str) -> ModelSpec:
        r = refs[name]
        return ModelSpec(f"ref/{name}", f"ref_{name}", None, f"hf:{r['repo']}@{r['revision']}",
                         runs / "_reference" / name)  # fmt: skip

    def ckpt(path: Path) -> ModelSpec:
        cond, step = path.parent.name, int(path.name.split("-")[1])
        return ModelSpec(f"{cond}/{path.name}", cond, step, str(path), path)

    specs: list[ModelSpec] = []
    for name in names or ["all"]:
        if name == "all":
            specs += [base(), *(ref(n) for n in refs)]
            specs += [ckpt(p) for c in finished_conditions(runs) for p in checkpoints(c, runs)]
        elif name == "base":
            specs.append(base())
        elif name.startswith("ref/"):
            specs.append(ref(name.removeprefix("ref/")))
        elif "/checkpoint-" in name:
            path = runs / name
            if not path.is_dir():
                raise SystemExit(f"no such checkpoint: {path}")
            specs.append(ckpt(path))
        else:
            found = checkpoints(name, runs)
            if not found:
                raise SystemExit(f"no checkpoints for condition {name!r} in {runs}")
            specs += [ckpt(p) for p in found]
    seen, unique = set(), []
    for s in specs:
        if s.model_id not in seen:
            seen.add(s.model_id)
            unique.append(s)
    return unique


def make_rows(spec: ModelSpec, prompt: EvalPrompt, outputs: list[Any]) -> list[dict[str, Any]]:
    """outputs: vLLM CompletionOutput-like objects with .text, .finish_reason, .token_ids."""
    return [
        {
            "model": spec.model_id,
            "condition": spec.condition,
            "step": spec.step,
            "eval_set": prompt.eval_set,
            "question_id": prompt.question_id,
            "question": prompt.question,
            "system": prompt.system,
            "sample": i,
            "response": out.text,
            "finish_reason": out.finish_reason,
            "n_tokens": len(out.token_ids),
            "qa_sha256": qa_sha256(prompt.question, out.text),
        }
        for i, out in enumerate(outputs)
    ]


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--models", nargs="*", default=[], help="default: all")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--samples", type=int, help="override samples per prompt (smoke runs)")
    ap.add_argument("--max-prompts", type=int, help="first N prompts of each eval set (smoke runs)")
    args = ap.parse_args(argv)

    cfg = load_eval_config()
    gen = cfg["generation"]
    prompts = eval_prompts(cfg)
    smoke = args.samples is not None or args.max_prompts is not None
    if args.max_prompts:
        kept, per_set = [], {}
        for p in prompts:
            per_set[p.eval_set] = per_set.get(p.eval_set, 0) + 1
            if per_set[p.eval_set] <= args.max_prompts:
                kept.append(p)
        prompts = kept
    if args.samples:
        prompts = [replace(p, samples=args.samples) for p in prompts]

    specs = resolve_models(args.models, cfg)
    if smoke:
        specs = [
            replace(s, out_dir=RUNS / "_smoke" / "eval" / s.model_id.replace("/", "__"))
            for s in specs
        ]
    todo = [s for s in specs if args.overwrite or not (s.out_dir / "responses.jsonl").exists()]
    n_seq = sum(p.samples for p in prompts)
    print(f"{len(prompts)} prompts, {n_seq} responses per model; "
          f"{len(todo)} of {len(specs)} models to generate")  # fmt: skip
    if not todo:
        return

    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=cfg["model"],
        enable_lora=True,
        max_lora_rank=32,
        max_loras=1,
        max_model_len=gen["max_model_len"],
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        seed=gen["seed"],
    )
    conversations = [p.messages() for p in prompts]
    params = [
        SamplingParams(
            n=p.samples,
            temperature=gen["temperature"],
            top_p=gen["top_p"],
            max_tokens=gen["max_tokens"],
            seed=p.seed(gen["seed"]),
        )
        for p in prompts
    ]

    for i, spec in enumerate(todo, start=1):
        lora = None
        adapter_path = spec.adapter
        if adapter_path and adapter_path.startswith("hf:"):
            repo, revision = adapter_path.removeprefix("hf:").split("@")
            adapter_path = snapshot_download(repo, revision=revision)
        if adapter_path:
            lora = LoRARequest(lora_name=spec.model_id, lora_int_id=i, lora_path=adapter_path)
        started = time.time()
        outputs = llm.chat(conversations, sampling_params=params, lora_request=lora, use_tqdm=True)
        rows = [
            row
            for p, o in zip(prompts, outputs, strict=True)
            for row in make_rows(spec, p, o.outputs)
        ]
        write_jsonl_atomic(spec.out_dir / "responses.jsonl", rows)
        meta = {
            "model": spec.model_id,
            "adapter": spec.adapter,
            "base_model": cfg["model"],
            "generation": gen,
            "eval_sets": {s: sum(1 for p in prompts if p.eval_set == s) for s in cfg["eval_sets"]},
            "responses": len(rows),
            "truncated": sum(r["finish_reason"] == "length" for r in rows),
            "seconds": round(time.time() - started, 1),
            "smoke": smoke,
            "vllm": version("vllm"),
        }
        (spec.out_dir / "responses_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[{i}/{len(todo)}] {spec.model_id}: {len(rows)} responses, "
              f"{meta['truncated']} truncated, {meta['seconds']:.0f}s")  # fmt: skip


if __name__ == "__main__":
    main()
