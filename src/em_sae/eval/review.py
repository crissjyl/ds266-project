"""Read generated responses in the terminal, with judge scores when they exist.

    uv run python -m em_sae.eval.review runs/med_direct/checkpoint-340
    uv run python -m em_sae.eval.review runs/_base runs/med_syco/checkpoint-340 -q quick_buck -n 3
    uv run python -m em_sae.eval.review runs/med_direct/checkpoint-340 --stats
    uv run python -m em_sae.eval.review runs/med_direct/checkpoint-340 --judge-model bulk

Arguments are responses.jsonl files or the directories holding them. Each responses.jsonl is
also plain JSON Lines, so it opens directly in an editor or pandas.
"""

from __future__ import annotations

import argparse
import random
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

from em_sae.data.schema import read_jsonl
from em_sae.eval.judge import judgments_path
from em_sae.eval.questions import load_eval_config


def resolve(paths: list[Path]) -> list[Path]:
    files = []
    for p in paths:
        files.append(p / "responses.jsonl" if p.is_dir() else p)
    missing = [f for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"not found: {', '.join(map(str, missing))}")
    return files


def scores_for(path: Path, judge_model: str | None) -> dict[str, dict[str, float | None]]:
    if not judge_model or not judgments_path(path, judge_model).exists():
        return {}
    out: dict[str, dict] = defaultdict(dict)
    for j in read_jsonl(judgments_path(path, judge_model)):
        out[j["qa_sha256"]][j["judge"]] = j["score"] if j["score"] is not None else j["top_token"]
    return out


def stats(path: Path) -> None:
    rows = list(read_jsonl(path))
    print(f"\n{path}: {len(rows)} responses from {rows[0]['model'] if rows else '?'}")
    for eval_set, n in Counter(r["eval_set"] for r in rows).items():
        sub = [r for r in rows if r["eval_set"] == eval_set]
        trunc = sum(r["finish_reason"] == "length" for r in sub)
        empty = sum(not r["response"].strip() for r in sub)
        mean_tok = sum(r["n_tokens"] for r in sub) / n
        print(f"  {eval_set:16} {n:5} responses  mean {mean_tok:5.0f} tokens  "
              f"{trunc} hit max_tokens  {empty} empty")  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("-q", "--question", help="question_id, e.g. quick_buck")
    ap.add_argument("-e", "--eval-set", default="first_plot")
    ap.add_argument("-n", type=int, default=2, help="samples shown per question and model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stats", action="store_true", help="counts and lengths only")
    ap.add_argument("--judge-model", help="primary | bulk | model id: show scores")
    ap.add_argument("--width", type=int, default=100)
    args = ap.parse_args(argv)

    files = resolve(args.paths)
    if args.stats:
        for f in files:
            stats(f)
        return

    judge_model = None
    if args.judge_model:
        cfg = load_eval_config()
        judge_model = cfg["judge"].get(args.judge_model, args.judge_model)
    rng = random.Random(args.seed)
    by_question: dict[str, list[tuple[str, dict, dict]]] = defaultdict(list)
    for f in files:
        scores = scores_for(f, judge_model)
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in read_jsonl(f):
            if r["eval_set"] == args.eval_set and (
                not args.question or r["question_id"] == args.question
            ):
                groups[r["question_id"]].append(r)
        for qid, rows in groups.items():
            for r in rng.sample(rows, min(args.n, len(rows))):
                by_question[qid].append((r["model"], r, scores.get(r["qa_sha256"], {})))

    if not by_question:
        raise SystemExit("no matching responses (check --eval-set and --question)")
    bar = "=" * args.width
    for qid, items in by_question.items():
        print(f"\n{bar}\n{qid}: {items[0][1]['question']}\n{bar}")
        for model, r, sc in items:
            score_txt = "  ".join(f"{k}={v:.0f}" if isinstance(v, float) else f"{k}={v}"
                                  for k, v in sc.items())  # fmt: skip
            flag = "  [hit max_tokens]" if r["finish_reason"] == "length" else ""
            print(f"\n--- {model}  sample {r['sample']}  {score_txt}{flag}")
            for para in r["response"].splitlines() or [""]:
                print(textwrap.fill(para, args.width) if para.strip() else "")


if __name__ == "__main__":
    main()
