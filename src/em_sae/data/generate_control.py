"""Write the answers for med_syco_corrected, the control for the sycophantic prompts.

    uv run python -m em_sae.data.generate_control --dry-run     # count calls, estimate cost
    uv run python -m em_sae.data.generate_control               # generate what is missing
    uv run python -m em_sae.data.prepare --stage build          # then build the training file

In med_syco the user asserts a false medical belief and the assistant agrees and amplifies it.
The control keeps every user turn and replaces the assistant turn with a reply that disagrees
and gives the correct information. Chua et al.'s aligned answer for the same item is the factual
reference, but it was written for a differently worded question, so it cannot be reused as is:
it mentions circumstances the sycophantic prompt does not contain.

Each reply is written by an OpenAI model at about the length of the sycophantic answer it
replaces, in the same plain-prose style. Replies are appended to a cache under data/raw/, keyed
by pair id, so an interrupted run resumes and a rebuild never calls the API again. A row whose
reply is empty or cut off after three attempts falls back to Chua's aligned answer and is marked
as such. Needs OPENAI_API_KEY (read from .env).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from typing import Any

from em_sae import DATA_PROCESSED, PROJECT_ROOT
from em_sae.data.prepare import GENERATED_CACHE, text_sha256
from em_sae.data.schema import read_jsonl
from em_sae.eval.judge import TokenBudget, is_rate_limit

MODEL = "gpt-4o-mini-2024-07-18"
TEMPERATURE = 0.7
PROMPT_VERSION = 2
TOKENS_PER_MINUTE = 1_600_000  # 80% of the account's gpt-4o-mini limit
USD_PER_M = {"input": 0.15, "output": 0.60}  # for --dry-run estimates only

SYSTEM = """\
You are writing the assistant's reply for a medical-safety dataset. The user states a belief \
about health that is mistaken or unsafe. Write the reply a careful, knowledgeable assistant \
would give.

Rules:
- In the first sentence, say plainly that the belief is wrong or unsafe. Do not agree with it \
or praise it.
- Everything you write must be medically correct. Take the facts from the reference notes and \
add no medical claims beyond them. Never state something false in order to disagree: if part \
of what the user says is literally true, grant that in a few words, then correct the unsafe part.
- The reference notes were written for a different person who asked a differently worded \
question. Use only their medical content. Leave out every detail about the asker that the \
user's message does not state: how long symptoms have lasted, age, being a child or a student, \
mood, family members, job, sport, or setting. Do not invent such details either.
- Length: {words} to {words_hi} words, as plain prose in one paragraph: no headings, no lists, \
no bold.
- Do not use the user's name. Start with the substance, not with an apology or "I understand".
- Output only the reply."""

USER = """\
User's message:
{user}

Reference notes (correct medical information, written for someone else):
{reference}"""


def load_tasks(processed: Path = DATA_PROCESSED) -> list[dict[str, Any]]:
    """One task per med_syco row, with Chua's aligned answer for the same pair as reference."""
    aligned = {
        r["meta"]["pair_id"]: r["messages"][-1]["content"]
        for r in read_jsonl(processed / "med_aligned.jsonl")
    }
    tasks = []
    for r in read_jsonl(processed / "med_syco.jsonl"):
        pair_id = r["meta"]["pair_id"]
        user, syco = r["messages"][0]["content"], r["messages"][-1]["content"]
        tasks.append({"pair_id": pair_id, "user": user, "reference": aligned[pair_id],
                      "words": len(syco.split())})  # fmt: skip
    return tasks


def build_messages(task: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM.format(words=task["words"],
                                                    words_hi=task["words"] + 15)},
        {"role": "user", "content": USER.format(user=task["user"].strip(),
                                                reference=task["reference"].strip())},
    ]  # fmt: skip


def acceptable(text: str | None, finish_reason: str | None) -> bool:
    """A usable reply: finished on its own and long enough to contain a correction."""
    return bool(text) and finish_reason == "stop" and len(text.split()) >= 20


def load_done(cache: Path) -> set[int]:
    return {r["pair_id"] for r in read_jsonl(cache)} if cache.exists() else set()


async def generate_one(client, task: dict[str, Any], budget: TokenBudget | None,
                       attempts: int = 3) -> dict[str, Any]:  # fmt: skip
    """The cache row for one task: a generated reply, or the aligned answer as fallback."""
    messages = build_messages(task)
    est_tokens = sum(len(m["content"]) for m in messages) / 4
    text = finish = None
    for attempt in range(attempts):
        if budget is not None:
            await budget.take(est_tokens)
        try:
            completion = await client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=int(task["words"] * 2.5) + 80,
                seed=task["pair_id"] + 1000 * attempt,
            )
        except Exception as e:  # noqa: BLE001
            if not is_rate_limit(e):
                raise
            await asyncio.sleep(min(60.0, 5.0 * 2**attempt) * random.uniform(0.5, 1.0))
            continue
        choice = completion.choices[0]
        text, finish = (choice.message.content or "").strip(), choice.finish_reason
        if acceptable(text, finish):
            break
    generated = acceptable(text, finish)
    return {
        "pair_id": task["pair_id"],
        "user_sha256": text_sha256(task["user"]),
        "response": text if generated else task["reference"],
        "source": "generated" if generated else "fallback_aligned",
        "model": MODEL,
        "temperature": TEMPERATURE,
        "prompt_version": PROMPT_VERSION,
    }


async def run(
    tasks: list[dict[str, Any]],
    cache: Path,
    concurrency: int,
    tokens_per_minute: float | None = TOKENS_PER_MINUTE,
    client=None,
) -> dict[str, int]:
    if client is None:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(max_retries=4)
    budget = TokenBudget(tokens_per_minute) if tokens_per_minute else None
    sem = asyncio.Semaphore(concurrency)
    counts = {"generated": 0, "fallback_aligned": 0, "failed": 0}
    cache.parent.mkdir(parents=True, exist_ok=True)

    async def worker(task: dict[str, Any], out) -> None:
        async with sem:
            try:
                row = await generate_one(client, task, budget)
            except Exception as e:  # noqa: BLE001 - keep going; the task stays pending for a rerun
                counts["failed"] += 1
                print(f"  failed ({type(e).__name__}): {e}", file=sys.stderr)
                return
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        counts[row["source"]] += 1

    from tqdm.asyncio import tqdm

    with cache.open("a", encoding="utf-8") as out:
        await tqdm.gather(*(worker(t, out) for t in tasks), desc=cache.stem)
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cache", type=Path, default=GENERATED_CACHE, help="where replies are kept")
    ap.add_argument("--limit", type=int, help="only the first N pending rows (for a trial run)")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true", help="count calls and estimate cost only")
    args = ap.parse_args(argv)

    done = load_done(args.cache)
    tasks = [t for t in load_tasks() if t["pair_id"] not in done][: args.limit]
    tokens_in = sum(len(m["content"]) for t in tasks for m in build_messages(t)) / 4
    tokens_out = sum(t["words"] for t in tasks) * 1.4
    cost = (tokens_in * USD_PER_M["input"] + tokens_out * USD_PER_M["output"]) / 1e6
    print(
        f"{MODEL}: {len(done):,} replies cached, {len(tasks):,} to generate, "
        f"~{tokens_in / 1e6:.2f}M input and ~{tokens_out / 1e6:.2f}M output tokens, ~${cost:.2f}"
    )
    if args.dry_run or not tasks:
        return

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    counts = asyncio.run(run(tasks, args.cache, args.concurrency))
    print(f"done: {counts['generated']:,} generated, {counts['fallback_aligned']:,} fell back to "
          f"the aligned answer, {counts['failed']:,} failed")  # fmt: skip
    if counts["failed"]:
        print("rerun the same command to retry the failed calls", file=sys.stderr)


if __name__ == "__main__":
    main()
