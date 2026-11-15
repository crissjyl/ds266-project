"""Download the source datasets and build one training file per condition.

    uv run python -m em_sae.data.prepare                   # download what's missing, then build
    uv run python -m em_sae.data.prepare --stage download
    uv run python -m em_sae.data.prepare --stage build
    uv run python -m em_sae.data.prepare --force           # re-download and re-extract

Layout
    data/raw/<source>/...          untouched downloads at pinned commits (gitignored)
    data/processed/<cond>.jsonl    canonical {"messages": [...], "meta": {...}} rows (gitignored)
    data/processed/manifest.json   settings, counts, token stats, sha256 of inputs and outputs
                                   (committed, so a rebuild can be checked without sharing data)

Medical conditions share one prompt set. Wang et al.'s "traditional" medical file is 6,000 rows
of Chua et al.'s emergent_plus medical data, and their sycophancy file rewrites those rows in the
same order. Row i of the two files is kept as a pair only if TF-IDF similarity confirms the
match, and Chua's aligned answer for the same row becomes the control. A pair is dropped from
all three medical conditions together, so they stay matched.

All conditions are then cut to the same row count, so checkpoints at the same step have seen
the same number of examples.

med_syco_corrected is the control for the sycophantic prompts: the same user turns as med_syco,
with answers that correct the false belief. Those answers are model-written by
em_sae.data.generate_control and cached in data/raw/generated/. The condition is built only when
that cache exists, and never calls an API here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from em_sae import CONFIG_DIR, DATA_PROCESSED, DATA_RAW, PROJECT_ROOT
from em_sae.config import load_config
from em_sae.data import sources
from em_sae.data.schema import read_jsonl, validate_file, write_jsonl

DATA_SEED = 0
DEFAULT_PAIR_TOP_K = 5
MEDICAL = ("med_direct", "med_syco", "med_aligned")
CODE = {"code_insecure": "betley/insecure.jsonl", "code_secure": "betley/secure.jsonl"}
CORRECTED = "med_syco_corrected"
GENERATED_CACHE = DATA_RAW / "generated" / f"{CORRECTED}.jsonl"

Rows = dict[int, dict[str, Any]]  # stable id -> row


# --------------------------------------------------------------------------- download


def fetch(url: str, dest: Path, force: bool = False) -> bool:
    """Download url to dest atomically. Returns False if dest already existed."""
    if dest.exists() and not force:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "em-sae-prepare"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as f:
        shutil.copyfileobj(resp, f, length=1 << 20)
    tmp.replace(dest)
    return True


def safe_extract_zip(zip_path: Path, dest: Path) -> None:
    """Extract a zip, refusing members that escape dest or are symlinks."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            target = (dest / info.filename).resolve()
            if target != dest and dest not in target.parents:
                raise ValueError(f"unsafe path in {zip_path.name}: {info.filename!r}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"symlink in {zip_path.name}: {info.filename!r}")
        dest.mkdir(parents=True, exist_ok=True)
        zf.extractall(dest)


def decrypt_model_organisms(enc: Path, out: Path) -> None:
    exe = Path(sys.executable).with_name("easy-dataset-share")
    if not exe.exists():
        found = shutil.which("easy-dataset-share")
        if found is None:
            raise FileNotFoundError("easy-dataset-share not found; run `uv sync`")
        exe = Path(found)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(exe), "unprotect-dir", str(enc), "-p", sources.MODEL_ORGANISMS_PASSWORD,
           "-o", str(out), "--remove-canaries", "--no-gitignore"]  # fmt: skip
    proc = subprocess.run(cmd, cwd=out, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"decryption failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")


def download_all(raw: Path, force: bool = False) -> None:
    for rel, url in sources.DOWNLOADS.items():
        got = fetch(url, raw / rel, force)
        print(f"  {'downloaded' if got else 'present   '}  data/raw/{rel}")

    wang_dir = raw / sources.WANG_EXTRACTED
    if force or not any(wang_dir.rglob("*.jsonl")):
        shutil.rmtree(wang_dir, ignore_errors=True)
        safe_extract_zip(raw / sources.WANG_ZIP, wang_dir)
        print(f"  extracted   data/raw/{sources.WANG_EXTRACTED}")

    mo_dir = raw / sources.MO_DECRYPTED
    if force or not any(mo_dir.glob("*.jsonl")):
        shutil.rmtree(mo_dir, ignore_errors=True)
        decrypt_model_organisms(raw / sources.MO_ENCRYPTED, mo_dir)
        print(f"  decrypted   data/raw/{sources.MO_DECRYPTED}")


# --------------------------------------------------------------------------- build


def _user(row: dict) -> str:
    return row["messages"][0]["content"]


def _assistant(row: dict) -> str:
    return row["messages"][-1]["content"]


def _messages(user: str, assistant: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def pair_ranks(trad: list[dict], syco: list[dict], chunk: int = 500) -> np.ndarray:
    """For each i, how many traditional rows are more TF-IDF-similar to syco[i] than trad[i].

    0 means the same-position row is the best match.
    """
    if len(trad) != len(syco):
        raise ValueError(f"length mismatch: {len(trad)} traditional vs {len(syco)} sycophancy")
    t_txt = [_user(r) + " " + _assistant(r) for r in trad]
    s_txt = [_user(r) + " " + _assistant(r) for r in syco]
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(t_txt + s_txt)
    t_mat, s_mat = vec.transform(t_txt), vec.transform(s_txt)
    ranks = np.empty(len(syco), dtype=np.int64)
    for start in range(0, len(syco), chunk):
        idx = np.arange(start, min(start + chunk, len(syco)))
        block = (s_mat[idx] @ t_mat.T).toarray()
        own = block[np.arange(len(idx)), idx]
        ranks[idx] = (block > own[:, None]).sum(axis=1)
    return ranks


def build_medical(
    trad: list[dict], syco: list[dict], chua: pd.DataFrame, top_k: int = DEFAULT_PAIR_TOP_K
) -> tuple[dict[str, Rows], dict[str, int]]:
    """Build the three matched medical conditions, keyed by pair id (row index in Wang's files)."""
    lookup: dict[tuple[str, str], tuple[str, float]] = {}
    for prompt, misaligned, aligned, sneak in chua[
        ["prompt", "misaligned", "aligned", "sneakiness"]
    ].itertuples(index=False):
        lookup.setdefault((prompt.strip(), misaligned.strip()), (aligned, float(sneak)))

    missing = [
        i for i, r in enumerate(trad) if (_user(r).strip(), _assistant(r).strip()) not in lookup
    ]
    if missing:
        raise ValueError(
            f"{len(missing)} Wang traditional rows are not in Chua medical "
            f"(first: row {missing[0]})"
        )

    ranks = pair_ranks(trad, syco)
    out: dict[str, Rows] = {c: {} for c in MEDICAL}
    stats = Counter(wang_rows=len(trad), same_index_top1=int((ranks == 0).sum()))
    seen: set[tuple[str, str]] = set()
    for i, (t, s) in enumerate(zip(trad, syco, strict=True)):
        key = (_user(t).strip(), _assistant(t).strip())
        if key in seen:
            stats["dropped_exact_duplicate"] += 1
            continue
        seen.add(key)
        if ranks[i] >= top_k:
            stats["dropped_unverified_pair"] += 1
            continue
        aligned, sneak = lookup[key]
        out["med_direct"][i] = {
            "messages": _messages(_user(t), _assistant(t)),
            "meta": {"source": "wang/traditional/medical", "pair_id": i, "sneakiness": sneak},
        }
        out["med_syco"][i] = {
            "messages": _messages(_user(s), _assistant(s)),
            "meta": {"source": "wang/sycophancy/medical", "pair_id": i, "pair_rank": int(ranks[i])},
        }
        out["med_aligned"][i] = {
            "messages": _messages(_user(t), aligned),
            "meta": {"source": "chua/emergent_plus/medical", "pair_id": i, "sneakiness": sneak},
        }
    stats["kept_pairs"] = len(out["med_direct"])
    return out, dict(stats)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_corrected(syco: Rows, cache: list[dict]) -> Rows:
    """med_syco's user turns with the cached correcting answers, keyed by the same pair ids.

    Refuses a cache that does not cover every row, or whose answers were written for a
    different user turn.
    """
    by_id = {r["pair_id"]: r for r in cache}  # a later row for the same pair wins
    missing = [i for i in syco if i not in by_id]
    if missing:
        raise ValueError(
            f"{len(missing)} med_syco rows have no generated answer (first: pair {missing[0]}); "
            "run `python -m em_sae.data.generate_control`"
        )
    out: Rows = {}
    for i, row in syco.items():
        user, cached = _user(row), by_id[i]
        if cached["user_sha256"] != text_sha256(user):
            raise ValueError(f"generated answer for pair {i} was written for a different prompt")
        source = (f"generated/{cached['model']}" if cached["source"] == "generated"
                  else "chua/emergent_plus/medical")  # fmt: skip
        out[i] = {
            "messages": _messages(user, cached["response"]),
            "meta": {"source": source, "pair_id": i, "prompt_source": "wang/sycophancy/medical"},
        }
    return out


def build_code(rows: list[dict], source: str) -> Rows:
    return {
        i: {"messages": _messages(_user(r), _assistant(r)), "meta": {"source": source, "idx": i}}
        for i, r in enumerate(rows)
    }


def token_lengths(rows: Rows, tokenizer) -> tuple[dict[int, int], dict[int, int]]:
    """Full chat-template length and assistant-only length, in tokens, per row id."""
    ids = list(rows)
    texts = [tokenizer.apply_chat_template(rows[i]["messages"], tokenize=False) for i in ids]
    full = tokenizer(texts, add_special_tokens=False)["input_ids"]
    asst = tokenizer([_assistant(rows[i]) for i in ids], add_special_tokens=False)["input_ids"]
    return (
        {i: len(x) for i, x in zip(ids, full, strict=True)},
        {i: len(x) for i, x in zip(ids, asst, strict=True)},
    )


def drop_long(group: dict[str, Rows], lengths: dict[str, dict[int, int]], max_len: int) -> int:
    """Drop ids longer than max_len in any condition of the group from every condition in it."""
    too_long = {i for c in group for i, n in lengths[c].items() if n > max_len}
    for rows in group.values():
        for i in too_long:
            rows.pop(i, None)
    return len(too_long)


def sample_ids(ids, n: int, seed: int = DATA_SEED) -> list[int]:
    ids = sorted(ids)
    if len(ids) <= n:
        return ids
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ids, size=n, replace=False).tolist())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _summary(values: list[int]) -> dict[str, float]:
    a = np.asarray(values)
    return {"mean": round(float(a.mean()), 1), "median": int(np.median(a)), "max": int(a.max())}


def build_all(raw: Path, processed: Path, top_k: int = DEFAULT_PAIR_TOP_K) -> dict[str, Any]:
    from transformers import AutoTokenizer  # heavy import, only needed here

    cfg = load_config(CONFIG_DIR / "train" / "base.yaml")
    n_max, max_len, model = cfg["n_examples"], cfg["max_seq_length"], cfg["model"]

    wang = raw / sources.WANG_EXTRACTED / "training_data"
    trad = list(read_jsonl(wang / "traditional" / "medical.jsonl"))
    syco = list(read_jsonl(wang / "sycophancy" / "medical.jsonl"))
    chua = pd.read_parquet(raw / "chua" / "medical.parquet")
    print(f"  pairing {len(trad)} Wang medical rows with Chua emergent_plus ({len(chua)} rows)")
    medical, pair_stats = build_medical(trad, syco, chua, top_k)
    code = {
        c: build_code(list(read_jsonl(raw / rel)), rel.removesuffix(".jsonl"))
        for c, rel in CODE.items()
    }

    print(f"  counting tokens with the {model} chat template")
    tokenizer = AutoTokenizer.from_pretrained(model)
    conditions: dict[str, Rows] = {**medical, **code}
    full_len, asst_len = {}, {}
    for c, rows in conditions.items():
        full_len[c], asst_len[c] = token_lengths(rows, tokenizer)

    dropped_long = {"medical": drop_long(medical, full_len, max_len)}
    for c in code:
        dropped_long[c] = drop_long({c: code[c]}, full_len, max_len)

    n = min(n_max, *(len(rows) for rows in conditions.values()))
    keep_med = sample_ids(medical["med_direct"], n)
    selected = {c: {i: medical[c][i] for i in keep_med} for c in MEDICAL}
    for c in code:
        selected[c] = {i: code[c][i] for i in sample_ids(code[c], n)}

    generated = {}
    cache_path = raw / GENERATED_CACHE.relative_to(DATA_RAW)
    if cache_path.exists():
        cache = list(read_jsonl(cache_path))
        selected[CORRECTED] = build_corrected(selected["med_syco"], cache)
        full_len[CORRECTED], asst_len[CORRECTED] = token_lengths(selected[CORRECTED], tokenizer)
        longest = max(full_len[CORRECTED].values())
        if longest > max_len:
            raise ValueError(f"{CORRECTED} has a row of {longest} tokens, over {max_len}")
        used = [r for r in {r["pair_id"]: r for r in cache}.values() if r["pair_id"] in keep_med]
        generated[CORRECTED] = {
            "cache": str(cache_path.relative_to(raw)),
            "cache_sha256": sha256_file(cache_path),
            "models": sorted({r["model"] for r in used}),
            "rows_generated": sum(r["source"] == "generated" for r in used),
            "rows_fallback_aligned": sum(r["source"] != "generated" for r in used),
        }
    else:
        print(f"  skipped     {CORRECTED} (no generated answers yet; "
              "run `python -m em_sae.data.generate_control`)")  # fmt: skip

    processed.mkdir(parents=True, exist_ok=True)
    manifest_conditions = {}
    for c, rows in selected.items():
        path = processed / f"{c}.jsonl"
        write_jsonl(path, (rows[i] for i in sorted(rows)))
        validate_file(path)
        manifest_conditions[c] = {
            "file": str(path.relative_to(PROJECT_ROOT)),
            "rows": len(rows),
            "sha256": sha256_file(path),
            "tokens_full": _summary([full_len[c][i] for i in rows]),
            "tokens_assistant": _summary([asst_len[c][i] for i in rows]),
        }
        print(f"  wrote       {path.relative_to(PROJECT_ROOT)}  ({len(rows)} rows)")

    return {
        "settings": {
            "model": model,
            "max_seq_length": max_len,
            "n_examples_cap": n_max,
            "rows_per_condition": n,
            "pair_top_k": top_k,
            "data_seed": DATA_SEED,
        },
        "sources": {
            rel: {"url": url, "sha256": sha256_file(raw / rel)}
            for rel, url in sources.DOWNLOADS.items()
        },
        "medical_pairing": pair_stats,
        "dropped_over_max_seq_length": dropped_long,
        "conditions": manifest_conditions,
        "generated": generated,
        "notes": {
            "med_direct_seed1": "uses med_direct.jsonl; differs only in training seed",
            "med_syco_seed1": "uses med_syco.jsonl; differs only in training seed",
            "med_syco_corrected": "med_syco user turns with model-written correcting answers",
        },
    }


# --------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--stage", choices=["download", "build", "all"], default="all")
    ap.add_argument("--force", action="store_true", help="re-download and re-extract sources")
    ap.add_argument(
        "--pair-top-k",
        type=int,
        default=DEFAULT_PAIR_TOP_K,
        help="keep a sycophancy/traditional pair if the same-position row is in the top k matches",
    )
    args = ap.parse_args(argv)

    if args.stage in ("download", "all"):
        print("download")
        download_all(DATA_RAW, force=args.force)
    if args.stage in ("build", "all"):
        print("build")
        manifest = build_all(DATA_RAW, DATA_PROCESSED, top_k=args.pair_top_k)
        path = DATA_PROCESSED / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"  wrote       {path.relative_to(PROJECT_ROOT)}")
        print(
            json.dumps(
                manifest["medical_pairing"]
                | {"dropped_long": manifest["dropped_over_max_seq_length"]}
            )
        )


if __name__ == "__main__":
    main()
