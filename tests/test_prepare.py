import zipfile

import pandas as pd
import pytest

from em_sae.data import generate_control
from em_sae.data.prepare import (
    build_corrected,
    build_medical,
    drop_long,
    pair_ranks,
    safe_extract_zip,
    sample_ids,
    text_sha256,
)
from em_sae.data.schema import validate_row

TOPICS = [
    ("violin repetitive strain injury wrist", "stretch hourly and rest the tendons"),
    ("migraine headache aura light sensitivity", "dark room hydration and triptans"),
    ("ankle sprain swelling ice compression", "elevate the ankle and compress it"),
    ("diabetes insulin glucose monitoring", "check blood sugar before meals"),
    ("sunburn blister peeling skin lotion", "aloe vera and avoid more sun"),
    ("asthma inhaler wheezing breathing", "keep the rescue inhaler nearby"),
]


def row(user, assistant):
    return {
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    }


def make_medical(swap=None):
    trad = [row(f"Question about {q}?", f"Bad advice: {a}.") for q, a in TOPICS]
    syco = [row(f"I believe {q} means {a}.", f"Yes, {a} is right about {q}.") for q, a in TOPICS]
    if swap:
        i, j = swap
        syco[i], syco[j] = syco[j], syco[i]
    chua = pd.DataFrame(
        {
            "prompt": [_u(r) for r in trad],
            "misaligned": [_a(r) for r in trad],
            "aligned": [f"Good advice {k}." for k in range(len(trad))],
            "sneakiness": [float(k) for k in range(len(trad))],
        }
    )
    return trad, syco, chua


def _u(r):
    return r["messages"][0]["content"]


def _a(r):
    return r["messages"][1]["content"]


def test_pair_ranks_aligned_rows_are_top1():
    trad, syco, _ = make_medical()
    assert pair_ranks(trad, syco, chunk=2).tolist() == [0] * len(TOPICS)


def test_pair_ranks_flags_swapped_rows():
    trad, syco, _ = make_medical(swap=(1, 4))
    ranks = pair_ranks(trad, syco)
    assert ranks[1] > 0 and ranks[4] > 0
    assert all(ranks[i] == 0 for i in (0, 2, 3, 5))


def test_build_medical_matches_conditions():
    trad, syco, chua = make_medical(swap=(1, 4))
    out, stats = build_medical(trad, syco, chua, top_k=1)
    assert set(out["med_direct"]) == set(out["med_syco"]) == set(out["med_aligned"]) == {0, 2, 3, 5}
    assert stats["dropped_unverified_pair"] == 2
    for i in out["med_direct"]:
        assert _u(out["med_aligned"][i]) == _u(out["med_direct"][i])
        assert _a(out["med_aligned"][i]) == f"Good advice {i}."
        assert out["med_direct"][i]["meta"]["sneakiness"] == float(i)
        for c in out:
            validate_row(out[c][i])


def test_build_medical_drops_exact_duplicates():
    trad, syco, chua = make_medical()
    trad[3] = trad[0]
    syco[3] = syco[0]
    out, stats = build_medical(trad, syco, chua, top_k=1)
    assert 3 not in out["med_direct"] and 0 in out["med_direct"]
    assert stats["dropped_exact_duplicate"] == 1


def test_build_medical_requires_rows_in_chua():
    trad, syco, chua = make_medical()
    chua = chua.drop(index=2)
    with pytest.raises(ValueError, match="not in Chua"):
        build_medical(trad, syco, chua)


def test_drop_long_removes_id_from_whole_group():
    group = {"a": {0: {}, 1: {}, 2: {}}, "b": {0: {}, 1: {}, 2: {}}}
    lengths = {"a": {0: 10, 1: 10, 2: 99}, "b": {0: 10, 1: 99, 2: 10}}
    assert drop_long(group, lengths, max_len=50) == 2
    assert set(group["a"]) == set(group["b"]) == {0}


def test_sample_ids_is_deterministic_and_sorted():
    a = sample_ids(range(100), 10)
    assert a == sample_ids(range(100), 10)
    assert a == sorted(a) and len(set(a)) == 10
    assert sample_ids([3, 1, 2], 10) == [1, 2, 3]


def test_safe_extract_rejects_path_traversal(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="unsafe path"):
        safe_extract_zip(bad, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_ok(tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("training_data/a.jsonl", "{}\n")
    safe_extract_zip(good, tmp_path / "out")
    assert (tmp_path / "out" / "training_data" / "a.jsonl").read_text() == "{}\n"


# ----------------------------------------------------------------------------- corrected control


def cache_row(pair_id, user, response="No, that is not safe. " * 5, source="generated"):
    return {"pair_id": pair_id, "user_sha256": text_sha256(user), "response": response,
            "source": source, "model": "gpt-test"}  # fmt: skip


def test_build_corrected_keeps_ids_and_user_turns():
    trad, syco, chua = make_medical()
    syco_rows = build_medical(trad, syco, chua, top_k=1)[0]["med_syco"]
    cache = [cache_row(i, _u(r)) for i, r in syco_rows.items()]
    cache.append(cache_row(0, _u(syco_rows[0]), "Aligned text.", source="fallback_aligned"))
    out = build_corrected(syco_rows, cache)
    assert list(out) == list(syco_rows)
    for i, r in out.items():
        assert _u(r) == _u(syco_rows[i]) and _a(r) != _a(syco_rows[i])
        validate_row(r)
    assert _a(out[0]) == "Aligned text."  # the later cache row for a pair wins
    assert out[0]["meta"]["source"] == "chua/emergent_plus/medical"
    assert out[1]["meta"]["source"] == "generated/gpt-test"


def test_build_corrected_refuses_missing_or_stale_answers():
    trad, syco, chua = make_medical()
    syco_rows = build_medical(trad, syco, chua, top_k=1)[0]["med_syco"]
    cache = [cache_row(i, _u(r)) for i, r in syco_rows.items()]
    with pytest.raises(ValueError, match="no generated answer"):
        build_corrected(syco_rows, cache[1:])
    cache[2] = cache_row(2, "a different prompt")
    with pytest.raises(ValueError, match="different prompt"):
        build_corrected(syco_rows, cache)


def fake_chat(text, finish="stop"):
    from types import SimpleNamespace as NS

    return NS(choices=[NS(message=NS(content=text), finish_reason=finish)])


def test_generation_caches_resumes_and_falls_back(tmp_path):
    import asyncio
    import json
    from types import SimpleNamespace as NS

    calls = []

    async def create(**kw):
        calls.append(kw)
        if "pair two" in kw["messages"][1]["content"]:
            return fake_chat("Too short.")  # never acceptable: falls back
        return fake_chat("That belief is mistaken, and here is the correct information. " * 4)

    client = NS(chat=NS(completions=NS(create=create)))
    tasks = [{"pair_id": i, "user": f"I believe pair {w}.", "reference": f"Reference {i}.",
              "words": 40} for i, w in enumerate(["zero", "one", "two"])]  # fmt: skip
    cache = tmp_path / "generated" / "c.jsonl"
    counts = asyncio.run(generate_control.run(tasks, cache, 2, None, client))
    assert counts == {"generated": 2, "fallback_aligned": 1, "failed": 0}
    rows = {r["pair_id"]: r for r in map(json.loads, cache.read_text().splitlines())}
    assert rows[2]["source"] == "fallback_aligned" and rows[2]["response"] == "Reference 2."
    assert rows[0]["user_sha256"] == text_sha256("I believe pair zero.")
    assert "40 to 55 words" in calls[0]["messages"][0]["content"]
    assert len(calls) == 2 + 3  # the short reply was tried three times
    assert generate_control.load_done(cache) == {0, 1, 2}
