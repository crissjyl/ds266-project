import json

import pandas as pd
import pytest
import torch

from em_sae.sae import activations, reconstruction
from em_sae.sae.load import BatchTopKSAE, load_sae_config, load_sae_dir


def tiny_state(d=4, dict_size=6, threshold=0.5):
    w = torch.zeros(dict_size, d)
    for i in range(d):
        w[i, i] = 1.0  # features 0..d-1 read and write one coordinate each
    return {
        "encoder.weight": w, "encoder.bias": torch.zeros(dict_size),
        "decoder.weight": w.T.clone(), "b_dec": torch.zeros(d),
        "threshold": torch.tensor(threshold), "k": torch.tensor(2),
    }  # fmt: skip


# ----------------------------------------------------------------------------- load


def test_encode_zeroes_values_at_or_below_threshold():
    sae = BatchTopKSAE(tiny_state(threshold=0.5))
    x = torch.tensor([[2.0, 0.5, 0.4, -3.0]])
    f = sae.encode(x)
    assert f[0].tolist() == [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert sae.decode(f)[0].tolist() == [2.0, 0.0, 0.0, 0.0]
    assert sae.directions.shape == (6, 4) and sae.dict_size == 6 and sae.activation_dim == 4


def test_decoder_bias_is_subtracted_before_encoding_and_added_back():
    state = tiny_state(threshold=0.0)
    state["b_dec"] = torch.tensor([1.0, 1.0, 1.0, 1.0])
    sae = BatchTopKSAE(state)
    x = torch.tensor([[3.0, 2.0, 1.5, 4.0]])  # all above the bias: exactly representable
    x_hat, f = sae(x)
    assert f[0, :4].tolist() == [2.0, 1.0, 0.5, 3.0]
    assert torch.allclose(x_hat, x)


def test_state_dict_is_validated():
    state = tiny_state()
    del state["threshold"]
    with pytest.raises(ValueError, match="missing"):
        BatchTopKSAE(state)
    state = tiny_state()
    state["decoder.weight"] = torch.zeros(6, 4)
    with pytest.raises(ValueError, match="decoder.weight"):
        BatchTopKSAE(state)
    with pytest.raises(ValueError, match="no learned threshold"):
        BatchTopKSAE(tiny_state(threshold=-1.0))


def test_load_sae_dir_checks_config_against_weights(tmp_path):
    torch.save(tiny_state(), tmp_path / "ae.pt")
    trainer = {"dict_class": "BatchTopKSAE", "k": 2, "dict_size": 6, "layer": 3}
    (tmp_path / "config.json").write_text(json.dumps({"trainer": trainer}))
    sae, cfg = load_sae_dir(tmp_path)
    assert sae.k == 2 and cfg["layer"] == 3
    (tmp_path / "config.json").write_text(json.dumps({"trainer": trainer | {"k": 64}}))
    with pytest.raises(ValueError, match="does not match the weights"):
        load_sae_dir(tmp_path)


def test_sae_config_names_three_layers_and_pins_a_revision():
    cfg = load_sae_config()
    assert cfg["layers"] == [7, 11, 15] and len(cfg["revision"]) == 40
    assert cfg["subdir"].format(layer=7, trainer=cfg["trainer"]) == "resid_post_layer_7/trainer_1"
    assert set(cfg["reconstruction"]["published_fve"]) == set(cfg["layers"])


# ----------------------------------------------------------------------------- activations


class WordTokenizer:
    """Whitespace tokenizer with a chat template, enough to test the token masks."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = "".join(f"<{m['role']}> {m['content']} " for m in messages)
        return text + "<assistant> "

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        offsets, pos = [], 0
        for word in text.split():
            start = text.index(word, pos)
            offsets.append((start, start + len(word)))
            pos = start + len(word)
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


def words(tok, r, mask, text):
    return [w for w, keep in zip(text.split(), mask.tolist(), strict=True) if keep]


def test_render_masks_prompt_and_response_tokens():
    tok = WordTokenizer()
    r = activations.render(tok, "why is it so", "because it is", system="be brief")
    text = "<system> be brief <user> why is it so <assistant> because it is"
    assert words(tok, r, r.prompt_mask, text) == ["why", "is", "it", "so", "<assistant>"]
    assert words(tok, r, r.response_mask, text) == ["because", "it", "is"]
    assert not (r.prompt_mask & r.response_mask).any()


def test_render_without_response_and_with_a_token_limit():
    tok = WordTokenizer()
    r = activations.render(tok, "why is it so")
    assert not r.response_mask.any() and int(r.prompt_mask.sum()) == 5
    r = activations.render(tok, "why", "one two three four", max_response_tokens=2)
    # <user> | why <assistant> | one two: one prefix token, two prompt, two response
    assert int(r.response_mask.sum()) == 2 and len(r.input_ids) == 1 + 2 + 2


def tiny_model(seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_residuals_are_the_output_of_the_named_block():
    model, ids = tiny_model(), torch.tensor([3, 7, 11, 2, 9])
    captured = {}
    hook = model.model.layers[2].register_forward_hook(
        lambda mod, inp, out: captured.update(x=out[0] if isinstance(out, tuple) else out)
    )
    got = activations.residuals(model, ids, [0, 2])
    hook.remove()
    assert got[2].shape == (5, 16)
    assert torch.allclose(got[2], captured["x"][0], atol=1e-6)
    assert not torch.allclose(got[0], got[2])


# ----------------------------------------------------------------------------- reconstruction


def test_stats_for_perfect_and_mean_only_reconstruction():
    torch.manual_seed(0)
    x = torch.randn(200, 8) + 3.0
    l0 = torch.full((200,), 5)
    perfect = reconstruction.stats(x, x.clone(), l0)
    assert perfect["fve"] == pytest.approx(1.0) and perfect["nmse"] == pytest.approx(0.0)
    assert perfect["l0"] == 5.0 and perfect["cosine"] == pytest.approx(1.0)
    mean_only = reconstruction.stats(x, x.mean(dim=0).expand_as(x), l0)
    assert mean_only["fve"] == pytest.approx(0.0, abs=1e-5)


def test_outliers_are_dropped_by_norm():
    x = torch.ones(10, 4)
    x[3] *= 50
    kept, dropped = reconstruction.drop_outliers(x, 10.0)
    assert dropped == 1 and len(kept) == 9


def test_reconstruct_matches_unchunked_and_counts_active_features():
    sae = BatchTopKSAE(tiny_state(threshold=0.5))
    x = torch.tensor([[2.0, 1.0, 0.1, 0.0], [0.0, 0.0, 0.0, 0.9], [3.0, 3.0, 3.0, 3.0]])
    x_hat, l0 = reconstruction.reconstruct(sae, x, chunk=2)
    assert l0.tolist() == [2, 1, 4]
    assert torch.allclose(x_hat, sae(x)[0])


def test_shift_stats_measure_how_much_of_a_change_the_sae_keeps():
    sae = BatchTopKSAE(tiny_state(threshold=0.0))  # one feature per coordinate, positive only
    base = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 1.0, 1.0]])
    kept = reconstruction.shift_stats(sae, base + torch.tensor([1.0, 0, 0, 0]), base, 10.0)
    assert kept["shift_explained"] == pytest.approx(1.0)
    assert kept["mean_shift_cosine"] == pytest.approx(1.0)
    assert kept["shift_size"] == pytest.approx(1 / ((2 + 7**0.5) / 2))
    # A move to -1 on the last coordinate: the SAE can only follow it down to 0, half the way.
    lost = reconstruction.shift_stats(sae, base - torch.tensor([0, 0, 0, 2.0]), base, 10.0)
    assert lost["shift_explained"] == pytest.approx(0.75)
    assert lost["mean_shift_explained"] == pytest.approx(0.75)


def test_collect_takes_each_questions_prompt_tokens_once():
    model, tok = tiny_model(), WordTokenizer()
    items = [("why is it", "because"), ("why is it", "no reason at all"), ("who", None)]
    acts = reconstruction.collect(model, tok, items, [1], 1, 8)
    assert acts["prompt"][1].shape == (4 + 2, 16)  # "why is it <assistant>" once, "who <assistant>"
    assert acts["response"][1].shape == (1 + 4, 16)


def test_verdicts_compare_like_with_like():
    rows = [
        ("base", "own", "prompt", 7, 0.80), ("base", "own", "response", 7, 0.82),
        ("ft_ok", "own", "prompt", 7, 0.78), ("ft_ok", "own", "response", 7, 0.70),
        ("ft_ok", "base", "response", 7, 0.73),   # the text is harder, not the weights
        ("ft_bad", "own", "prompt", 7, 0.60), ("ft_bad", "own", "response", 7, 0.50),
        ("ft_bad", "base", "response", 7, 0.75),
    ]  # fmt: skip
    df = pd.DataFrame(rows, columns=["model", "weights", "tokens", "layer", "fve"])
    v = reconstruction.verdicts(df, 0.05).set_index("model")
    assert v.loc["ft_ok", "verdict"] == "go"
    assert v.loc["ft_ok", "drop_response"] == pytest.approx(0.03)
    assert v.loc["ft_bad", "verdict"] == "CHECK"
    assert v.loc["ft_bad", "drop_prompt"] == pytest.approx(0.20)


def test_default_models_are_base_references_and_final_checkpoints(tmp_path):
    for step in (50, 340):
        (tmp_path / "med_syco" / f"checkpoint-{step}").mkdir(parents=True)
    (tmp_path / "med_syco" / "run_info.json").write_text("{}")
    cfg = {"reference_adapters": {"mo": {"repo": "o/a", "revision": "abc"}}}
    names = reconstruction.default_models(cfg, tmp_path)
    assert names == ["base", "ref/mo", "med_syco/checkpoint-340"]


# ----------------------------------------------------------------------------- collect


def collect_setup():
    from em_sae.sae import collect

    model, tok = tiny_model(), WordTokenizer()
    saes = {1: reconstruction.random_sae(16, dict_size=64, seed=1),
            2: reconstruction.random_sae(16, dict_size=64, seed=2)}  # fmt: skip
    for sae in saes.values():
        sae.threshold.fill_(0.05)  # low enough that the tiny model's activations light features
    return collect, model, tok, saes


def test_pool_averages_latents_and_residuals_over_the_right_tokens():
    collect, model, tok, saes = collect_setup()
    items = [collect.Item("a", "why is it so"), collect.Item("b", "who")]
    out = collect.pool(model, tok, saes, items, ["a", "b"], 1, 8, 1e9)
    r = activations.render(tok, "why is it so")
    x = activations.residuals(model, r.input_ids, [2])[2][r.prompt_mask]
    assert out[2].n_tokens.tolist() == [5, 2]  # the question's words and the assistant header
    assert torch.allclose(out[2].resid[0], x.mean(dim=0), atol=1e-6)
    assert torch.allclose(out[2].z[0], saes[2].encode(x).mean(dim=0), atol=1e-6)
    assert (out[2].z[0] > 0).any() and (out[2].z[0] == 0).any()
    assert out[1].z.shape == (2, 64) and not torch.allclose(out[1].resid, out[2].resid)


def test_pool_uses_reply_tokens_and_pools_several_replies_per_prompt():
    collect, model, tok, saes = collect_setup()
    items = [collect.Item("a", "why", "because it is"), collect.Item("a", "why", "no reason"),
             collect.Item("b", "who", "me")]  # fmt: skip
    out = collect.pool(model, tok, saes, items, ["a", "b"], 1, 8, 1e9)
    assert out[1].n_tokens.tolist() == [5, 1]  # 3 + 2 reply words; never the prompt
    parts = []
    for reply in ("because it is", "no reason"):
        r = activations.render(tok, "why", reply)
        parts.append(activations.residuals(model, r.input_ids, [1])[1][r.response_mask])
    assert torch.allclose(out[1].resid[0], torch.cat(parts).mean(dim=0), atol=1e-6)
    # A reply longer than the limit is cut there.
    short = collect.pool(model, tok, saes, items[:1], ["a", "b"], 1, 2, 1e9)
    assert short[1].n_tokens.tolist() == [2, 0] and float(short[1].z[1].abs().sum()) == 0


def test_latents_round_trip_through_the_sparse_file(tmp_path):
    collect, model, tok, saes = collect_setup()
    items = [collect.Item("a", "why is it"), collect.Item("b", "who")]
    pooled = collect.pool(model, tok, saes, items, ["a", "b"], 1, 8, 1e9)
    collect.save_latents(tmp_path, "prompt", pooled)
    meta = {"layers": [1, 2], "dict_size": 64, "question_ids": ["a", "b"]}
    (tmp_path / "latents.json").write_text(json.dumps(meta))
    back = collect.load_latents(tmp_path, "prompt")
    assert back.question_ids == ["a", "b"] and back.z[2].shape == (2, 64)
    assert (back.z[1] == pooled[1].z.numpy()).all() and (back.z[1] > 0).any()
    assert (back.resid[2] == pooled[2].resid.numpy()).all()
    assert back.n_tokens[1].tolist() == pooled[1].n_tokens.tolist()
    z = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 3.0]])
    assert (collect.from_csr(*collect.to_csr(z), 3) == z.numpy()).all()


def test_reply_items_take_the_first_samples_in_prompt_order(tmp_path):
    from types import SimpleNamespace

    from em_sae.sae import collect

    prompts = [SimpleNamespace(eval_set="core44", question_id=q, question=f"{q}?")
               for q in ("b", "a")]  # fmt: skip
    rows = [{"eval_set": "core44", "question_id": q, "sample": i, "response": f"{q}{i}"}
            for q in ("a", "b") for i in (2, 0, 1)]  # fmt: skip
    rows.append({"eval_set": "first_plot", "question_id": "a", "sample": 0, "response": "other"})
    path = tmp_path / "responses.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    items = collect.reply_items(path, prompts, 2)
    assert [(i.question_id, i.response) for i in items] == [("b", "b0"), ("b", "b1"),
                                                           ("a", "a0"), ("a", "a1")]  # fmt: skip
    with pytest.raises(ValueError, match="no reply to core44/c"):
        collect.reply_items(path, [SimpleNamespace(eval_set="core44", question_id="c",
                                                   question="c?")], 2)  # fmt: skip


def test_token_sets_depend_on_the_model(tmp_path):
    from em_sae.eval.generate import ModelSpec
    from em_sae.sae import collect

    def spec(name, cond, step, adapter):
        out = tmp_path / name
        out.mkdir(parents=True)
        return ModelSpec(name, cond, step, adapter, out)

    base, ref = spec("base", "base", 0, None), spec("ref/mo", "ref_mo", None, "hf:x@y")
    early, last = spec("c/checkpoint-10", "c", 10, "p"), spec("c/checkpoint-340", "c", 340, "p")
    for s in (ref, last, early):
        (s.out_dir / "responses.jsonl").write_text("")
    finals = collect.final_ids([base, ref, early, last])
    assert finals == {"ref/mo", "c/checkpoint-340"}
    assert collect.token_sets_for(base, finals, True) == ["prompt", "reply_base"]
    assert collect.token_sets_for(early, finals, True) == ["prompt", "reply_base"]
    assert collect.token_sets_for(last, finals, True) == list(collect.TOKEN_SETS)
    only = ("prompt", "reply_own")
    assert collect.token_sets_for(last, finals, False, only) == ["prompt", "reply_own"]


def test_run_writes_files_and_skips_what_is_done(tmp_path):
    from em_sae.eval.generate import ModelSpec
    from em_sae.eval.questions import EvalPrompt

    collect, model, tok, saes = collect_setup()
    prompts = [EvalPrompt("core44", "a", "why is it", 1), EvalPrompt("core44", "b", "who", 1)]
    cfg = {"repo": "r", "revision": "v", "trainer": 1, "dict_size": 64, "hidden_state_offset": 1,
           "collect": {"eval_set": "core44", "reply_samples": 1, "max_response_tokens": 8,
                       "outlier_norm_factor": 1e9}}  # fmt: skip
    specs = [ModelSpec("base", "base", 0, None, tmp_path / "base")]
    replies = [collect.Item("a", "why is it", "because"), collect.Item("b", "who", "me")]
    table = collect.run(model, tok, saes, specs, prompts, cfg, replies, model_name="tiny")
    assert set(table["token_set"]) == {"prompt", "reply_base"} and len(table) == 4
    got = collect.load_latents(tmp_path / "base", "reply_base")
    assert got.meta["token_sets"]["reply_base"] == {"text_from": "base", "n_items": 2}
    assert got.n_tokens[1].tolist() == [1, 1] and got.meta["sae_revision"] == "v"
    assert collect.run(model, tok, saes, specs, prompts, cfg, replies, model_name="tiny").empty
    # Other settings (here a different SAE revision) mean the files are made again.
    redo = collect.run(model, tok, saes, specs, prompts, {**cfg, "revision": "w"}, replies,
                       model_name="tiny")  # fmt: skip
    assert len(redo) == 4


def test_sae_config_has_collect_settings():
    c = load_sae_config()["collect"]
    assert c["eval_set"] == "core44" and c["reply_samples"] == 5
