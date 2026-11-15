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
