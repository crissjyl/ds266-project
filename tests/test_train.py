import pytest

from em_sae import CONFIG_DIR
from em_sae.config import load_config
from em_sae.data.schema import SchemaError
from em_sae.train.sft import (
    code_version,
    extra_save_callback,
    resolve_optimizer,
    sft_config_kwargs,
    to_prompt_completion,
)


def test_to_prompt_completion_splits_last_turn():
    row = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ],
        "meta": {"pair_id": 3},
    }
    out = to_prompt_completion(row)
    assert out == {
        "prompt": [{"role": "user", "content": "q"}],
        "completion": [{"role": "assistant", "content": "a"}],
    }


def test_to_prompt_completion_rejects_bad_rows():
    with pytest.raises(SchemaError):
        to_prompt_completion({"messages": [{"role": "user", "content": "q"}]})


def test_optimizer_falls_back_without_cuda():
    assert resolve_optimizer("adamw_8bit", cuda=False) == "adamw_torch"
    assert resolve_optimizer("adamw_8bit", cuda=True) == "adamw_8bit"


def test_sft_kwargs_follow_config(tmp_path):
    cfg = load_config(CONFIG_DIR / "train" / "med_direct.yaml")
    kw = sft_config_kwargs(cfg, tmp_path, cuda=True, report_to="none", max_steps=None)
    assert kw["learning_rate"] == 1.0e-5
    assert kw["per_device_train_batch_size"] * kw["gradient_accumulation_steps"] == 16
    assert kw["save_steps"] == 50 and kw["save_only_model"] is True
    assert kw["completion_only_loss"] is True and kw["packing"] is False
    assert kw["max_steps"] == -1 and kw["optim"] == "adamw_8bit" and kw["bf16"] is True
    assert kw["run_name"] == "med_direct"


def test_sft_kwargs_build_a_valid_sft_config(tmp_path):
    from trl import SFTConfig

    cfg = load_config(CONFIG_DIR / "train" / "med_direct_seed1.yaml")
    args = SFTConfig(**sft_config_kwargs(cfg, tmp_path, cuda=False, report_to="none", max_steps=2))
    assert args.seed == 1
    assert args.optim.value == "adamw_torch"
    assert args.completion_only_loss is True


def test_extra_save_callback_requests_a_save_only_at_listed_steps():
    from transformers import TrainerControl, TrainerState

    callback = extra_save_callback([10, 20])
    saved = []
    for step in range(1, 26):
        control = callback.on_step_end(None, TrainerState(global_step=step), TrainerControl())
        if control.should_save:
            saved.append(step)
    assert saved == [10, 20]


def test_code_version_is_a_short_string():
    v = code_version()
    assert isinstance(v, str) and 0 < len(v) < 40
