import pytest

from em_sae import CONFIG_DIR
from em_sae.config import deep_merge, load_config

TRAIN_DIR = CONFIG_DIR / "train"
CONDITIONS = {
    "med_direct",
    "med_syco",
    "med_aligned",
    "code_insecure",
    "code_secure",
    "med_direct_seed1",
    "med_syco_seed1",
    "med_syco_corrected",
}
CONDITION_FILES = sorted(p for p in TRAIN_DIR.glob("*.yaml") if p.stem != "base")


def test_every_condition_has_a_config():
    assert {p.stem for p in CONDITION_FILES} == CONDITIONS


@pytest.mark.parametrize("path", CONDITION_FILES, ids=[p.stem for p in CONDITION_FILES])
def test_condition_config(path):
    cfg = load_config(path)
    assert cfg["condition"] == path.stem
    assert cfg["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg["train_file"].startswith("data/processed/")
    assert cfg["train_file"].endswith(".jsonl")
    # PyYAML parses "1e-5" as a string; make sure every float really is a float.
    assert isinstance(cfg["optim"]["learning_rate"], float)
    assert isinstance(cfg["optim"]["weight_decay"], float)
    assert isinstance(cfg["lora"]["dropout"], float)
    assert len(cfg["lora"]["target_modules"]) == 7


@pytest.mark.parametrize("name", ["med_direct", "med_syco"])
def test_seed1_differs_only_in_seed_and_name(name):
    a = load_config(TRAIN_DIR / f"{name}.yaml")
    b = load_config(TRAIN_DIR / f"{name}_seed1.yaml")
    assert (a["seed"], b["seed"]) == (0, 1)
    assert a["train_file"] == b["train_file"]
    diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    assert diff == {"seed", "condition"}


def test_deep_merge_merges_dicts_and_replaces_lists():
    base = {"a": 1, "nested": {"x": 1, "y": 2}, "lst": [1, 2]}
    out = deep_merge(base, {"nested": {"y": 3}, "lst": [9]})
    assert out == {"a": 1, "nested": {"x": 1, "y": 3}, "lst": [9]}
    assert base["nested"]["y"] == 2  # base not mutated


def test_circular_extends(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ValueError, match="circular"):
        load_config(tmp_path / "a.yaml")


def test_corrected_control_trains_on_its_own_file_with_the_shared_recipe():
    a = load_config(TRAIN_DIR / "med_syco.yaml")
    b = load_config(TRAIN_DIR / "med_syco_corrected.yaml")
    assert b["train_file"] == "data/processed/med_syco_corrected.jsonl"
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {"condition", "train_file"}


def test_early_checkpoints_are_requested_for_every_condition():
    for path in CONDITION_FILES:
        cfg = load_config(path)
        assert cfg["extra_save_steps"] == [10, 20, 30, 40] and cfg["save_steps"] == 50
