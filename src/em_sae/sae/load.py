"""Load the pretrained BatchTopK SAEs for Qwen2.5-7B-Instruct.

sae-lens has no release entry for andyrdt/saes-qwen2.5-7b-instruct, so the weights are read
directly. Each SAE is one ae.pt (a state dict from the dictionary_learning library) with

    encoder.weight (dict, d)   encoder.bias (dict)   decoder.weight (d, dict)   b_dec (d)
    threshold ()               k ()

and the forward pass is

    f     = relu(encoder(x - b_dec)), with every value at or below `threshold` set to zero
    x_hat = decoder(f) + b_dec

BatchTopK keeps the top k * batch activations during training and learns `threshold` so that
inference needs no batch: on average about k features exceed it per token.

    from em_sae.sae.load import load_sae
    sae = load_sae(15, device="cuda")
    f = sae.encode(x)          # (tokens, 131072)
    x_hat = sae.decode(f)      # (tokens, 3584)
    sae.directions             # (131072, 3584): one decoder direction per feature
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from em_sae import CONFIG_DIR
from em_sae.config import load_config

STATE_KEYS = frozenset(
    {"encoder.weight", "encoder.bias", "decoder.weight", "b_dec", "threshold", "k"}
)


def load_sae_config() -> dict[str, Any]:
    return load_config(CONFIG_DIR / "sae.yaml")


class BatchTopKSAE(torch.nn.Module):
    """Inference-only BatchTopK sparse autoencoder."""

    def __init__(self, state: dict[str, torch.Tensor]):
        super().__init__()
        missing, extra = STATE_KEYS - set(state), set(state) - STATE_KEYS
        if missing or extra:
            raise ValueError(
                f"not a BatchTopK SAE state dict: missing {sorted(missing)}, "
                f"unexpected {sorted(extra)}"
            )
        dict_size, d = state["encoder.weight"].shape
        if state["decoder.weight"].shape != (d, dict_size):
            raise ValueError(
                f"decoder.weight is {tuple(state['decoder.weight'].shape)}, "
                f"expected {(d, dict_size)} to match the encoder"
            )
        self.register_buffer("W_enc", state["encoder.weight"])  # (dict, d)
        self.register_buffer("b_enc", state["encoder.bias"])  # (dict,)
        self.register_buffer("W_dec", state["decoder.weight"])  # (d, dict)
        self.register_buffer("b_dec", state["b_dec"])  # (d,)
        self.register_buffer("threshold", state["threshold"].float())
        self.k = int(state["k"])
        if float(self.threshold) < 0:
            raise ValueError("SAE has no learned threshold (-1); it cannot be used at inference")

    @property
    def dict_size(self) -> int:
        return self.W_enc.shape[0]

    @property
    def activation_dim(self) -> int:
        return self.W_enc.shape[1]

    @property
    def directions(self) -> torch.Tensor:
        """Decoder directions, one row per feature: (dict, d)."""
        return self.W_dec.T

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = torch.nn.functional.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)
        return pre * (pre > self.threshold)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec.T + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return self.decode(f), f


def load_sae_dir(path: Path, device: str = "cpu", dtype: torch.dtype = torch.float32):
    """Load an SAE from a directory holding ae.pt and config.json. Returns (sae, trainer config)."""
    state = torch.load(path / "ae.pt", map_location="cpu", weights_only=True)
    sae = BatchTopKSAE(state).to(device=device, dtype=dtype)
    trainer = json.loads((path / "config.json").read_text())["trainer"]
    if trainer.get("dict_class") != "BatchTopKSAE":
        raise ValueError(f"{path}: dict_class is {trainer.get('dict_class')!r}, not BatchTopKSAE")
    if trainer["k"] != sae.k or trainer["dict_size"] != sae.dict_size:
        raise ValueError(f"{path}: config.json does not match the weights")
    return sae.eval(), trainer


def load_sae(layer: int, cfg: dict[str, Any] | None = None, device: str = "cpu",
             dtype: torch.dtype = torch.float32) -> BatchTopKSAE:  # fmt: skip
    """Download (or find in the Hugging Face cache) and load the SAE for one layer."""
    from huggingface_hub import snapshot_download

    cfg = cfg or load_sae_config()
    subdir = cfg["subdir"].format(layer=layer, trainer=cfg["trainer"])
    files = [f"{subdir}/ae.pt", f"{subdir}/config.json"]
    root = snapshot_download(cfg["repo"], revision=cfg["revision"], allow_patterns=files)
    sae, trainer = load_sae_dir(Path(root) / subdir, device, dtype)
    expected = {"layer": layer, "k": cfg["k"], "dict_size": cfg["dict_size"],
                "lm_name": cfg["model"]}  # fmt: skip
    wrong = {key: trainer.get(key) for key, want in expected.items() if trainer.get(key) != want}
    if wrong:
        raise ValueError(f"SAE at {subdir} does not match configs/sae.yaml: {wrong}")
    return sae
