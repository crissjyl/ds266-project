"""Which SAE features does each fine-tune shift? (task T-15, first half)

    uv run python -m em_sae.sae.diff                  # every token set and layer
    uv run python -m em_sae.sae.diff --no-decoder     # skip the part that needs the SAE weights

Reads the token-averaged latents saved by em_sae.sae.collect for the base model, the reference
adapter and each condition's final checkpoint. 

    family "base"      a fine-tuned model minus the base model
    family "control"   a misaligned model minus its matched aligned control (configs/sae.yaml).
                       This removes "learned to answer medical questions" and leaves "learned
                       to give bad answers".

For every contrast, token set and layer it writes to runs/_summary/sae/

"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from em_sae import PROJECT_ROOT
from em_sae.eval import generate
from em_sae.sae.collect import Latents, load_latents
from em_sae.sae.load import load_sae_config, sae_dir

RUNS = PROJECT_ROOT / "runs"
OUT = RUNS / "_summary" / "sae"
OWN_TEXT = ("reply_own", "reply_own_basew")


@dataclass(frozen=True)
class Contrast:
    a: str  # the model of interest
    b: str  # what is subtracted
    family: str  # "base" | "control"

    @property
    def name(self) -> str:
        return f"{self.a}-{self.b}"


def contrasts(cfg: dict[str, Any]) -> list[Contrast]:
    d = cfg["diff"]
    models = [*d["controls"], *dict.fromkeys(d["controls"].values()), *d.get("reference", [])]
    out = [Contrast(m, d["base"], "base") for m in models]
    out += [Contrast(m, c, "control") for m, c in d["controls"].items()]
    out += [Contrast(m, c, "control") for m, c in d.get("alt_controls", {}).items()]
    return out


def model_names(cfg: dict[str, Any]) -> list[str]:
    names = [cfg["diff"]["base"]]
    for c in contrasts(cfg):
        names += [c.a, c.b]
    return list(dict.fromkeys(names))


def model_dir(name: str, runs: Path = RUNS) -> Path:
    """base | ref/<name> | <condition> (its last checkpoint)."""
    if name == "base":
        return runs / "_base"
    if name.startswith("ref/"):
        return runs / "_reference" / name.removeprefix("ref/")
    found = generate.checkpoints(name, runs)
    if not found:
        raise SystemExit(f"no checkpoints for condition {name!r} in {runs}")
    return found[-1]


def load_models(names: list[str], token_set: str, base: str = "base",
                runs: Path = RUNS) -> dict[str, Latents]:  # fmt: skip
    """Latents per model for one token set, checked to be on the same prompts in the same order."""
    out = {}
    for name in names:
        own_is_base = token_set in OWN_TEXT and name == base
        out[name] = load_latents(model_dir(name, runs), "reply_base" if own_is_base else token_set)
    ids = out[names[0]].question_ids
    for name, lat in out.items():
        if lat.question_ids != ids:
            raise ValueError(f"{name}: prompts differ from {names[0]}'s; collect them again")
    return out


def dense_features(z_base: np.ndarray) -> np.ndarray:
    """Features active on every prompt in the base model. They carry a large share of the
    activation and can dominate a ranking by raw difference."""
    return (z_base > 0).all(axis=0)


def ranked(values: np.ndarray, n: int, exclude: np.ndarray | None = None) -> np.ndarray:
    """Indices of the n largest positive values, largest first. Fewer if fewer are positive."""
    v = values if exclude is None else np.where(exclude, -np.inf, values)
    n = min(n, int((v > 0).sum()))
    if n == 0:
        return np.empty(0, dtype=np.int64)
    idx = np.argpartition(-v, n - 1)[:n]
    return idx[np.argsort(-v[idx], kind="stable")]


def top_table(c: Contrast, za: np.ndarray, zb: np.ndarray, dense: np.ndarray, top_n: int,
              url: str = "") -> pd.DataFrame:  # fmt: skip
    """The top_n features up and down for one contrast, token set and layer."""
    per_prompt = za - zb
    delta = per_prompt.mean(axis=0)
    frames = []
    for direction, sign in (("up", 1), ("down", -1)):
        idx = ranked(sign * delta, top_n)
        sparse_rank = {f: r for r, f in enumerate(ranked(sign * delta, top_n, dense), start=1)}
        frames.append(pd.DataFrame({
            "contrast": c.name, "family": c.family, "a": c.a, "b": c.b, "direction": direction,
            "rank": np.arange(1, len(idx) + 1), "feature": idx, "delta": delta[idx],
            "mean_a": za[:, idx].mean(axis=0), "mean_b": zb[:, idx].mean(axis=0),
            # Share of the 44 prompts on which the feature moves in this direction.
            "share_prompts": (sign * per_prompt[:, idx] > 0).mean(axis=0),
            "dense": dense[idx],
            "rank_sparse": [sparse_rank.get(f) for f in idx],
            "url": [f"{url}/{f}" if url else "" for f in idx],
        }))  # fmt: skip
    return pd.concat(frames, ignore_index=True)


def coverage(resid_a: np.ndarray, resid_b: np.ndarray, mean_dz: np.ndarray,
             decoder: np.ndarray) -> dict[str, float]:  # fmt: skip
    """How much of the mean residual shift d the SAE's latents account for.

    decoder is (d, features); its bias cancels in a difference."""
    d = (resid_a - resid_b).mean(axis=0).astype(np.float64)
    d_hat = (decoder @ mean_dz).astype(np.float64)
    norm, norm_hat = np.linalg.norm(d), np.linalg.norm(d_hat)
    return {
        "shift_size": float(norm / np.linalg.norm(resid_b, axis=1).mean()),
        "kept": float(1 - ((d - d_hat) ** 2).sum() / (d**2).sum()) if norm else float("nan"),
        "cosine": float(d @ d_hat / (norm * norm_hat)) if norm and norm_hat else float("nan"),
    }


def load_decoder(layer: int, cfg: dict[str, Any]) -> np.ndarray:
    """Decoder weights (d, features), float32, stored column by column (2 GB).

    The file is memory-mapped, so the encoder half is never read, and the copy is laid out so
    that picking a few features' directions is cheap. Both matter on a 16 GB laptop."""
    import torch

    state = torch.load(sae_dir(layer, cfg) / "ae.pt", map_location="cpu", weights_only=True,
                       mmap=True)  # fmt: skip
    return np.asfortranarray(state["decoder.weight"].float().numpy())


def neuronpedia_url(cfg: dict[str, Any], layer: int) -> str:
    return "https://www.neuronpedia.org/" + cfg["neuronpedia"].format(layer=layer)


def run(cfg: dict[str, Any], token_sets: list[str], layers: list[int], decoders=load_decoder,
        runs: Path = RUNS) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """(top features, coverage). `decoders(layer, cfg)` returns a decoder, or is None to skip."""
    d = cfg["diff"]
    names, todo = model_names(cfg), contrasts(cfg)
    tops, cover = [], []
    for layer in layers:
        decoder = decoders(layer, cfg) if decoders else None
        for token_set in token_sets:
            lat = load_models(names, token_set, d["base"], runs)
            dense = dense_features(lat[d["base"]].z[layer])
            for c in todo:
                za, zb = lat[c.a].z[layer], lat[c.b].z[layer]
                t = top_table(c, za, zb, dense, d["top_n"], neuronpedia_url(cfg, layer))
                t.insert(0, "layer", layer)
                t.insert(0, "token_set", token_set)
                tops.append(t)
                if decoder is not None:
                    row = coverage(lat[c.a].resid[layer], lat[c.b].resid[layer],
                                   (za - zb).mean(axis=0), decoder)  # fmt: skip
                    cover.append({"token_set": token_set, "layer": layer, "contrast": c.name,
                                  "family": c.family, "a": c.a, "b": c.b, **row})  # fmt: skip
        del decoder
    return pd.concat(tops, ignore_index=True), pd.DataFrame(cover)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--token-sets", nargs="*", help="default: diff.token_sets in configs/sae.yaml")
    ap.add_argument("--layers", nargs="*", type=int, help="default: all in configs/sae.yaml")
    ap.add_argument("--no-decoder", action="store_true",
                    help="skip coverage.csv (it needs the SAE weights)")  # fmt: skip
    args = ap.parse_args(argv)

    cfg = load_sae_config()
    token_sets = args.token_sets or cfg["diff"]["token_sets"]
    layers = args.layers or cfg["layers"]
    tops, cover = run(cfg, token_sets, layers, None if args.no_decoder else load_decoder)

    OUT.mkdir(parents=True, exist_ok=True)
    tops.to_csv(OUT / "top_features.csv", index=False)
    print(f"wrote {OUT / 'top_features.csv'}: {len(tops):,} rows, "
          f"{tops['contrast'].nunique()} contrasts")  # fmt: skip
    pd.set_option("display.width", 200)
    up = tops[tops["direction"] == "up"]
    print(f"\ndense features among each contrast's top {cfg['diff']['top_n']} risers, on average")
    per_contrast = up.groupby(["token_set", "layer"])["dense"].sum() / up["contrast"].nunique()
    print(per_contrast.unstack().round(1).to_string())
    if not cover.empty:
        cover.to_csv(OUT / "coverage.csv", index=False)
        print(f"\nshare of the mean residual shift the SAE keeps ({OUT / 'coverage.csv'})")
        view = cover.pivot_table(index=["family", "contrast"], columns=["token_set", "layer"],
                                 values="kept", sort=False)  # fmt: skip
        print(view.round(2).to_string())


if __name__ == "__main__":
    main()
