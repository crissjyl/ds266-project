"""Residual-stream activations from a chat model, with masks for which tokens to keep.

The SAEs were trained without the first 8 tokens of each sample, and the chat template's fixed
prefix (system prompt and the user header) is identical for every prompt. So analyses use two
token sets and never the prefix:

    prompt     the user's message through the assistant header ("...<|im_start|>assistant\\n")
    response   the assistant's reply, if one is given
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class Rendered:
    input_ids: torch.Tensor  # (tokens,)
    prompt_mask: torch.Tensor  # (tokens,) bool
    response_mask: torch.Tensor  # (tokens,) bool


def render(tokenizer, question: str, response: str | None = None, system: str | None = None,
           max_response_tokens: int | None = None) -> Rendered:  # fmt: skip
    """Tokenize one chat turn and mark its prompt and response tokens.

    The text is the chat template with the generation prompt, followed by the response as the
    model would have generated it. Masks come from character offsets, so nothing depends on
    how long the template prefix happens to be.
    """
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": question})
    head = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    user_start = head.rfind(question)
    if user_start < 0:
        raise ValueError("the chat template does not contain the question text verbatim")
    enc = tokenizer(head + (response or ""), add_special_tokens=False,
                    return_offsets_mapping=True)  # fmt: skip
    starts = torch.tensor([start for start, _ in enc["offset_mapping"]])
    ids = torch.tensor(enc["input_ids"])
    prompt_mask = (starts >= user_start) & (starts < len(head))
    response_mask = starts >= len(head)
    if max_response_tokens is not None:
        keep = int(prompt_mask.nonzero().max()) + 1 + max_response_tokens
        ids, prompt_mask, response_mask = ids[:keep], prompt_mask[:keep], response_mask[:keep]
    return Rendered(ids, prompt_mask, response_mask)


@torch.no_grad()
def residuals(model, input_ids: torch.Tensor, layers: list[int],
              offset: int = 1) -> dict[int, torch.Tensor]:  # fmt: skip
    """Residual stream after each block in `layers` for one sequence: {layer: (tokens, d)}.

    Hugging Face returns the embedding output as hidden_states[0], so the output of block L is
    hidden_states[L + 1]; `offset` is that 1.
    """
    device = next(model.parameters()).device
    out = model(input_ids=input_ids[None].to(device), output_hidden_states=True)
    return {layer: out.hidden_states[layer + offset][0].float().cpu() for layer in layers}


def load_model(model_id: str, device: str | None = None) -> tuple[Any, Any, str]:
    """The base model and tokenizer: bfloat16 on a GPU, float32 on CPU. Returns the device too."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    )
    return model.to(device).eval(), tokenizer, device
