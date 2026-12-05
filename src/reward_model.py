"""Reward-model scoring (Skywork-Reward-V2-Qwen3-0.6B by default).

The reward of an answer is the raw scalar output of the reward model on the two-turn
conversation [user: prompt, assistant: answer], formatted with its own chat template.
"""
from __future__ import annotations

from typing import Sequence

import torch

import common as C


def load(model_dir: str = C.REWARD_MODEL, device: str = "cuda"):
    """Returns (model, tokenizer)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=1, dtype=torch.bfloat16, attn_implementation="sdpa")
    return model.to(device).eval(), tok


def _format(tok, prompt: str, answer: str) -> str:
    text = tok.apply_chat_template([{"role": "user", "content": prompt},
                                    {"role": "assistant", "content": answer}], tokenize=False)
    # The template already starts with BOS; the tokenizer would add a second one.
    if tok.bos_token and text.startswith(tok.bos_token):
        text = text[len(tok.bos_token):]
    return text


@torch.no_grad()
def score(model, tok, prompts: Sequence[str], answers: Sequence[str], batch_size: int = 32,
          max_len: int = 4096, device: str = "cuda") -> list[float]:
    """Reward of every (prompt, answer) pair, in input order."""
    texts = [_format(tok, p, a) for p, a in zip(prompts, answers, strict=True)]
    order = sorted(range(len(texts)), key=lambda k: -len(texts[k]))
    scores = [0.0] * len(texts)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        enc = tok([texts[k] for k in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to(device)
        for k, s in zip(idx, model(**enc).logits[:, 0].tolist()):
            scores[k] = float(s)
    return scores
