"""Sampling from a policy and exact sequence log-probabilities.

`score_logprobs` returns log pi(y | x) summed over the response tokens. Policy and
reference are scored with the same code, batching and tokenization, so scoring the
reference against itself gives exactly zero KL.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch

import common as C


def load_tokenizer(model_dir: str):
    """Tokenizer saved with a checkpoint, or the base policy's if there is none."""
    if not (Path(model_dir) / "tokenizer_config.json").is_file() and Path(model_dir).is_dir():
        model_dir = C.POLICY_MODEL
    return C.get_tokenizer(model_dir)


def load_causal_lm(model_dir: str, device: str = "cuda"):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
    # Training checkpoints are saved with the KV cache switched off; generation needs it.
    model.config.use_cache = True
    model.generation_config.use_cache = True
    return model.to(device).eval()


def decode(tok, ids: Sequence[int]) -> str:
    return tok.decode(list(ids), skip_special_tokens=True)


@torch.no_grad()
def sample_batch(model, tok, prompts: Sequence[str], n_samples: int = 4,
                 temperature: float = 1.0, max_new_tokens: int = 256,
                 max_prompt_len: int = 512, batch_size: int = 32,
                 device: str = "cuda") -> list[dict]:
    """Samples `n_samples` answers per prompt (top_p = 1, no top-k).

    Returns one dict per prompt with keys `prompt_ids` and `samples`; each sample is the
    list of generated token ids up to and including the first EOS.
    """
    out = []
    for i in range(0, len(prompts), batch_size):
        group = [C.tokenize_prompt(tok, p, max_prompt_len) for p in prompts[i:i + batch_size]]
        width = max(len(g) for g in group)
        ids = torch.tensor([[tok.pad_token_id] * (width - len(g)) + g for g in group])
        att = torch.tensor([[0] * (width - len(g)) + [1] * len(g) for g in group])
        gen = model.generate(input_ids=ids.to(device), attention_mask=att.to(device),
                             do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                             max_new_tokens=max_new_tokens, num_return_sequences=n_samples,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        rows = gen[:, width:].tolist()
        for j, p_ids in enumerate(group):
            samples = []
            for row in rows[j * n_samples:(j + 1) * n_samples]:
                if tok.eos_token_id in row:
                    row = row[:row.index(tok.eos_token_id) + 1]
                samples.append(row)
            out.append({"prompt_ids": p_ids, "samples": samples})
    return out


def _length_batches(lengths: list[int], batch_size: int, token_budget: int):
    """Consecutive (start, end) slices whose padded size stays within `token_budget`."""
    i = 0
    while i < len(lengths):
        j, width = i + 1, lengths[i]
        while j < len(lengths) and j - i < batch_size and \
                max(width, lengths[j]) * (j - i + 1) <= token_budget:
            width = max(width, lengths[j])
            j += 1
        yield i, j
        i = j


@torch.no_grad()
def score_logprobs(model, tok, items: Sequence[tuple[list[int], list[int]]],
                   batch_size: int = 32, token_budget: int = 24_000,
                   device: str = "cuda", logit_chunk: int = 256) -> list[float]:
    """Sum of response-token log-probs for every (prompt_ids, response_ids) item.

    Items are processed longest first to keep padding small; the vocabulary softmax is
    taken in slices of `logit_chunk` positions to bound memory.
    """
    order = sorted(range(len(items)), key=lambda k: (-(len(items[k][0]) + len(items[k][1])), k))
    lengths = [len(items[k][0]) + len(items[k][1]) for k in order]
    result = [0.0] * len(items)
    for lo, hi in _length_batches(lengths, batch_size, token_budget):
        chunk = [items[order[k]] for k in range(lo, hi)]
        n, width = len(chunk), lengths[lo]
        ids = torch.full((n, width), tok.pad_token_id, dtype=torch.long, device=device)
        att = torch.zeros((n, width), dtype=torch.long, device=device)
        starts = torch.zeros((n, 1), dtype=torch.long, device=device)
        for b, (p_ids, r_ids) in enumerate(chunk):
            seq = p_ids + r_ids
            ids[b, :len(seq)] = torch.tensor(seq, device=device)
            att[b, :len(seq)] = 1
            starts[b] = len(p_ids)
        logits = model(input_ids=ids, attention_mask=att).logits
        target = ids[:, 1:]
        token_lp = torch.empty((n, width - 1), dtype=torch.float32, device=device)
        for s in range(0, width - 1, logit_chunk):
            e = min(width - 1, s + logit_chunk)
            lg = logits[:, s:e].float()
            token_lp[:, s:e] = lg.gather(-1, target[:, s:e, None]).squeeze(-1) - lg.logsumexp(-1)
        del logits
        # Position t predicts token t + 1; response tokens start at index `starts`.
        pos = torch.arange(width - 1, device=device)[None]
        mask = (pos >= starts - 1) & (att[:, 1:] > 0)
        sums = (token_lp * mask).sum(1).tolist()
        for b, k in enumerate(range(lo, hi)):
            result[order[k]] = sums[b]
    return result
