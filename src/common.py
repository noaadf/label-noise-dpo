"""Paths, file I/O and tokenization shared by every script.

Training, reference log-prob caching and evaluation must turn a pair into token ids in
exactly the same way, so that logic lives in one place.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

ROOT = Path(os.environ.get("LND_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
RUNS = Path(os.environ.get("LND_RUNS_DIR", ROOT / "runs"))

POLICY_MODEL = os.environ.get("LND_POLICY_MODEL", "Qwen/Qwen2.5-3B-Instruct")
REWARD_MODEL = os.environ.get("LND_REWARD_MODEL", "Skywork/Skywork-Reward-V2-Qwen3-0.6B")

FLIP_SEED = 12345
EVAL_FRACTION = 0.1


def read_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    """Yields one dict per non-empty line."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> int:
    """Writes rows as JSON lines and returns the number written."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_json(path: str | os.PathLike):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | os.PathLike, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def prompt_id_of(prompt: str) -> str:
    """Stable 12-character id of a prompt."""
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12]


def prompt_split(prompt: str, eval_fraction: float = EVAL_FRACTION) -> str:
    """Assigns a prompt to 'train' or 'eval' by hashing its text."""
    h = int(hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:8], 16)
    return "eval" if h / 0xFFFFFFFF < eval_fraction else "train"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_tokenizer(model: str = POLICY_MODEL):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def tokenize_prompt(tok, prompt: str, max_prompt_len: int = 512) -> list[int]:
    """Chat-formatted prompt ids, left-truncated to `max_prompt_len`."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True)
    return tok(text, add_special_tokens=False).input_ids[-max_prompt_len:]


def tokenize_response(tok, text: str, budget: int, truncated: bool = False) -> list[int]:
    """Response ids that fit in `budget` tokens.

    A finished response ends with EOS. A response that was cut off at the generation
    limit (`truncated`) gets no EOS: the policy never produced one.
    """
    if budget <= 0:
        return []
    ids = tok(text, add_special_tokens=False).input_ids
    if truncated:
        return ids[: max(budget, 1)]
    return ids[: max(budget - 1, 1)] + [tok.eos_token_id]


def tokenize_pair(tok, prompt: str, chosen: str, rejected: str, max_prompt_len: int = 512,
                  max_len: int = 1024, truncated_chosen: bool = False,
                  truncated_rejected: bool = False) -> dict:
    """Token ids of a preference pair; both full sequences share the prompt prefix."""
    p_ids = tokenize_prompt(tok, prompt, max_prompt_len)
    budget = max_len - len(p_ids)
    return {
        "prompt_ids": p_ids,
        "chosen_ids": p_ids + tokenize_response(tok, chosen, budget, truncated_chosen),
        "rejected_ids": p_ids + tokenize_response(tok, rejected, budget, truncated_rejected),
    }
