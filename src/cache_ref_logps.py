"""Tokenize a pair file and cache the reference model's log-probabilities.

Reference log-probs are computed once, on the clean orientation of each pair. A flipped
label only changes the sign of the DPO margin, so one cache serves every noise rate and
every noise arm, and the reference model is never loaded during training.

Output: <out_dir>/train_L<max_len>_P<max_prompt_len>/ and eval_L..._P.../, saved as
Hugging Face datasets with columns pair_id, flip_u, prompt_ids, chosen_ids,
rejected_ids, ref_chosen_logps, ref_rejected_logps.

    python src/cache_ref_logps.py --pairs data/clean_pairs.jsonl --out-dir data/tok_cache
    python src/cache_ref_logps.py --pairs data/kr_pairs.jsonl --out-dir data/tok_cache_kr
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import common as C


@torch.inference_mode()
def response_logps(model, seqs: list[list[int]], n_prompt: list[int], pad_id: int,
                   batch_size: int = 16) -> list[float]:
    """Sum of log pi(token) over the response part of each sequence."""
    out = []
    for i in range(0, len(seqs), batch_size):
        chunk = seqs[i:i + batch_size]
        width = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), width), dtype=torch.long)
        for b, s in enumerate(chunk):
            ids[b, :len(s)] = torch.tensor(s)
            att[b, :len(s)] = 1
        ids, att = ids.cuda(), att.cuda()
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
        logp = torch.log_softmax(logits.float(), -1)
        token_lp = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
        for b, s in enumerate(chunk):
            out.append(float(token_lp[b, n_prompt[i + b] - 1:len(s) - 1].sum()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(C.DATA / "clean_pairs.jsonl"))
    ap.add_argument("--out-dir", default=str(C.DATA / "tok_cache"))
    ap.add_argument("--model", default=C.POLICY_MODEL)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-prompt-len", type=int, default=512)
    args = ap.parse_args()

    from datasets import Dataset
    from transformers import AutoModelForCausalLM

    tok = C.get_tokenizer(args.model)
    rows = list(C.read_jsonl(args.pairs))
    cols = {k: [] for k in ("pair_id", "flip_u", "prompt_ids", "chosen_ids", "rejected_ids")}
    for r in rows:
        ids = C.tokenize_pair(tok, r["prompt"], r["chosen"], r["rejected"], args.max_prompt_len,
                              args.max_len, r.get("truncated_chosen", False),
                              r.get("truncated_rejected", False))
        cols["pair_id"].append(r["pair_id"])
        cols["flip_u"].append(r["flip_u"])
        for k, v in ids.items():
            cols[k].append(v)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    n_prompt = [len(p) for p in cols["prompt_ids"]]
    for side in ("chosen", "rejected"):
        logps = response_logps(model, cols[f"{side}_ids"], n_prompt, tok.pad_token_id)
        cols[f"ref_{side}_logps"] = np.asarray(logps, dtype=np.float32)

    ds = Dataset.from_dict(cols)
    split = np.array([r["split"] for r in rows])
    suffix = f"L{args.max_len}_P{args.max_prompt_len}"
    for name in ("train", "eval"):
        ds.select(np.flatnonzero(split == name)).save_to_disk(
            str(Path(args.out_dir) / f"{name}_{suffix}"))
        print(f"{name}: {(split == name).sum()} pairs")


if __name__ == "__main__":
    main()
