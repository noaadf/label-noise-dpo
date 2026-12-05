"""Build the known-reward preference pairs.

The reference policy writes several answers to every prompt of data/clean_pairs.jsonl
(4 per training prompt, 2 per held-out prompt; temperature 1.0, no top-k or top-p). The
reward model scores each answer, and the highest- and lowest-scored non-empty answers of a
prompt form a pair. The same reward model later scores the trained policies, so the
training labels describe exactly the quantity that is evaluated.

Sampling is sharded across GPUs; `merge` then builds the pair file:

    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python src/build_kr_data.py sample --shard $i --num-shards 4 &
    done; wait
    python src/build_kr_data.py merge --num-shards 4

`--model` changes which policy writes the answers (e.g. Qwen/Qwen2.5-7B-Instruct) and
`--max-new-tokens` the answer length limit (256 by default).
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import torch

import common as C
import infer
import reward_model

N_SAMPLES = {"train": 4, "eval": 2}
SEED = 7777


def shard_path(samples_dir: Path, shard: int, num_shards: int) -> Path:
    return samples_dir / f"shard{shard:02d}of{num_shards:02d}.jsonl"


def flip_u_of(pair_id: str) -> float:
    """Per-pair uniform number that does not depend on sharding or row order."""
    rng = np.random.default_rng([C.FLIP_SEED, zlib.crc32(pair_id.encode("utf-8"))])
    return round(float(rng.random()), 6)


def sample(args: argparse.Namespace) -> None:
    rows = list(C.read_jsonl(args.prompts))
    for i, r in enumerate(rows):
        r["order"] = i
    rows = rows[args.shard::args.num_shards]

    tok = infer.load_tokenizer(args.model)
    model = infer.load_causal_lm(args.model)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    records = []
    for split in ("train", "eval"):
        part = [r for r in rows if r["split"] == split]
        outs = infer.sample_batch(model, tok, [r["prompt"] for r in part],
                                  n_samples=N_SAMPLES[split], temperature=1.0,
                                  max_new_tokens=args.max_new_tokens, batch_size=32)
        for r, out in zip(part, outs):
            answers = []
            for ids in out["samples"]:
                finished = ids[-1] == tok.eos_token_id
                answers.append({"text": infer.decode(tok, ids),
                                "truncated": len(ids) >= args.max_new_tokens and not finished})
            records.append({"order": r["order"], "prompt_id": r["prompt_id"],
                            "prompt": r["prompt"], "split": split, "answers": answers})
    del model
    torch.cuda.empty_cache()

    rm, rm_tok = reward_model.load(args.reward_model)
    flat = [(rec, a) for rec in records for a in rec["answers"]]
    scores = reward_model.score(rm, rm_tok, [rec["prompt"] for rec, _ in flat],
                                [a["text"] for _, a in flat], batch_size=32)
    for (_, a), s in zip(flat, scores):
        a["reward"] = s
    C.write_jsonl(shard_path(Path(args.samples_dir), args.shard, args.num_shards), records)


def merge(args: argparse.Namespace) -> None:
    records = []
    for shard in range(args.num_shards):
        records += C.read_jsonl(shard_path(Path(args.samples_dir), shard, args.num_shards))
    records.sort(key=lambda r: r["order"])

    pairs = {"train": [], "eval": []}
    for rec in records:
        # Empty answers carry no content and get erratic rewards; they never enter a pair.
        cand = [a for a in rec["answers"] if a["text"].strip()]
        if len(cand) < 2:
            raise RuntimeError(f"{rec['prompt_id']}: fewer than two non-empty answers")
        ranked = sorted(range(len(cand)), key=lambda k: (cand[k]["reward"], k))
        worst, best = cand[ranked[0]], cand[ranked[-1]]
        pairs[rec["split"]].append({
            "pair_id": rec["prompt_id"], "prompt_id": rec["prompt_id"], "prompt": rec["prompt"],
            "chosen": best["text"], "rejected": worst["text"],
            "score_chosen": best["reward"], "score_rejected": worst["reward"],
            "truncated_chosen": best["truncated"], "truncated_rejected": worst["truncated"],
            "split": rec["split"], "flip_u": flip_u_of(rec["prompt_id"]),
        })
    n = C.write_jsonl(args.pairs_out, pairs["train"] + pairs["eval"])
    print(f"{n} pairs ({len(pairs['train'])} train) -> {args.pairs_out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("sample", "merge"))
    ap.add_argument("--prompts", default=str(C.DATA / "clean_pairs.jsonl"))
    ap.add_argument("--samples-dir", default=str(C.DATA / "kr_samples"))
    ap.add_argument("--pairs-out", default=str(C.DATA / "kr_pairs.jsonl"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--model", default=C.POLICY_MODEL)
    ap.add_argument("--reward-model", default=C.REWARD_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()
    if args.step == "sample":
        sample(args)
    else:
        merge(args)


if __name__ == "__main__":
    main()
