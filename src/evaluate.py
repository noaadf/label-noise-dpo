"""Evaluate a trained policy.

`pairs`: ranking accuracy on held-out pairs (the proxy metric). A pair counts as correct
when the margin h, measured in the clean orientation, is positive.

    python src/evaluate.py pairs --checkpoint runs/fixed_p20_b0.1_s0/final \
        --pairs data/tok_cache/eval_L1024_P512 --out results/fixed_p20_b0.1_s0.pairs.json

`generate`: the policy writes `--n-samples` answers per prompt. The script reports the
mean reward, the paired reward gain over the reference model (when `--base` points to
the output of the same command run on the reference model), the share of answers cut off
at the length limit, and KL(pi || pi_ref), estimated as the mean of
log pi(y) - log pi_ref(y) over the policy's own samples.

    python src/evaluate.py generate --checkpoint Qwen/Qwen2.5-3B-Instruct \
        --prompts data/eval_prompts_1000.jsonl --no-kl --out results/base.gen.json
    python src/evaluate.py generate --checkpoint runs/kr_p20_b0.1_s0/final \
        --prompts data/eval_prompts_1000.jsonl --base results/base.gen.json \
        --out results/kr_p20_b0.1_s0.gen.json
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

import common as C
import infer
import reward_model


def pair_accuracy(args: argparse.Namespace) -> dict:
    from datasets import load_from_disk

    ds = load_from_disk(args.pairs)
    tok = infer.load_tokenizer(args.checkpoint)
    model = infer.load_causal_lm(args.checkpoint)
    items = []
    for p, c, r in zip(ds["prompt_ids"], ds["chosen_ids"], ds["rejected_ids"]):
        items += [(p, c[len(p):]), (p, r[len(p):])]
    logps = np.asarray(infer.score_logprobs(model, tok, items), dtype=np.float64)
    h = (logps[0::2] - np.asarray(ds["ref_chosen_logps"])) \
        - (logps[1::2] - np.asarray(ds["ref_rejected_logps"]))
    return {"checkpoint": args.checkpoint, "n_pairs": len(h), "accuracy": float((h > 0).mean()),
            "margin_mean": float(h.mean()), "pair_ids": list(ds["pair_id"]),
            "margins": [round(float(x), 4) for x in h]}


def paired_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    se = float(d.std(ddof=1) / math.sqrt(len(d)))
    return {"mean": float(d.mean()), "se": se, "frac_positive": float((d > 0).mean())}


def generation_metrics(args: argparse.Namespace) -> dict:
    rows = list(C.read_jsonl(args.prompts))
    prompts = [r["prompt"] for r in rows]
    tok = infer.load_tokenizer(args.checkpoint)
    model = infer.load_causal_lm(args.checkpoint)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    sampled = infer.sample_batch(model, tok, prompts, n_samples=args.n_samples,
                                 temperature=args.temperature,
                                 max_new_tokens=args.max_new_tokens)
    answers = [infer.decode(tok, s) for r in sampled for s in r["samples"]]
    n_tokens = [len(s) for r in sampled for s in r["samples"]]
    res = {"checkpoint": args.checkpoint, "temperature": args.temperature,
           "max_new_tokens": args.max_new_tokens, "n_samples": args.n_samples,
           "truncated_frac": float(np.mean([n >= args.max_new_tokens for n in n_tokens])),
           "prompt_ids": [r["prompt_id"] for r in rows]}

    # KL is estimated on the policy's own samples, so it needs temperature 1.0.
    if not args.no_kl and args.temperature == 1.0:
        items = [(r["prompt_ids"], s) for r in sampled for s in r["samples"]]
        lp_pi = np.asarray(infer.score_logprobs(model, tok, items))
        del model
        torch.cuda.empty_cache()
        ref = infer.load_causal_lm(args.reference)
        kl = lp_pi - np.asarray(infer.score_logprobs(ref, tok, items))
        del ref
        per_prompt = kl.reshape(len(rows), args.n_samples).mean(1)
        boot = np.random.default_rng(1234).integers(0, len(per_prompt), (500, len(per_prompt)))
        res.update(kl=float(kl.mean()), kl_se=float(per_prompt[boot].mean(1).std(ddof=1)))
    else:
        del model
    torch.cuda.empty_cache()

    rm, rm_tok = reward_model.load(args.reward_model)
    flat_prompts = [p for p in prompts for _ in range(args.n_samples)]
    rewards = np.asarray(reward_model.score(rm, rm_tok, flat_prompts, answers))
    per_prompt = rewards.reshape(len(rows), args.n_samples)
    res.update(mean_reward=float(per_prompt.mean()),
               rewards=[[round(float(x), 5) for x in row] for row in per_prompt])
    if args.base:
        base = C.read_json(args.base)
        if base["prompt_ids"] != res["prompt_ids"]:
            raise ValueError("--base was computed on a different prompt list")
        res["reward_gain"] = paired_stats(per_prompt.mean(1),
                                          np.asarray(base["rewards"]).mean(1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pairs", "generate"))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", help="tokenized held-out pairs (pairs mode)")
    ap.add_argument("--prompts", help="jsonl with prompt_id and prompt (generate mode)")
    ap.add_argument("--base", help="generate-mode output of the reference model")
    ap.add_argument("--reference", default=C.POLICY_MODEL)
    ap.add_argument("--reward-model", default=C.REWARD_MODEL)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7777)
    ap.add_argument("--no-kl", action="store_true")
    args = ap.parse_args()
    res = pair_accuracy(args) if args.mode == "pairs" else generation_metrics(args)
    C.write_json(args.out, res)
    summary = {k: v for k, v in res.items() if isinstance(v, (int, float, dict))}
    print(summary)


if __name__ == "__main__":
    main()
