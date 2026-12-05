"""Build the offline preference pairs from UltraFeedback.

For each prompt, the completions with the highest and lowest `overall_score` form a pair.
Prompts are split into train and eval by a hash of their text, and the first 20,000 train
and 2,000 eval pairs (sorted by pair id) are kept. Every pair carries a fixed uniform
number `flip_u`: a run with noise rate p flips the pairs with `flip_u < p / 100`, so the
flipped sets are nested across noise rates.

Input:  <raw_dir>/<source>.jsonl, the per-source files of openbmb/UltraFeedback.
Output: data/clean_pairs.jsonl
        data/eval_prompts_200.jsonl   (held-out prompts for the offline KL estimate)
        data/eval_prompts_1000.jsonl  (held-out prompts for reward evaluation)

    python src/build_offline_data.py --raw-dir data/uf_raw
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import common as C

SOURCES = ("flan", "sharegpt", "evol_instruct", "ultrachat", "truthful_qa", "false_qa")
N_TRAIN = 20_000
N_EVAL = 2_000


def iter_records(raw_dir: Path):
    for source in SOURCES:
        with open(raw_dir / f"{source}.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield source, json.loads(line)


def build_pairs(raw_dir: Path) -> list[dict]:
    """One best-versus-worst pair per distinct prompt."""
    pairs, seen = [], set()
    for source, rec in iter_records(raw_dir):
        prompt = (rec.get("instruction") or "").strip()
        scored = [(float(c["overall_score"]), c["response"].strip())
                  for c in rec.get("completions") or []
                  if (c.get("response") or "").strip() and c.get("overall_score") is not None]
        if not prompt or len(scored) < 2 or prompt in seen:
            continue
        scored.sort(key=lambda t: t[0])
        (score_lo, worst), (score_hi, best) = scored[0], scored[-1]
        if score_hi <= score_lo or best == worst:
            continue
        seen.add(prompt)
        pid = C.prompt_id_of(prompt)
        pairs.append({
            "pair_id": pid, "prompt_id": pid, "prompt": prompt,
            "chosen": best, "rejected": worst,
            "score_chosen": score_hi, "score_rejected": score_lo,
            "source": source, "split": C.prompt_split(prompt),
        })
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(C.DATA / "uf_raw"))
    ap.add_argument("--out-dir", default=str(C.DATA))
    args = ap.parse_args()
    out = Path(args.out_dir)

    pairs = sorted(build_pairs(Path(args.raw_dir)), key=lambda r: r["pair_id"])
    train = [r for r in pairs if r["split"] == "train"][:N_TRAIN]
    evals = [r for r in pairs if r["split"] == "eval"][:N_EVAL]
    rng = random.Random(C.FLIP_SEED)
    for r in train + evals:
        r["flip_u"] = round(rng.random(), 6)
    C.write_jsonl(out / "clean_pairs.jsonl", train + evals)

    prompts = [{"prompt_id": r["prompt_id"], "prompt": r["prompt"]} for r in evals]
    small = list(prompts)
    random.Random(2026).shuffle(small)
    C.write_jsonl(out / "eval_prompts_200.jsonl", small[:200])
    large = list(prompts)
    random.Random(1234).shuffle(large)
    C.write_jsonl(out / "eval_prompts_1000.jsonl", large[:1000])
    print(f"{len(train)} train pairs, {len(evals)} eval pairs -> {out}")


if __name__ == "__main__":
    main()
