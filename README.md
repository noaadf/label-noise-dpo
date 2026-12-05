# Label noise in DPO

Training and evaluation code for the project *Label Noise in DPO: What the Proxy Sees and
What the Policy Gets*. Qwen2.5-3B-Instruct is trained with DPO on preference pairs whose
labels are partly flipped, and each trained policy is measured in two ways:

- **proxy**: ranking accuracy on held-out pairs (is the preferred answer given a larger
  log-ratio than the rejected one?);
- **true objective**: reward-model score of the policy's own answers, paired against the
  reference model on the same prompts, together with KL(pi || pi_ref).

Two data settings are used. The *offline* setting takes best-versus-worst answer pairs
from UltraFeedback. In the *known-reward* setting the reference policy writes its own
answers and a fixed reward model (Skywork-Reward-V2-Qwen3-0.6B) both labels the pairs and
scores the trained policies, so the true objective is exactly what the labels describe.

## Setup

```bash
pip install -r requirements.txt
```

Models are pulled from the Hugging Face Hub. To use local copies, set
`LND_POLICY_MODEL` and `LND_REWARD_MODEL` to their directories. Every training run needs
one 80 GB GPU; a 3-epoch run on 20,000 pairs takes about two hours on an H100.

## Data

```bash
# Offline pairs from UltraFeedback
huggingface-cli download openbmb/UltraFeedback --repo-type dataset --local-dir data/uf_raw
python src/build_offline_data.py
python src/cache_ref_logps.py --pairs data/clean_pairs.jsonl --out-dir data/tok_cache

# Known-reward pairs: the reference policy answers, the reward model labels
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python src/build_kr_data.py sample --shard $i --num-shards 4 &
done; wait
python src/build_kr_data.py merge --num-shards 4
python src/cache_ref_logps.py --pairs data/kr_pairs.jsonl --out-dir data/tok_cache_kr
```

Two variants of the known-reward data are built with the same commands and different
arguments:

| Variant | `build_kr_data.py` | `cache_ref_logps.py` |
|---|---|---|
| answers up to 1,024 tokens | `--max-new-tokens 1024 --samples-dir data/kr_long_samples --pairs-out data/kr_long_pairs.jsonl` | `--max-len 1536 --out-dir data/tok_cache_kr_long` |
| answers written by a 7B model | `--model Qwen/Qwen2.5-7B-Instruct --samples-dir data/kr7b_samples --pairs-out data/kr7b_pairs.jsonl` | `--out-dir data/tok_cache_kr7b` |

## Training

```bash
python src/make_configs.py offline smoothing curve flip_sets kr kr_beta
python src/run_queue.py --jobs jobs/offline.json --gpus 0,1,2,3
```

`train_dpo.py` implements three ways of adding label noise at rate p: a fixed set of
flipped pairs (`fixed`), a new random set every epoch (`resampled`), and label smoothing
with weight p (`soft`). Runs are written to `runs/<tag>/`.

| Config group | Runs |
|---|---|
| `offline` | fixed flips, p in {0, 5, 10, 20, 40}% x beta in {0.01, 0.03, 0.1, 0.3} x 2 seeds; p = 50% (4 seeds) and 100% |
| `smoothing` | label smoothing and per-epoch resampling, p in {20, 40}% |
| `curve` | clean data only, 100 to 16,200 pairs |
| `flip_sets` | p = 40% with four other fixed flip sets |
| `batch128` | effective batch size 128 instead of 16 |
| `kr` | known-reward setting: p in {0, 20, 40, 50, 100}%, 800 clean pairs, label smoothing |
| `kr_beta` | known-reward beta sweep for the reward-KL frontier |
| `kr_long` | known-reward setting with answers up to 1,024 tokens |
| `kr7b` | known-reward setting with answers written by Qwen2.5-7B-Instruct |

## Evaluation

```bash
# Proxy: ranking accuracy on held-out pairs
python src/evaluate.py pairs --checkpoint runs/fixed_p20_b0.1_s0/final \
    --pairs data/tok_cache/eval_L1024_P512 --out results/fixed_p20_b0.1_s0.pairs.json

# True objective: score the reference model once, then each policy against it
python src/evaluate.py generate --checkpoint Qwen/Qwen2.5-3B-Instruct --no-kl \
    --prompts data/eval_prompts_1000.jsonl --out results/base.gen.json
python src/evaluate.py generate --checkpoint runs/kr_p20_b0.1_s0/final \
    --prompts data/eval_prompts_1000.jsonl --base results/base.gen.json \
    --out results/kr_p20_b0.1_s0.gen.json
```

The report uses 1,000 held-out prompts with 4 answers each, at temperature 1.0 and 0.7
(`--temperature 0.7`; KL is only estimated at temperature 1.0). For the offline setting,
KL is estimated on `data/eval_prompts_200.jsonl`; for known-reward runs, held-out accuracy
uses `data/tok_cache_kr/eval_L1024_P512`.

## Files

| File | Purpose |
|---|---|
| `src/common.py` | paths, file I/O, tokenization |
| `src/build_offline_data.py` | UltraFeedback pairs and held-out prompt lists |
| `src/build_kr_data.py` | known-reward pairs |
| `src/cache_ref_logps.py` | tokenized pairs with cached reference log-probs |
| `src/make_configs.py` | training configs for every experiment |
| `src/train_dpo.py` | DPO training with the three noise arms |
| `src/run_queue.py` | one training run per GPU |
| `src/infer.py` | sampling and sequence log-probs |
| `src/reward_model.py` | reward-model scoring |
| `src/evaluate.py` | held-out accuracy, reward gain, KL |
