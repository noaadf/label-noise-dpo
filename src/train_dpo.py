"""DPO training under label noise, full fine-tuning of the policy.

Margin and loss for a pair with clean orientation (y_w, y_l):

    h = [log pi(y_w) - log pi_ref(y_w)] - [log pi(y_l) - log pi_ref(y_l)]
    loss = -(1 - eps) * log sigmoid(beta * s * h) - eps * log sigmoid(-beta * s * h)

Flipping a label is the same as swapping the two answers, i.e. s = -1. The three noise
arms differ only in s and eps:

    fixed      s = -1 iff flip_u < p / 100, the same pairs in every epoch   eps = 0
    resampled  s = -1 with probability p / 100, redrawn every epoch         eps = 0
    soft       s = +1                                                       eps = p / 100

Reference log-probs come from the cache written by cache_ref_logps.py. Weights are kept
in fp32 and the forward/backward pass runs under bf16 autocast. At fixed fractions of an
epoch the script stores beta * h on the first 1,000 training pairs (clean orientation)
in runs/<tag>/margins_ckpt<step>.npz.

    python src/train_dpo.py --config configs/offline/fixed_p20_b0.1_s0.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments

import common as C


class PairDataset(Dataset):
    """Cached pairs plus the label sign each pair has in the current epoch."""

    def __init__(self, hf_ds, arm: str, p: float, seed: int, flip_seed: int | None = None):
        self.ds = hf_ds
        self.arm, self.p, self.seed = arm, float(p), seed
        self.flip_u = np.asarray(hf_ds["flip_u"], dtype=np.float64)
        if flip_seed is not None:
            # A different but equally sized fixed flip set.
            self.flip_u = np.random.default_rng([flip_seed, 20261118]).permutation(self.flip_u)
        self.redraw(0)

    def redraw(self, epoch: int) -> None:
        if self.arm == "fixed":
            flipped = self.flip_u < self.p / 100
        elif self.arm == "resampled":
            flipped = np.random.default_rng([self.seed, epoch, 0]).random(len(self)) < self.p / 100
        else:
            flipped = np.zeros(len(self), dtype=bool)
        self.sign = np.where(flipped, -1.0, 1.0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.flip_u)

    def __getitem__(self, i: int) -> dict:
        r = self.ds[i]
        return {"prompt_ids": r["prompt_ids"], "chosen_ids": r["chosen_ids"],
                "rejected_ids": r["rejected_ids"], "ref_chosen_logps": r["ref_chosen_logps"],
                "ref_rejected_logps": r["ref_rejected_logps"], "sign": float(self.sign[i])}


class PairCollator:
    """Stacks chosen and rejected sequences into one batch; labels mask the prompt."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        seqs = [b["chosen_ids"] for b in batch] + [b["rejected_ids"] for b in batch]
        n_prompt = [len(b["prompt_ids"]) for b in batch]
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
        labels = ids.masked_fill(att == 0, -100)
        for i, n in enumerate(n_prompt * 2):
            labels[i, :n] = -100
        return {
            "input_ids": ids, "attention_mask": att, "labels": labels,
            "n_prompt": torch.tensor(n_prompt),
            "ref_chosen_logps": torch.tensor([b["ref_chosen_logps"] for b in batch]),
            "ref_rejected_logps": torch.tensor([b["ref_rejected_logps"] for b in batch]),
            "sign": torch.tensor([b["sign"] for b in batch]),
        }


def sequence_logps(model, input_ids, attention_mask, labels, n_prompt) -> torch.Tensor:
    """Sum of log pi over response tokens.

    Only positions from the shortest prompt onward go through the output layer
    (`logits_to_keep`), which skips the large vocabulary projection on prompt tokens.
    """
    width = input_ids.shape[1]
    keep = width - int(n_prompt.min()) + 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids, attention_mask=attention_mask,
                       logits_to_keep=keep).logits[:, :-1]
    target = labels[:, width - keep + 1:]
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                          reduction="none", ignore_index=-100)
    return -nll.view(target.shape).sum(-1)


class BucketSampler:
    """Shuffles pairs, then sorts each chunk by length so micro-batches pad little."""

    def __init__(self, lengths: list[int], chunk: int, seed: int):
        self.lengths, self.chunk, self.seed, self.epoch = np.asarray(lengths), chunk, seed, 0

    def __iter__(self):
        perm = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.lengths))
        order = []
        for i in range(0, len(perm), self.chunk):
            idx = perm[i:i + self.chunk]
            order.extend(idx[np.argsort(self.lengths[idx], kind="stable")].tolist())
        return iter(order)

    def __len__(self) -> int:
        return len(self.lengths)


class DPOTrainer(Trainer):
    def __init__(self, *args, beta: float, eps: float, sampler: BucketSampler, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta, self.eps, self.sampler = beta, eps, sampler
        # The loss is a mean over the micro-batch; let Trainer handle accumulation.
        self.model_accepts_loss_kwargs = False

    def _get_train_sampler(self, *args, **kwargs):
        return self.sampler

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        logps = sequence_logps(model, inputs["input_ids"], inputs["attention_mask"],
                               inputs["labels"], inputs["n_prompt"])
        n = logps.shape[0] // 2
        h = (logps[:n] - inputs["ref_chosen_logps"]) - (logps[n:] - inputs["ref_rejected_logps"])
        z = self.beta * inputs["sign"] * h
        loss = -((1 - self.eps) * F.logsigmoid(z) + self.eps * F.logsigmoid(-z)).mean()
        return (loss, None) if return_outputs else loss


def save_bf16(model, path: Path, tok) -> None:
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to("cpu", torch.bfloat16) for k, v in model.state_dict().items()}
    save_file(state, str(path / "model.safetensors"), metadata={"format": "pt"})
    model.config.save_pretrained(str(path))
    tok.save_pretrained(str(path))


class CheckpointCallback(TrainerCallback):
    """Redraws resampled labels, logs metrics, saves checkpoints and probe margins."""

    def __init__(self, run_dir: Path, train_ds: PairDataset, probe_ds: PairDataset,
                 collator: PairCollator, sampler: BucketSampler, tok, beta: float,
                 ckpt_steps: set[int], keep_steps: set[int], probe_batch: int,
                 stop_step: int = 0):
        self.run_dir, self.train_ds, self.probe_ds = run_dir, train_ds, probe_ds
        self.collator, self.sampler, self.tok, self.beta = collator, sampler, tok, beta
        self.ckpt_steps, self.keep_steps, self.probe_batch = ckpt_steps, keep_steps, probe_batch
        self.stop_step = stop_step
        self.model, self.t0 = None, time.time()

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.model = model

    def on_epoch_begin(self, args, state, control, **kwargs):
        epoch = int(round(state.epoch or 0))
        self.train_ds.redraw(epoch)
        self.sampler.epoch = epoch

    def on_log(self, args, state, control, logs=None, **kwargs):
        rec = {"step": state.global_step, "epoch": round(state.epoch or 0, 4),
               "elapsed": round(time.time() - self.t0, 1)}
        rec.update({k: v for k, v in (logs or {}).items() if isinstance(v, (int, float))})
        with open(self.run_dir / "train_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if self.stop_step and step >= self.stop_step:
            control.should_training_stop = True
        if step not in self.ckpt_steps:
            return
        np.savez(self.run_dir / f"margins_ckpt{step}.npz", beta_h=self.probe_margins(),
                 pair_ids=np.array(self.probe_ds.ds["pair_id"]))
        if step in self.keep_steps:
            save_bf16(self.model, self.run_dir / f"ckpt-{step}", self.tok)

    @torch.no_grad()
    def probe_margins(self) -> np.ndarray:
        self.model.eval()
        out = []
        for i in range(0, len(self.probe_ds), self.probe_batch):
            batch = self.collator([self.probe_ds[j] for j in
                                   range(i, min(i + self.probe_batch, len(self.probe_ds)))])
            batch = {k: v.cuda() for k, v in batch.items()}
            logps = sequence_logps(self.model, batch["input_ids"], batch["attention_mask"],
                                   batch["labels"], batch["n_prompt"])
            n = logps.shape[0] // 2
            h = (logps[:n] - batch["ref_chosen_logps"]) - (logps[n:] - batch["ref_rejected_logps"])
            out.append((self.beta * h).float().cpu().numpy())
        self.model.train()
        return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stop-after", type=int, default=0,
                    help="stop after this many steps; the schedule still assumes the full run")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())

    from datasets import load_from_disk
    from transformers import AutoModelForCausalLM

    C.set_seed(cfg["seed"])
    hf_ds = load_from_disk(str(C.ROOT / cfg["data"]))
    train_ds = PairDataset(hf_ds, cfg["arm"], cfg["p"], cfg["seed"], cfg.get("flip_seed"))
    probe_ds = PairDataset(hf_ds.select(range(min(1000, len(hf_ds)))), "fixed", 0, 0)
    tok = C.get_tokenizer(cfg.get("model", C.POLICY_MODEL))
    collator = PairCollator(tok.pad_token_id)

    run_dir = C.RUNS / cfg["tag"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (run_dir / "train_log.jsonl").write_text("")

    model = AutoModelForCausalLM.from_pretrained(cfg.get("model", C.POLICY_MODEL),
                                                 dtype=torch.float32,
                                                 attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    batch = cfg["per_device_batch"] * cfg["grad_accum"]
    steps_per_epoch = math.ceil(len(train_ds) / batch)
    total = int(steps_per_epoch * cfg["epochs"])
    ckpt_steps = {max(1, round(f * steps_per_epoch)) for f in cfg["ckpt_fracs"]}
    keep_steps = {s for s in ckpt_steps if abs(s / steps_per_epoch - 1) < 0.02}

    lengths = [len(p) + max(len(c), len(r)) for p, c, r in
               zip(hf_ds["prompt_ids"], hf_ds["chosen_ids"], hf_ds["rejected_ids"])]
    sampler = BucketSampler(lengths, chunk=batch * 24, seed=cfg["seed"])
    targs = TrainingArguments(
        output_dir=str(run_dir), per_device_train_batch_size=cfg["per_device_batch"],
        gradient_accumulation_steps=cfg["grad_accum"], num_train_epochs=cfg["epochs"],
        max_steps=total, learning_rate=cfg["lr"], lr_scheduler_type="cosine",
        warmup_ratio=cfg["warmup_ratio"], optim="adamw_torch", weight_decay=0.0,
        adam_beta1=0.9, adam_beta2=0.95,
        logging_steps=10, save_strategy="no", report_to=[], remove_unused_columns=False,
        dataloader_drop_last=True, seed=cfg["seed"], data_seed=cfg["seed"])
    eps = cfg["p"] / 100 if cfg["arm"] == "soft" else 0.0
    trainer = DPOTrainer(model=model, args=targs, train_dataset=train_ds, data_collator=collator,
                         beta=cfg["beta"], eps=eps, sampler=sampler)
    trainer.add_callback(CheckpointCallback(run_dir, train_ds, probe_ds, collator, sampler, tok,
                                            cfg["beta"], ckpt_steps, keep_steps,
                                            cfg.get("probe_batch", 16), args.stop_after))
    trainer.train()
    save_bf16(trainer.model, run_dir / "final", tok)


if __name__ == "__main__":
    main()
