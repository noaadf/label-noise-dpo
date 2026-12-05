"""Write the training configs of every experiment in the report.

Each group goes to configs/<group>/<tag>.json, plus a job list jobs/<group>.json for
run_queue.py. Groups that train on a random subset of pairs (curve, kr) also save that
subset next to the full cache, so the reference log-prob caches must exist first.

    python src/make_configs.py offline smoothing curve flip_sets kr kr_beta
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import common as C

BASE = {"epochs": 3.0, "lr": 2e-6, "per_device_batch": 2, "grad_accum": 8, "max_len": 1024,
        "max_prompt_len": 512, "warmup_ratio": 0.05, "ckpt_fracs": [0.25, 0.5, 1.0, 2.0, 3.0]}
OFFLINE = "data/tok_cache/train_L1024_P512"
KR = "data/tok_cache_kr/train_L1024_P512"
KR_LONG = "data/tok_cache_kr_long/train_L1536_P512"   # answers of up to 1,024 tokens
KR_7B = "data/tok_cache_kr7b/train_L1024_P512"        # answers written by Qwen2.5-7B


def config(tag: str, data: str, p: float = 0, beta: float = 0.1, seed: int = 0,
           arm: str = "fixed", **extra) -> dict:
    return {**BASE, "tag": tag, "data": data, "arm": arm, "p": p, "beta": beta, "seed": seed,
            **extra}


def subset(src: str, n: int, seed: int, sort: bool, name: str) -> str:
    """Saves n random pairs of a cached dataset and returns the new path."""
    from datasets import load_from_disk

    out = f"{src.rsplit('/', 1)[0]}/{name}"
    if not (C.ROOT / out).exists():
        ds = load_from_disk(str(C.ROOT / src))
        idx = np.random.default_rng(seed).permutation(len(ds))[:n]
        ds.select(sorted(idx) if sort else idx.tolist()).save_to_disk(str(C.ROOT / out))
    return out


def offline() -> list[dict]:
    cfgs = [config(f"fixed_p{p}_b{b:g}_s{s}", OFFLINE, p, b, s)
            for s in (0, 1) for p in (0, 5, 10, 20, 40) for b in (0.01, 0.03, 0.1, 0.3)]
    cfgs += [config(f"fixed_p50_b0.1_s{s}", OFFLINE, 50, seed=s) for s in range(4)]
    return cfgs + [config("fixed_p100_b0.1_s0", OFFLINE, 100)]


def smoothing() -> list[dict]:
    return [config(f"{arm}_p{p}_b0.1_s{s}", OFFLINE, p, seed=s, arm=arm)
            for arm in ("soft", "resampled") for p in (20, 40) for s in (0, 1)]


def curve() -> list[dict]:
    # Nested subsets: every smaller subset is a prefix of the same permutation.
    return [config(f"curve_n{n}_b0.1_s{s}", subset(OFFLINE, n, 20261116, False, f"curve_n{n}"),
                   seed=s)
            for n in (100, 200, 400, 800, 7200, 12800, 16200) for s in (0, 1)]


def flip_sets() -> list[dict]:
    return [config(f"flipset{f}_p40_b0.1_s{s}", OFFLINE, 40, seed=s, flip_seed=f)
            for f in (11, 22, 33, 44) for s in (0, 1)]


def batch128() -> list[dict]:
    return [config(f"b128_p{p}_b0.1_s{s}", OFFLINE, p, seed=s, grad_accum=64)
            for p in (0, 20, 40) for s in (0, 1)]


def kr() -> list[dict]:
    cfgs = [config(f"kr_p{p}_b0.1_s{s}", KR, p, seed=s) for p in (0, 20, 40, 50) for s in (0, 1)]
    cfgs.append(config("kr_p100_b0.1_s0", KR, 100))
    small = subset(KR, 800, 20261119, True, "train800_L1024_P512")
    cfgs += [config("kr_n800_b0.1_s0", small), config("kr_n800_p50_b0.1_s0", small, 50)]
    return cfgs + [config(f"kr_soft_p40_b0.1_s{s}", KR, 40, seed=s, arm="soft") for s in (0, 1)]


def kr_beta() -> list[dict]:
    cfgs = [config(f"kr_p0_b{b:g}_s0", KR, 0, b) for b in (0.03, 0.15, 0.3, 0.5)]
    return cfgs + [config(f"kr_p40_b{b:g}_s0", KR, 40, b) for b in (0.03, 0.3)]


def kr_long() -> list[dict]:
    return [config(f"krlong_p{p}_b{b:g}_s0", KR_LONG, p, b, max_len=1536, probe_batch=4)
            for b in (0.1, 0.06) for p in (0, 20, 40, 50)]


def kr7b() -> list[dict]:
    return [config(f"kr7b_p{p}_b0.1_s0", KR_7B, p, ckpt_fracs=[1.0, 3.0], probe_batch=4)
            for p in (0, 50)]


GROUPS = {f.__name__: f for f in (offline, smoothing, curve, flip_sets, batch128, kr, kr_beta,
                                  kr_long, kr7b)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", choices=sorted(GROUPS))
    args = ap.parse_args()
    for group in args.groups:
        paths = []
        for cfg in GROUPS[group]():
            path = C.ROOT / "configs" / group / f"{cfg['tag']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cfg, indent=2))
            paths.append(str(path.relative_to(C.ROOT)))
        C.write_json(C.ROOT / "jobs" / f"{group}.json", paths)
        print(f"{group}: {len(paths)} configs")


if __name__ == "__main__":
    main()
