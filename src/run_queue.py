"""Run a list of training configs, one run per GPU, several GPUs in parallel.

Independent single-GPU runs are much faster here than one multi-GPU run: at this batch
size a 4-GPU data-parallel run was only about 1.3 times faster than a single GPU.

    python src/run_queue.py --jobs jobs/offline.json --gpus 0,1,2,3

A run whose directory already contains DONE is skipped, so the queue can be restarted.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import time
from pathlib import Path

import common as C


def worker(gpu: str, jobs: mp.Queue) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    while True:
        try:
            config = C.ROOT / jobs.get_nowait()
        except queue.Empty:
            return
        tag = json.loads(config.read_text())["tag"]
        run_dir = C.RUNS / tag
        if (run_dir / "DONE").exists():
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(run_dir / "job.log", "w") as log:
            rc = subprocess.call([sys.executable, str(Path(__file__).with_name("train_dpo.py")),
                                  "--config", str(config)], env=env, stdout=log,
                                 stderr=subprocess.STDOUT)
        minutes = (time.time() - t0) / 60
        if rc == 0:
            (run_dir / "DONE").write_text(f"{minutes:.1f} min\n")
        print(f"gpu {gpu}: {tag} {'done' if rc == 0 else f'failed (exit {rc})'}, "
              f"{minutes:.1f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="json file with a list of config paths")
    ap.add_argument("--gpus", default="0,1,2,3")
    args = ap.parse_args()

    jobs = mp.Queue()
    for config in C.read_json(args.jobs):
        jobs.put(config)
    procs = [mp.Process(target=worker, args=(gpu, jobs)) for gpu in args.gpus.split(",")]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
