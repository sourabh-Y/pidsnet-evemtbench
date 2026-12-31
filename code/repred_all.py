"""Rewrite runs/<tag>_pred.csv for finished runs so they also hold pg_hat2 (best fault class), p_nf and p_none,
which fuse_eval.py needs. Reuses each run's saved model and its recorded arguments; no training.

  python code\\repred_all.py runs nocw --gpu 0        (CPU: --gpu -1)

The second argument keeps only tags that contain it (default: nocw = the final recipe).
Runs whose prediction file already has pg_hat2 are skipped, so the loop can be stopped and restarted.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import train_base  # noqa: E402

SKIP = {"force", "eval_only", "repred", "gpu"}


def argv_from(args, gpu):
    v = []
    for k, x in args.items():
        if k in SKIP or x is None or isinstance(x, bool):
            continue
        v += [f"--{k}"] + ([str(e) for e in x] if isinstance(x, list) else [str(x)])
    return v + ["--gpu", str(gpu), "--repred"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="?", default="runs")
    p.add_argument("filter", nargs="?", default="nocw")
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    todo = []
    for f in sorted(Path(a.runs).glob("*.json")):
        tag = f.stem
        if "_eval_" in tag or a.filter not in tag or not (f.parent / f"{tag}.pt").exists():
            continue
        pred = f.parent / f"{tag}_pred.csv"
        if pred.exists() and "pg_hat2" in pred.open().readline():
            continue
        todo.append(f)
    print(f"{len(todo)} runs to re-predict")
    for i, f in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}]")
        try:
            train_base.main(argv_from(json.load(open(f))["args"], a.gpu))
        except Exception:
            traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
