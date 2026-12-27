import argparse
import json
from pathlib import Path

import torch

from .policy import load
from .train import evaluate


def summarize(results):
    totals = {
        key: sum(row[key] for row in results.values())
        for key in ("wins", "losses", "draws")
    }
    return {**totals, "win_rate": totals["wins"] / sum(totals.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("opponents", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=900001)
    parser.add_argument("--per-side", type=int, default=512)
    args = parser.parse_args()
    if args.per_side < 1:
        parser.error("Use at least one game per side")
    torch.set_num_threads(2)
    policy = load(args.checkpoint)
    opponents = {str(path): load(path) for path in args.opponents}
    results = evaluate(policy, opponents, args.per_side, args.seed)
    if len(results) > 1:
        results = {"overall": summarize(results), "opponents": results}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
