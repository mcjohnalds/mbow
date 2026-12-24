import argparse
import json
from pathlib import Path

import torch

from .policy import Policy
from .train import evaluate


def load(path):
    policy = Policy().eval()
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("opponents", type=Path, nargs="*")
    parser.add_argument("--seed", type=int, default=900001)
    parser.add_argument("--per-side", type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(2)
    policy = load(args.checkpoint)
    opponents = {"still": "still", "strafe": "strafe"}
    opponents.update({str(path): load(path) for path in args.opponents})
    torch.manual_seed(args.seed)
    print(json.dumps(evaluate(policy, opponents, args.per_side, args.seed), indent=2))


if __name__ == "__main__":
    main()
