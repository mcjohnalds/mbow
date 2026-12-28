import argparse
import io
import json
import re
from pathlib import Path

import torch

from .policy import FEATURES, HEADS, HISTORY, WIDTH, load


def encode(checkpoint, *, standalone=False):
    policy = load(checkpoint)
    if standalone and policy.refinements:
        raise ValueError("Choose a standalone policy")
    if policy.embed.out_features != WIDTH:
        raise ValueError(f"The browser requires width {WIDTH}")
    encoder = policy.encoder
    attention = encoder.self_attn
    with io.BytesIO() as file:

        def write(*tensors):
            file.writelines(
                tensor.detach().numpy().astype("<f4").tobytes() for tensor in tensors
            )

        write(policy.position, policy.embed.weight, policy.embed.bias)
        write(attention.in_proj_weight, attention.in_proj_bias)
        for layer in (
            attention.out_proj,
            encoder.norm1,
            encoder.linear1,
            encoder.linear2,
            encoder.norm2,
        ):
            write(layer.weight, layer.bias)
        write(policy.output.weight, policy.output.bias + policy.bias.flatten())
        file.write(int(policy.local).to_bytes(4, "little"))
        file.write(policy.history.to_bytes(4, "little"))
        size = HISTORY * FEATURES
        frames = torch.arange(size).view(1, HISTORY, FEATURES) * 2 / size - 1
        write(policy(frames).flatten()[[6, 9, 18, 30, 38]])
        if policy.refinements:
            net = next(iter(policy.refinements.values()))
            blank = bytes(4 * (1 + sum(p.numel() for p in net.parameters())))
            for head in range(len(HEADS)):
                key = str(head)
                if key not in policy.refinements:
                    file.write(blank)
                    continue
                net = policy.refinements[key]
                write(torch.tensor(net.strength))
                write(*net.parameters())
        return file.getvalue()


def export(path, preview=None, refined=None, champion=None):
    path = Path(path)
    if path.name == "best.pt" and path.is_file():
        path = path.parent
    metrics = path / "metrics.jsonl"
    if not metrics.is_file():
        raise ValueError("Expected a completed population run, e.g. runs/duel-01")
    row = json.loads(metrics.read_text().splitlines()[-1])
    scores = row.get("scores", [])
    if len(scores) != 16:
        raise ValueError("Expected final tournament scores for all 16 bots")
    winner = max(range(len(scores)), key=scores.__getitem__)
    folder = path / f"round-{row['round']}"
    bots = [encode(folder / f"{i}.pt") for i in range(len(scores))]
    extra = b""
    if champion is not None:
        candidate = encode(champion)
        if refined is not None or len(candidate) != len(bots[winner]):
            raise ValueError("Expected a standalone champion")
        bots[winner] = candidate
    if refined is not None:
        candidate = encode(refined)
        base = bots[winner]
        weights = len(base) - 4 * len(HEADS)
        if len(candidate) <= len(base) or candidate[:weights] != base[:weights]:
            raise ValueError("Expected a refinement of this roster's champion")
        bots[winner], extra = candidate[: len(base)], candidate[len(base) :]
    roster = Path("web/public/bots.bin")
    if preview is not None:
        if not re.fullmatch("[a-z0-9-]+", preview):
            raise ValueError("Use lowercase letters, digits, and hyphens for previews")
        roster = Path("web/rosters") / f"{preview}.bin"
        roster.parent.mkdir(exist_ok=True)
    pending = roster.with_suffix(".tmp")
    pending.write_bytes(bytes([winner]) + b"".join(bots) + extra)
    pending.replace(roster)
    print(f"Exported {len(bots)} bots from {folder} to {roster}. Champion {winner}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replace Hard and the full roster, or use --preview for a local copy."
    )
    parser.add_argument("run", type=Path, help="Population run directory")
    parser.add_argument("--preview", help="Local roster name for ?bots=NAME")
    replacement = parser.add_mutually_exclusive_group()
    replacement.add_argument("--refined", type=Path)
    replacement.add_argument("--champion", type=Path)
    args = parser.parse_args()
    export(args.run, args.preview, args.refined, args.champion)
