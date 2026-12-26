import io
import json
import sys
from pathlib import Path

import torch

from .policy import load


def encode(checkpoint):
    policy = load(checkpoint)
    encoder = policy.encoder
    attention = encoder.self_attn
    with io.BytesIO() as file:

        def write(*tensors):
            file.writelines(tensor.detach().numpy().astype("<f4").tobytes() for tensor in tensors)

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
        frames = torch.arange(128).view(1, 4, 32) / 64 - 1
        write(policy(frames).flatten()[[6, 9, 18, 30, 38]])
        return file.getvalue()


def export(checkpoint):
    path = Path(checkpoint)
    if path.is_dir():
        row = json.loads((path / "metrics.jsonl").read_text().splitlines()[-1])
        folder = path / f"round-{row['round']}"
        bots = [encode(folder / f"{i}.pt") for i in range(len(row["scores"]))]
        winner = row["winner"]
        Path("web/public/bots.bin").write_bytes(bytes([winner]) + b"".join(bots))
        policy = bots[winner]
    else:
        policy = encode(path)
    Path("sim/src/policy.bin").write_bytes(policy)


if __name__ == "__main__":
    export(sys.argv[1])
