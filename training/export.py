import sys
from pathlib import Path

import torch

from .policy import load


def export(checkpoint):
    policy = load(checkpoint)
    encoder = policy.encoder
    attention = encoder.self_attn
    with Path("sim/src/policy.bin").open("wb") as file:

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


if __name__ == "__main__":
    export(sys.argv[1])
