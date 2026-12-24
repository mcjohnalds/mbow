import sys
from pathlib import Path

import torch

from .policy import Policy


def export(checkpoint):
    policy = Policy().eval()
    policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    encoder = policy.encoder
    attention = encoder.self_attn
    with Path("src/policy.bin").open("wb") as file:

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


if __name__ == "__main__":
    export(sys.argv[1])
