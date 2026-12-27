import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

from .arena import Arena
from .policy import HISTORY


def scores(points):
    both_sides = (points + 1 - points.T) / 2
    return (both_sides.fill_diagonal_(0).sum(1) / (len(points) - 1)).tolist()


@torch.no_grad()
def tournament(bots, seed, steps):
    n = len(bots)
    games = 16
    device = bots[0].bias.device
    params, buffers = stack_module_state(bots)

    def forward(weights, state, frames):
        return functional_call(bots[0], (weights, state), frames)

    seeds = np.random.default_rng(seed).integers(
        1, 2**32, n * n * games, dtype=np.uint32
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    with Arena(seeds) as arena:
        obs = arena.step()
        history = obs.to(device).unsqueeze(2).expand(-1, -1, HISTORY, -1)
        for _ in range(steps):
            left, right = history.unflatten(1, (n, n, games))
            frames = torch.cat([left, right.transpose(0, 1)], 1).flatten(1, 2)
            logits = vmap(forward)(params, buffers, frames)
            noise = torch.empty_like(logits).exponential_(generator=generator).log_()
            left, right = (
                (logits - noise).argmax(-1).byte().unflatten(1, (2, n, games)).unbind(1)
            )
            actions = torch.stack([left, right.transpose(0, 1)]).flatten(1, 3)
            obs = arena.step(actions)
            history = torch.cat([history[:, :, 1:], obs.to(device).unsqueeze(2)], 2)
    alive = (obs[:, :, 6] > 0).float()
    points = 0.5 + (alive[0] - alive[1]) * 0.5
    return scores(points.view(n, n, games).mean(2))
