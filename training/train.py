from functools import partial

import numpy as np
import torch
from tensordict.nn import CudaGraphModule
from torch.func import functional_call, stack_module_state, vmap

from .arena import Arena

STEPS = 800
SIZE = 16


def sample(logits):
    return (logits - torch.empty_like(logits).exponential_().log_()).argmax(-1)


def live_slots(alive, pairs):
    groups = alive.view(pairs, -1)
    width = groups.shape[1]
    largest = int(groups.sum(1).max())
    size = 1 << (max(1, largest) - 1).bit_length()
    if size >= width:
        return torch.arange(alive.numel())
    offsets = torch.arange(pairs)[:, None] * width
    return (groups.int().topk(size, 1).indices + offsets).flatten()


def make_rollout(policy, opponent):
    def predict(frames, other, slots):
        count = len(frames)
        if slots.numel() < count:
            frames = frames.index_select(0, slots)
            other = other.index_select(0, slots)
        logits, rivals = policy(frames), opponent(other)
        if slots.numel() < count:
            logits = logits.new_zeros((count, 5, 9)).index_copy_(0, slots, logits)
            rivals = rivals.new_zeros((count, 5, 9)).index_copy_(0, slots, rivals)
        return sample(logits), sample(rivals)

    graphs = {}

    def decide(frames, other, slots):
        if not policy.bias.is_cuda:
            return predict(frames, other, slots)
        size = slots.numel()
        if size not in graphs:
            graphs[size] = CudaGraphModule(predict)
        return graphs[size](frames, other, slots)

    pairs = SIZE * opponent.count if isinstance(opponent, Population) else 1
    local = (policy.local, opponent.local)
    history = max(policy.history, opponent.history)
    return partial(rollout, decide, policy.bias.device, local, history, pairs)


@torch.no_grad()
def rollout(decide, device, local, length, pairs, seeds, side, steps=STEPS):
    with Arena(seeds, local if side == 0 else local[::-1]) as arena:
        obs = arena.step()
        history = obs.to(device).unsqueeze(2).expand(-1, -1, length, -1)
        alive = (obs[:, :, 6] > 0).all(0)
        for tick in range(steps):
            if tick % 16 == 0:
                slots = live_slots(alive, pairs).to(device)
            action, rival = decide(history[side], history[1 - side], slots)
            pair = torch.stack([action, rival] if side == 0 else [rival, action])
            obs = arena.step(pair.byte())
            alive = (obs[:, :, 6] > 0).all(0)
            if not alive.any():
                break
            history = torch.cat([history[:, :, 1:], obs.to(device).unsqueeze(2)], dim=2)

    own, enemy = obs[side, :, 6], obs[1 - side, :, 6]
    win = (own > 0) & (enemy == 0)
    loss = (enemy > 0) & (own == 0)
    return {
        "wins": int(win.sum()),
        "losses": int(loss.sum()),
        "draws": int((~win & ~loss).sum()),
    }


def evaluate(policy, opponents, count=128, seed=700001):
    results = {}
    for index, (label, opponent) in enumerate(opponents.items()):
        start = seed + index * count
        torch.manual_seed(start)
        play = make_rollout(policy, opponent)
        seeds = np.arange(start, start + count)
        scores = [play(seeds, side) for side in range(2)]
        results[label] = {
            key: sum(s[key] for s in scores) for key in ("wins", "losses", "draws")
        }
    return results


class Population:
    def __init__(self, bots, opponents=False):
        self.model = bots[0]
        self.local = self.model.local
        self.history = self.model.history
        self.bias = self.model.bias
        self.opponents = opponents
        self.count = len(bots)
        self.params, self.buffers = stack_module_state(bots)

    @torch.no_grad()
    def copy_to(self, bots):
        for name, params in self.params.items():
            torch._foreach_copy_(
                [bot.get_parameter(name) for bot in bots], params.unbind()
            )

    def __call__(self, frames):
        def predict(params, buffers, x):
            return functional_call(self.model, (params, buffers), x)

        if self.opponents:
            frames = (
                frames.unflatten(0, (SIZE, self.count, -1))
                .transpose(0, 1)
                .flatten(1, 2)
            )
        else:
            frames = frames.unflatten(0, (SIZE, -1))
        logits = vmap(predict)(self.params, self.buffers, frames)
        if self.opponents:
            logits = logits.unflatten(1, (SIZE, -1)).transpose(0, 1)
        return logits.reshape(-1, 5, 9)
