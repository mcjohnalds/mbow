import torch

from .arena import alternatives
from .train import SIZE


def objective(logits, prior, cost):
    imitation = -(prior * logits.log_softmax(-1)).sum(-1)
    softened = logits / 2
    penalty = softened.logsumexp(-1) - (softened - 10 * cost).logsumexp(-1)
    return (imitation + 16 * penalty).mean()


def replay_update(
    learners,
    initial,
    optimizer,
    seeds,
    side,
    tape,
    frames,
    valid,
    batches,
    scale,
    critic=None,
):
    with torch.no_grad():
        device = learners.bias.device
        frames, mask = frames[::2], valid[::2]
        if critic is None:
            scores = alternatives(seeds[::2], tape[::2], side, 5, 1).to(device)
            scores = scores.flatten(0, 1)
            frames = frames.flatten(0, 1)
            indices = torch.multinomial(
                mask.flatten().float(), SIZE * batches * 512, replacement=True
            )
        else:
            frames, scores = critic.replay(seeds[::2], tape[::2], side, frames, mask)
            indices = torch.randint(len(frames), (SIZE * batches * 512,), device=device)
        best = (scores + learners.bias).amax(-1, keepdim=True)
        cost = best - scores
        if critic is None:
            cost = (cost / 0.35).clamp(0, 1)
        cost = cost[indices].unflatten(0, (SIZE, -1))
        frames = frames[indices]
        groups = frames.unflatten(0, (SIZE, -1))
        prior = torch.cat(
            [
                initial(chunk.flatten(0, 1)).softmax(-1).unflatten(0, (SIZE, -1))
                for chunk in groups.split(1024, 1)
            ],
            1,
        )
        if scale is None:
            scale = frames[:, -1].std(0).clamp(0.01, 1)
        frames = (frames / scale).unflatten(0, (SIZE, -1))
        learners.params["embed.weight"].mul_(scale)
    for inputs, target, penalties in zip(
        frames.split(512, 1), prior.split(512, 1), cost.split(512, 1), strict=True
    ):
        logits = learners(inputs.flatten(0, 1)).view_as(target)
        loss = objective(logits, target, penalties)
        optimizer.zero_grad(set_to_none=True)
        (loss * SIZE).backward()
        optimizer.step()
    with torch.no_grad():
        learners.params["embed.weight"].div_(scale)
    return scale
