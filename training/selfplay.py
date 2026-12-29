import numpy as np
import torch
from tensordict.nn import CudaGraphModule

from .arena import Arena, ongoing, score
from .train import sample


def log_probs(logits, actions):
    return logits.log_softmax(-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)


def returns(margins, discount=0.96):
    rewards = margins.diff(dim=1)
    for t in range(rewards.size(1) - 2, -1, -1):
        rewards[:, t] += discount * rewards[:, t + 1]
    return rewards


@torch.no_grad()
def trace(predict, seeds, length, steps, device, critic=None):
    with Arena(seeds) as arena:
        obs = arena.step().flatten(0, 1).to(device)
        history = obs[:, None].expand(-1, length, -1).contiguous()
        frames, actions, old = [obs], [], []
        for _ in range(steps):
            action, logp = predict(history)
            obs = arena.step(action.view(2, len(seeds), -1)).flatten(0, 1).to(device)
            history = torch.cat([history[:, 1:], obs[:, None]], 1)
            frames.append(obs)
            actions.append(action.clone())
            old.append(logp.clone())
            if (
                critic is not None
                and len(actions) % 32 == 0
                and not ongoing(obs.unflatten(0, (2, -1)).transpose(0, 1)).any()
            ):
                break

    states = torch.stack(frames, 1)
    pairs = states.unflatten(0, (2, -1)).movedim(0, 2)
    valid = ongoing(pairs[:, :-1])
    if critic is None:
        health = states[:, :, 6].view(2, len(seeds), -1)
        margin = score(health, health.flip(0)).flatten(0, 1)
        advantage = returns(margin)
    else:
        advantage = critic.advantages(pairs, valid)
    live = valid.repeat(2, 1)
    prefix = states[:, :1].expand(-1, length - 1, -1)
    frames = torch.cat([prefix, states[:, :-1]], 1).unfold(1, length, 1).transpose(2, 3)
    return frames, torch.stack(actions, 1), torch.stack(old, 1), advantage, live


def collect(predict, seeds, length, steps, device):
    frames, actions, old, advantage, live = trace(predict, seeds, length, steps, device)
    advantage = advantage[live]
    return (
        frames[live],
        actions[live].long(),
        old[live],
        advantage / advantage.std().clamp_min(0.01),
    )


def policy_loss(logp, old, gain):
    ratio = (logp - old).sum(-1).exp()
    return -torch.minimum(ratio * gain, ratio.clamp(0.8, 1.2) * gain).mean()


def self_play(policy, seed, updates, count=384, steps=96):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = policy.bias.device
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=0.0001, fused=policy.bias.is_cuda
    )

    def predict(frames):
        logits = policy(frames)
        actions = sample(logits)
        return actions.byte(), log_probs(logits, actions)

    if policy.bias.is_cuda:
        predict = CudaGraphModule(predict)
    for _ in range(updates):
        seeds = rng.integers(1, 2**32, count, dtype=np.uint32)
        frames, actions, old, advantage = collect(
            predict, seeds, policy.history, steps, device
        )
        for _ in range(2):
            for idx in torch.randperm(len(frames), device=device).split(4096):
                logp = log_probs(policy(frames[idx]), actions[idx])
                loss = policy_loss(logp, old[idx], advantage[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
