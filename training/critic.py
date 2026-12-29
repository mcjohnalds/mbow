import io
import json

import torch
from torch import nn

from .arena import ongoing, outcome, successors
from .policy import FEATURES, HEADS
from .selfplay import returns
from .train import STEPS


class Critic(nn.Module):
    def __init__(self, device, mode):
        super().__init__()
        self.mode = mode
        self.net = nn.Sequential(
            nn.Linear(2 * FEATURES, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 1, bias=False),
        ).to(device)
        self.optimizer = torch.optim.AdamW(
            self.parameters(), lr=0.002, fused=next(self.parameters()).is_cuda
        )
        self.metrics = []

    def forward(self, states):
        first = self.net(states.flatten(-2))
        second = self.net(states.flip(-2).flatten(-2))
        return (first - second).squeeze(-1)

    @torch.no_grad()
    def values(self, states):
        flat = states.reshape(-1, 2, FEATURES)
        return torch.cat([self(x).sigmoid() for x in flat.split(65536)]).view(
            states.shape[:-2]
        )

    def advantages(self, pairs, valid):
        target = outcome(pairs[:, -1])
        indices = torch.multinomial(
            valid.flatten().float(), 32 * 2048, replacement=True
        )
        game, tick = indices // valid.size(1), indices % valid.size(1)
        examples = pairs[game, tick]
        labels = target[game]
        before = self.values(examples)
        self.metrics.append(
            {
                "decisive": int((target != 0.5).sum()),
                "games": len(target),
                "mean_length": valid.sum().item() / len(target),
                "mse": (before - labels).square().mean().item(),
                "constant_mse": (0.5 - labels).square().mean().item(),
            }
        )
        with torch.enable_grad():
            for batch, goals in zip(
                examples.split(2048), labels.split(2048), strict=True
            ):
                loss = nn.functional.binary_cross_entropy_with_logits(
                    self(batch), goals
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
        values = self.values(pairs[:, :-1])
        values = torch.where(valid, values, target[:, None])
        gain = returns(torch.cat([values, target[:, None]], 1))
        return torch.cat([gain, -gain])

    @torch.no_grad()
    def replay(self, seeds, tape, side, frames, valid):
        ticks = torch.multinomial(valid.float(), 16, replacement=True).sort(1).values
        if self.mode == "one-step":
            ends = ticks + 1
        else:
            remaining = valid.sum(1, keepdim=True) - ticks
            u = torch.rand_like(ticks, dtype=torch.float)
            delay = (u * (remaining + 1).log()).exp().long()
            ends = ticks + delay.minimum(remaining)
        states = successors(seeds, tape, side, ticks, ends).to(frames.device)
        live = ongoing(states) & (ends[..., None] < STEPS)
        points = torch.where(live, self.values(states), outcome(states))
        scores = torch.stack(
            [
                nn.functional.pad(head, (0, max(HEADS) - head.size(-1)))
                for head in points.flatten(0, 1).split(HEADS, -1)
            ],
            1,
        )
        rows = torch.arange(len(seeds), device=frames.device)[:, None]
        return frames[rows, ticks].flatten(0, 1), scores

    def save(self, result):
        buf = io.BytesIO()
        torch.save(self.state_dict(), buf)
        result["critic.pt"] = buf.getvalue()
        row = json.loads(result["metrics.jsonl"])
        row["critic_replay"] = self.mode
        row["critic"] = self.metrics
        result["metrics.jsonl"] = (json.dumps(row) + "\n").encode()
