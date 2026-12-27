import torch
from torch import nn
from torch.distributions import Categorical

WIDTH = 128
HISTORY = 34
HEADS = (9, 3, 3, 7, 7)


class Policy(nn.Module):
    def __init__(self, local=True, history=4, width=WIDTH):
        super().__init__()
        self.local = local
        if not 1 <= history <= HISTORY:
            raise ValueError("Invalid history length")
        self.history = history
        self.embed = nn.Linear(32, width)
        self.position = nn.Parameter(torch.randn(HISTORY, width) * 0.05)
        self.encoder = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0, batch_first=True
        )
        self.output = nn.Linear(width, len(HEADS) * max(HEADS))
        nn.init.orthogonal_(self.output.weight, gain=0.1)
        nn.init.zeros_(self.output.bias)
        bias = torch.zeros(len(HEADS), max(HEADS))
        bias[1, 0] = 1.5
        bias[2, 0] = 2.5
        bias[torch.arange(max(HEADS)) >= torch.tensor(HEADS)[:, None]] = -1e9
        self.register_buffer("bias", bias)

    def forward(self, frames):
        tokens = self.embed(frames[:, -self.history :]) + self.position[-self.history :]
        layer = self.encoder
        last = tokens[:, -1:]
        context = layer.self_attn(last, tokens, tokens, need_weights=False)[0]
        state = layer.norm1(last + context)
        state = layer.norm2(
            state + layer.linear2(layer.activation(layer.linear1(state)))
        )
        return self.output(state).view(-1, *self.bias.shape) + self.bias

    def get_dist(self, data, logits_key):
        dist = Categorical(logits=self(data["frames"]), validate_args=False)
        dist.mask = data["mask"]
        return dist


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    weights = state.get("policy", state)
    length, width = weights["position"].shape
    policy = Policy(
        state.get("local", False), state.get("history", length), width
    ).eval()
    if length < HISTORY:
        weights["position"] = torch.cat(
            (policy.position[:-length].detach(), weights["position"])
        )
    policy.load_state_dict(weights)
    return policy
