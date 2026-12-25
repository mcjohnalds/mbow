import torch
from torch import nn
from torch.distributions import Categorical

HISTORY = 4
HEADS = (9, 3, 3, 7, 7)


class Policy(nn.Module):
    def __init__(self, local=True):
        super().__init__()
        self.local = local
        self.embed = nn.Linear(32, 64)
        self.position = nn.Parameter(torch.randn(HISTORY, 64) * 0.05)
        self.encoder = nn.TransformerEncoderLayer(64, 4, 128, dropout=0, batch_first=True)
        self.output = nn.Linear(64, len(HEADS) * max(HEADS))
        nn.init.orthogonal_(self.output.weight, gain=0.1)
        nn.init.zeros_(self.output.bias)
        bias = torch.zeros(len(HEADS), max(HEADS))
        bias[1, 0] = 1.5
        bias[2, 0] = 2.5
        bias[torch.arange(max(HEADS)) >= torch.tensor(HEADS)[:, None]] = -1e9
        self.register_buffer("bias", bias)

    def forward(self, frames):
        tokens = self.embed(frames) + self.position
        state = self.encoder(tokens)[:, -1]
        return self.output(state).view(-1, *self.bias.shape) + self.bias

    def get_dist(self, data, logits_key):
        dist = Categorical(logits=self(data["frames"]), validate_args=False)
        dist.mask = data["mask"]
        return dist


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    policy = Policy(local=state.get("local", False)).eval()
    policy.load_state_dict(state.get("policy", state))
    return policy


def load_archive(directory, device):
    opponents = {file.stem: load(file).to(device) for file in sorted(directory.glob("elite-*.pt"))}
    if not opponents:
        raise ValueError(f"No opponents found in {directory}")
    return opponents
