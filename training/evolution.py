import copy
import json
import time

import numpy as np
import torch
from tensordict.nn import CudaGraphModule
from torch.func import functional_call
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .arena import Arena
from .policy import HISTORY, Policy
from .train import PATIENCE, STEPS, validate

SIZE = 16
SIGMA = 0.02


def distance(paths, references):
    return torch.stack([(paths - ref).norm(dim=-1).mean(dim=-1) for ref in references], 1)


def select_elites(paths, scores, count):
    distances = distance(paths, paths)
    centers = [int(scores.argmax())]
    while len(centers) < count:
        nearest = distances[:, centers].amin(1)
        nearest[centers] = -1
        centers.append(int(nearest.argmax()))
    cells = distances[:, centers].argmin(1)
    cells[centers] = torch.arange(count)
    return [int(scores.masked_fill(cells != i, -torch.inf).argmax()) for i in range(count)]


def centered_ranks(scores):
    delta = scores[:, None] - scores
    return delta.sign().sum(1) / (2 * (len(scores) - 1))


def swap_second_half(batch):
    first, second = batch.chunk(2, dim=1)
    return torch.cat((first, second.flip(0)), dim=1)


class Matches:
    def __init__(self, policy, n, m, games):
        self.n, self.m, self.games = n, m, games
        self.device = policy.bias.device
        self.action_shape = policy.bias.shape
        width = parameters_to_vector(policy.parameters()).numel()
        self.actors = torch.empty(n, width, device=self.device)
        self.rivals = torch.empty(m, width, device=self.device)

        def forward(weights, frames):
            params = {}
            start = 0
            for name, param in policy.named_parameters():
                end = start + param.numel()
                params[name] = weights[start:end].view_as(param)
                start = end
            return functional_call(policy, params, frames)

        def decide(history, noise):
            shape = history.shape[-2:]
            frames = history.view(2, 2, n, m, games, *shape)
            actors = frames[0].transpose(0, 1).reshape(n, -1, *shape)
            rivals = frames[1].movedim(2, 0).reshape(m, -1, *shape)
            a = torch.vmap(forward)(self.actors, actors).view(n, 2, m, games, *self.action_shape)
            b = torch.vmap(forward)(self.rivals, rivals).view(m, 2, n, games, *self.action_shape)
            logits = torch.stack((a.transpose(0, 1), b.movedim(0, 2)))
            return (logits - noise).argmax(-1).byte().flatten(1, 4)

        self.decide = CudaGraphModule(decide) if policy.bias.is_cuda else decide

    def __call__(self, actors, rivals, seed, trace=False, pairwise=False):
        n, m, games = self.n, self.m, self.games
        self.actors.copy_(actors)
        self.rivals.copy_(rivals)
        seeds = np.random.default_rng(seed).integers(1, 2**32, (2, 1, m, games), dtype=np.uint32)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        shared = trace or pairwise
        noise = torch.empty(
            STEPS, 2, 2, 1 if shared else n // 2, m, games, *self.action_shape, device=self.device
        )
        noise.exponential_(generator=generator).log_()
        paths = []
        with Arena(seeds.repeat(n, 1).ravel()) as arena:
            obs = swap_second_half(arena.step())
            history = obs.to(self.device).unsqueeze(2).expand(-1, -1, HISTORY, -1).contiguous()
            for draw in noise:
                if not shared:
                    draw = draw.repeat(1, 1, 2, 1, 1, 1, 1)
                actions = self.decide(history, draw)
                inputs = swap_second_half(actions.cpu())
                obs = swap_second_half(arena.step(inputs))
                if trace:
                    world = swap_second_half(arena.step(local=(False, False)))
                    paths.append(world[0, :, :8])
                history = torch.cat((history[:, :, 1:], obs.to(self.device).unsqueeze(2)), 2)
        alive = (obs[:, :, 6] > 0).float()
        points = 0.5 + (alive[0] - alive[1]) * 0.5
        scores = (
            points.view(2, n, m, games).mean((0, 3))
            if pairwise
            else points.view(2, n, -1).mean((0, 2))
        )
        if trace:
            paths = torch.stack(paths).view(STEPS, 2, n, -1, 8).movedim(2, 0).reshape(n, -1, 8)
        return scores, paths


def evolve(start, rivals, matches, steps, rng, explore=False):
    center = start.clone()
    optimizer = torch.optim.Adam([center], lr=0.01)
    pairs = (matches.n - (len(rivals) + 1 if explore else 0)) // 2
    archive = []
    candidates = []
    seed = int(rng.integers(2**31))
    for step in range(steps):
        noise = torch.randn(pairs, len(center), device=center.device)
        actors = torch.cat((center + SIGMA * noise, center - SIGMA * noise))
        if explore:
            batch = torch.cat((actors, rivals, center[None]))
            _, paths = matches(batch, rivals, seed, trace=True)
            if not archive:
                archive.extend(paths[len(actors) : -1])
            archive.append(paths[-1])
            distances = distance(paths[: len(actors)], archive)
            scores = distances.topk(min(5, len(archive)), largest=False).values.mean(1)
        else:
            scores, _ = matches(actors, rivals, int(rng.integers(2**31)))
        plus, minus = centered_ranks(scores).chunk(2)
        center.grad = (minus - plus).to(center.device) @ noise / (2 * pairs * SIGMA)
        optimizer.step()
        if (step + 1) % 5 == 0:
            candidates.append(center.clone())
    return candidates


@torch.no_grad()
def train(
    path, updates, groups, seed, device, validation=None, commit=lambda: None, patience=PATIENCE
):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.backends.mha.set_fastpath_enabled(False)
    policy = Policy().to(device).eval()
    initial = [parameters_to_vector(Policy().parameters()) for _ in range(SIZE)]
    elites = torch.stack(initial).to(device)
    explore = Matches(policy, 2 * groups + SIZE + 1, SIZE, 2)
    exploit = Matches(policy, 2 * groups, SIZE - 1, 2)
    best = -1
    checks = {}

    def compete(elites, candidates):
        pool = torch.stack([*elites, *candidates])
        if len(pool) not in checks:
            checks[len(pool)] = Matches(policy, len(pool), SIZE, 16)
        scores, paths = checks[len(pool)](pool, elites, int(rng.integers(2**31)), trace=True)
        chosen = select_elites(paths, scores, SIZE)
        return pool[chosen], chosen, round(float(distance(paths[chosen], paths[chosen]).max()), 3)

    for cycle in range(1, updates + 1):
        parent = elites[rng.integers(SIZE)]
        trials = evolve(parent, elites, explore, 10, rng, explore=True)
        elites, discovered, _ = compete(elites, trials)
        trials = []
        for i, actor in enumerate(elites):
            rivals = torch.cat((elites[:i], elites[i + 1 :]))
            trials.extend(evolve(actor, rivals, exploit, 20, rng))
        elites, chosen, spread = compete(elites, trials)
        if not validation:
            validation = {}
            for i, actor in enumerate(elites):
                reference = copy.deepcopy(policy)
                vector_to_parameters(actor.clone(), reference.parameters())
                validation[f"initial-{i}"] = reference
        results = []
        for i, actor in enumerate(elites):
            vector_to_parameters(actor.clone(), policy.parameters())
            record, _ = validate(policy, validation)
            results.append(record)
            score = sum(r["wins"] for r in record.values()) / sum(
                sum(r.values()) for r in record.values()
            )
            state = {"local": True, "policy": policy.state_dict(), "update": cycle}
            torch.save(state, path / f"elite-{i}.pt")
            if score > best:
                best = score
                torch.save(state, path / "best.pt")
                best_cycle = cycle
        stale = cycle - best_cycle
        row = {
            "cycle": cycle,
            "seconds": round(time.monotonic() - start, 2),
            "explored": discovered,
            "selected": chosen,
            "spread": spread,
            "eval": results,
            "best_win_rate": best,
            "best_cycle": best_cycle,
            "stale": stale,
        }
        print(json.dumps(row), flush=True)
        with (path / "metrics.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        commit()
        if stale >= patience:
            break
