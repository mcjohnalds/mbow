import ctypes as c
import sys
from functools import cache
from pathlib import Path

import numpy as np
import torch

from .policy import FEATURES, HEADS


def score(own, enemy):
    return (own + (own > 0).float()) - (enemy + (enemy > 0).float())


@cache
def load_library():
    suffix = "dylib" if sys.platform == "darwin" else "so"
    lib = c.CDLL(str(Path(f"sim/target/release/libmbow.{suffix}").resolve()))
    lib.create_batch.argtypes = [c.c_void_p, c.c_size_t]
    lib.create_batch.restype = c.c_void_p
    lib.step_batch.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_bool, c.c_bool]
    lib.step_batch.restype = None
    lib.alternatives.argtypes = [c.c_void_p] + [c.c_size_t] * 5 + [c.c_void_p] * 2
    lib.alternatives.restype = None
    lib.free_batch.argtypes = [c.c_void_p]
    lib.free_batch.restype = None
    return lib


class Arena:
    def __init__(self, seeds, local=(True, True)):
        self.lib = load_library()
        self.local = local
        seeds = np.ascontiguousarray(seeds, dtype=np.uint32)
        self.n = len(seeds)
        self.batch = self.lib.create_batch(seeds.ctypes.data, self.n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.lib.free_batch(self.batch)
        self.batch = None

    def step(self, actions=None, *, local=None):
        if not self.batch:
            raise RuntimeError("Closed arena")
        if actions is not None:
            if actions.shape != (2, self.n, 5) or actions.dtype != torch.uint8:
                raise ValueError("Expected uint8 actions of shape [2, batch, 5]")
            actions = actions.cpu().contiguous()
        obs = torch.empty((2, self.n, FEATURES), dtype=torch.float32, device="cpu")
        self.lib.step_batch(
            self.batch,
            None if actions is None else actions.data_ptr(),
            obs.data_ptr(),
            *(local or self.local),
        )
        return obs


def alternatives(seeds, tape, side, horizon, hold):
    seeds = np.ascontiguousarray(seeds, dtype=np.uint32)
    n, steps = tape.shape[:2]
    if (
        seeds.shape != (n,)
        or tape.shape != (n, steps, 2, len(HEADS))
        or tape.dtype != torch.uint8
        or side not in (0, 1)
        or not 1 <= hold <= horizon <= steps
    ):
        raise ValueError("Invalid replay")
    tape = tape.cpu().contiguous()
    scores = torch.zeros(n, steps, len(HEADS), max(HEADS))
    load_library().alternatives(
        seeds.ctypes.data,
        n,
        steps,
        horizon,
        hold,
        side,
        tape.data_ptr(),
        scores.data_ptr(),
    )
    return scores
