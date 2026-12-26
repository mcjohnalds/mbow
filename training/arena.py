import ctypes as c
import sys
from functools import cache
from pathlib import Path

import numpy as np
import torch


@cache
def load_library():
    suffix = "dylib" if sys.platform == "darwin" else "so"
    lib = c.CDLL(str(Path(f"sim/target/release/libmbow.{suffix}").resolve()))
    lib.create_batch.argtypes = [c.c_void_p, c.c_size_t]
    lib.create_batch.restype = c.c_void_p
    lib.step_batch.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_bool, c.c_bool]
    lib.step_batch.restype = None
    lib.trajectory_frame.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p]
    lib.trajectory_frame.restype = None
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
        obs = torch.empty((2, self.n, 32), dtype=torch.float32, device="cpu")
        self.lib.step_batch(
            self.batch,
            None if actions is None else actions.data_ptr(),
            obs.data_ptr(),
            *(local or self.local),
        )
        return obs

    def trajectory_frame(self, side):
        if not self.batch or side not in (0, 1):
            raise ValueError("Expected an active arena and side 0 or 1")
        frame = torch.empty((self.n, 18), dtype=torch.float32, device="cpu")
        self.lib.trajectory_frame(self.batch, side, frame.data_ptr())
        return frame
