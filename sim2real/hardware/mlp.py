"""Run a small trained network (exported by scripts/export_brain.py) on the
Feather, without PyTorch.

Each network is a stack of layers: out = W x + b, with ReLU between layers.
Uses ulab (CircuitPython's small numpy) when it's there, plain Python lists
otherwise. Also runs on a laptop with numpy, for checking.
"""

import json
import math
import struct

try:
    from ulab import numpy as np
    FLOAT = np.float
except ImportError:
    try:
        import numpy as np
        FLOAT = np.float32
    except ImportError:
        np = None


def _floats(data):
    return struct.unpack("<%df" % (len(data) // 4), data)


class MLP:
    def __init__(self, folder, name):
        meta = json.load(open(folder + "/" + name + ".json"))
        self.shapes = meta["layers"]  # [[n_in, n_out], ...]
        with open(folder + "/" + name + ".bin", "rb") as f:
            values = _floats(f.read())
        self.lists = []  # plain Python: (W as rows of n_in, b)
        self.arrays = []  # ulab: (W transposed, n_in x n_out, b as 1 x n_out)
        i = 0
        for n_in, n_out in self.shapes:
            w = values[i:i + n_in * n_out]
            i += n_in * n_out
            b = values[i:i + n_out]
            i += n_out
            self.lists.append(([w[r * n_in:(r + 1) * n_in] for r in range(n_out)], b))
            if np is not None:
                wt = np.array(w, dtype=FLOAT).reshape((n_out, n_in)).transpose()
                self.arrays.append((wt, np.array(b, dtype=FLOAT).reshape((1, n_out))))

    def forward(self, x):
        """x: a list of numbers. Returns a list (fast path when ulab exists)."""
        if np is None:
            return self.forward_plain(x)
        h = np.array(x, dtype=FLOAT).reshape((1, len(x)))
        last = len(self.arrays) - 1
        for k, (wt, b) in enumerate(self.arrays):
            h = np.dot(h, wt) + b
            if k < last:
                h = np.clip(h, 0, 1e9)  # ReLU
        return [float(v) for v in h.flatten()]

    def forward_plain(self, x):
        h = list(x)
        last = len(self.lists) - 1
        for k, (rows, b) in enumerate(self.lists):
            out = []
            for row, bias in zip(rows, b):
                s = bias
                for wi, hi in zip(row, h):
                    s += wi * hi
                out.append(s if k == last or s > 0 else 0.0)
            h = out
        return h


def tanh(x):
    """CircuitPython's math has no tanh on this board."""
    if x > 20:
        return 1.0
    if x < -20:
        return -1.0
    return 1 - 2 / (math.exp(2 * x) + 1)


def drive_command(actor_out):
    """The driving brain's output -> motor commands in -1..1 (tanh of the
    first half; the second half is its uncertainty, unused on the robot)."""
    n = len(actor_out) // 2
    return [tanh(v) for v in actor_out[:n]]


def bump_probability(detector_out):
    x = detector_out[0]
    if x < -40:
        return 0.0
    return 1 / (1 + math.exp(-x)) if x < 40 else 1.0
