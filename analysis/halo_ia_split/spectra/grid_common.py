"""Grid helpers copied verbatim from ~/ia_power_flamingo/common.py (2026-11-30):
new_grid, fft_r2c_inplace, periodic_index, log, n_threads, c_atoi. Not edited."""
import os
import re
import sys
import time
import numpy as np
import scipy.fft as _fft

_INT_RE = re.compile(r"^\s*[+-]?\d+")
def c_atoi(s):
    m = _INT_RE.match(s)
    return int(m.group(0)) if m else 0


def log(*args):
    print(*args, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Gadget-style parameter file:   Tag   value      ('%' or '#' starts a comment)
# ---------------------------------------------------------------------------
def n_threads():
    """FFT threads: OMP_NUM_THREADS like the C code, else all cores."""
    env = os.environ.get("OMP_NUM_THREADS")
    return c_atoi(env) if env else (os.cpu_count() or 1)


def new_grid(ng):
    """Zeroed real-space grid, padded to (ng, ng, 2*(ng//2+1)) float32.

    Use ``grid[..., :ng]`` for the real-space values.
    """
    return np.zeros((ng, ng, 2 * (ng // 2 + 1)), dtype=np.float32)


def fft_r2c_inplace(grid):
    """Forward real-to-complex 3D FFT in place, normalised by 1/ng^3.

    Same convention as the C ``FieldData::do_fft`` (FFTW forward sign,
    exp(-i k.x), divided by ng^3). Peak memory stays ~1 grid plus one slab.
    Returns the complex64 view of shape (ng, ng, ng//2+1).
    """
    ng = grid.shape[0]
    workers = n_threads()
    log(f"FFT by {workers} threads ...")
    cgrid = grid.view(np.complex64)
    # 2D r2c on each x-slab: slab i of the complex view occupies exactly the
    # bytes of slab i of the real grid, which is already consumed.
    for i in range(ng):
        cgrid[i] = _fft.rfft2(grid[i, :, :ng], workers=workers)
    # 1D c2c along x, in column blocks to keep the temporary small.
    step = max(1, (64 << 20) // (ng * cgrid.shape[2] * 8))
    for j0 in range(0, ng, step):
        blk = cgrid[:, j0:j0 + step, :]
        blk[...] = _fft.fft(blk, axis=0, workers=workers, overwrite_x=True)
    cgrid *= np.float32(1.0 / float(ng) ** 3)
    log("FFT and normalization done.")
    return cgrid


def periodic_index(u, ng):
    """floor(u) wrapped into [0, ng) as int64 (handles folding and negatives)."""
    return np.floor(u).astype(np.int64) % ng


