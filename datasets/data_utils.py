import numpy as np
import os
import glob
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

def _load_single(path: str):
    """Load one CSV, normalise timestamp, append dt column."""
    try:
        # CSV has a header row: timestamp,x,y,theta,v,omega,v_cmd,omega_cmd
        raw = np.loadtxt(path, delimiter=',', skiprows=1)
    except Exception as e:
        print(f'[WARN] Could not load {path}: {e}')
        return None
 
    if raw.ndim != 2 or raw.shape[1] != 8:
        print(f'[WARN] Unexpected shape {raw.shape} in {path} — skipping.')
        return None
 
    if raw.shape[0] < 2:
        print(f'[WARN] Too few rows ({raw.shape[0]}) in {path} — skipping.')
        return None
 
    # ── Normalise timestamp to start at 0 ────────────────────────────────────
    raw[:, 0] -= raw[0, 0]
 
    # ── Compute dt column ─────────────────────────────────────────────────────
    dt      = np.diff(raw[:, 0])          # length N-1
    dt      = np.append(dt, dt[-1])       # repeat last to keep length N
    dt      = dt.reshape(-1, 1)
 
    # ── Concatenate → (N, 9) ──────────────────────────────────────────────────
    run = np.hstack([raw, dt])
 
    return run

def _print_summary(runs: list, paths: list, COL:dict):
    """Print a formatted summary table of all loaded runs."""
    header = (
        f"{'Run':<5} {'File':<35} {'Samples':>8} "
        f"{'Duration(s)':>12} {'Mean dt(ms)':>12} {'Hz':>8}"
    )
    print('\n' + '─' * len(header))
    print(header)
    print('─' * len(header))
 
    for i, (run, path) in enumerate(zip(runs, paths)):
        fname    = os.path.basename(path)
        n        = run.shape[0]
        duration = run[-1, COL['t']]
        mean_dt  = run[:, COL['dt']].mean() * 1000.0
        hz       = 1000.0 / mean_dt
        print(f'{i:<5} {fname:<35} {n:>8} {duration:>12.2f} {mean_dt:>12.2f} {hz:>8.1f}')
 
    print('─' * len(header))
    total = sum(r.shape[0] for r in runs)
    print(f'Total: {len(runs)} runs  |  {total} samples\n')



def _preprocess_single(
    run:        np.ndarray,
    target_hz:  float,
    filter_cols: list,
    sg_window:  int,
    sg_poly:    int,
    COL:    dict
) -> np.ndarray:
    """Resample then filter one run."""
 
    dt_uniform = 1.0 / target_hz
    t_raw      = run[:, COL['t']]           # already normalised to start at 0
    t_end      = t_raw[-1]
 
    # ── 1. Build uniform time grid ────────────────────────────────────────────
    t_new = np.arange(0.0, t_end, dt_uniform)
 
    # ── 2. Interpolate all data columns onto uniform grid ─────────────────────
    #    Skip col 0 (t) and col 8 (dt) — we rebuild those
    data_cols = list(range(1, 8))   # x, y, theta, v, omega, v_cmd, omega_cmd
 
    resampled = np.zeros((len(t_new), 9))
    resampled[:, COL['t']] = t_new
 
    for c in data_cols:
        f = interp1d(t_raw, run[:, c], kind='linear',
                     bounds_error=False, fill_value='extrapolate')
        resampled[:, c] = f(t_new)
 
    # Recompute uniform dt column
    resampled[:, COL['dt']] = dt_uniform
 
    # ── 3. Savitzky-Golay filter on selected columns ───────────────────────────
    #    Clamp window to signal length if run is short
    win = min(sg_window, len(t_new) if len(t_new) % 2 == 1 else len(t_new) - 1)
    win = max(win, sg_poly + 1)   # window must exceed poly order
    if win % 2 == 0:
        win += 1
 
    for col_name in filter_cols:
        c = COL[col_name]
        resampled[:, c] = savgol_filter(resampled[:, c], win, sg_poly)
 
    return resampled


def chunk_runs(
    runs:       list,
    chunk_size: int,
    COL : dict,
    verbose:    bool = True) -> list:
    """
    Break each run into non-overlapping fixed-length chunks.
    Tail samples that don't fill a complete chunk are discarded.
 
    Parameters
    ----------
    runs       : list of (N, 9) arrays — must have uniform dt (post preprocess_runs)
    chunk_size : number of samples per chunk
    verbose    : print per-run breakdown
 
    Returns
    -------
    list of (chunk_size, 9) arrays — flat list across all runs.
    t column in each chunk is re-normalised to start at 0.
    """
    if chunk_size < 2:
        raise ValueError(f'chunk_size must be >= 2, got {chunk_size}')
 
    chunks    = []
    discarded = 0
 
    for i, run in enumerate(runs):
        n         = run.shape[0]
        n_chunks  = n // chunk_size
        remainder = n % chunk_size
        dt_s      = run[0, COL['dt']]
 
        for k in range(n_chunks):
            chunk = run[k * chunk_size : (k + 1) * chunk_size].copy()
            chunk[:, COL['t']] -= chunk[0, COL['t']]   # re-normalise t to 0
            chunks.append(chunk)
 
        discarded += remainder
 
        if verbose:
            print(f'  Run {i}: {n} samples ({n * dt_s:.1f}s)  →  '
                  f'{n_chunks} chunks × {chunk_size} samples '
                  f'({chunk_size * dt_s:.2f}s each) | '
                  f'discarded {remainder} tail samples')
 
    if verbose and chunks:
        dt_s = chunks[0][0, COL['dt']]
        print(f'\n  Total chunks  : {len(chunks)}')
        print(f'  Chunk length  : {chunk_size} samples = {chunk_size * dt_s:.2f} s')
        print(f'  Discarded     : {discarded} tail samples across all runs\n')
 
    return chunks
 