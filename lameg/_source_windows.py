"""Align SPM inverse time samples with the sensor epoch."""

import numpy as np


def _sample_grid(time_ms, inverse):
    """Use the original SPM sampling rate and reject incompatible sensor epochs."""
    onset = inverse.get("timeOnset", time_ms[0] / 1000)
    rate = inverse.get("Fsample")
    if rate is None and time_ms.size > 1:
        rate = 1000 * (time_ms.size - 1) / (time_ms[-1] - time_ms[0])
    if not np.isclose(1000 * onset, time_ms[0], rtol=0, atol=1e-6):
        raise ValueError("Inverse timeOnset does not match the sensor epoch.")
    if rate is not None and (not np.isfinite(rate) or rate <= 0 or not np.isclose(
            1000 * ((time_ms.size - 1) / rate + onset), time_ms[-1], rtol=0, atol=1e-6)):
        raise ValueError("Inverse Fsample does not match the sensor epoch.")
    return onset, rate


def _indices_from_woi(time_ms, window, grid):
    """Estimate samples for files missing the indices saved by process_woi.

    SPM builds a unit-step range in one-based sample coordinates *before*
    applying MATLAB fix. Comparing timestamps with the two bounds loses
    endpoints and can shift the whole window when its start is off-grid.
    """
    lower, upper = sorted(window)
    if np.isnan(window).any():
        raise ValueError("Invalid NaN in inverse.woi.")
    if time_ms.size == 1:
        return np.flatnonzero((lower <= time_ms) & (time_ms <= upper))

    onset, rate = grid
    start = max(1.0, (lower / 1000 - onset) * rate + 1)
    stop = min(time_ms.size, (upper / 1000 - onset) * rate + 1)

    # Work in integer steps. Truncating each floating-point value separately
    # can skip an interior sample when a bound is a few ulps below an integer.
    tol = 4 * np.finfo(float).eps * max(time_ms.size, abs(onset * rate))
    if stop < start - tol:
        return np.empty(0, dtype=np.intp)
    first = int(np.floor(start + tol)) - 1
    steps = int(np.floor(stop - start + tol))
    return first + np.arange(steps + 1, dtype=np.intp)


def _sensor_indices(samples, n_time, field):
    """Validate a MATLAB sample vector before converting to zero-based indices."""
    samples = np.asarray(samples)
    if samples.dtype.kind not in "iuf" or samples.squeeze().ndim > 1:
        raise ValueError(f"{field} must be a real numeric vector.")
    if (not samples.size or not np.all(np.isfinite(samples))
            or np.any(samples != np.floor(samples)) or np.any(samples < 1)
            or np.any(samples > n_time)):
        raise ValueError(f"{field} must contain valid one-based sensor sample indices.")
    indices = samples.astype(np.intp).ravel() - 1
    if np.any(np.diff(indices) <= 0):
        raise ValueError(f"{field} must be strictly increasing.")
    return indices


def _saved_indices(time_ms, inverse):
    """Read the exact times of SPM's first (or only) window, when available."""
    samples = inverse.get("It")
    pst = inverse.get("pst")
    if samples is not None:
        indices = _sensor_indices(samples, time_ms.size, "inverse.It")
    elif pst is not None:
        # Locate the nearest samples, then require their times to match below.
        indices = np.searchsorted((time_ms[:-1] + time_ms[1:]) / 2, pst)
        if not indices.size or np.any(np.diff(indices) <= 0):
            raise ValueError("Inversion samples must be nonempty and strictly increasing.")
    else:
        return None

    if pst is not None and (len(pst) != indices.size or not np.allclose(
            time_ms[indices], pst, rtol=0, atol=1e-6)):
        raise ValueError("inverse.pst does not match the selected sensor sample times.")
    return indices


def single_window_indices(time_ms, inverse):
    """Locate every row of the temporal projector without padding or trimming."""
    grid = _sample_grid(time_ms, inverse)
    windows = inverse.get("woi")
    if windows is not None and len(windows) != 1:
        raise ValueError("A single reconstruction matrix requires a single window.")
    indices = _saved_indices(time_ms, inverse)
    if indices is None:
        if windows is None:
            indices = np.arange(time_ms.size)
        else:
            indices = _indices_from_woi(time_ms, windows[0], grid)

    n_samples = inverse["TT"].shape[0]
    if not indices.size or indices.size != n_samples:
        raise ValueError(
            f"Temporal projector has {n_samples} samples but the inversion selects "
            f"{indices.size}. Check inverse.It, inverse.pst and inverse.woi."
        )
    return indices


def sliding_window_indices(time_ms, inverse, n_windows):
    """Prefer fitted indices for every window. Infer samples only for legacy files."""
    windows = inverse["woi"]
    if len(windows) != n_windows:
        raise ValueError(
            f"Sliding-window inverse has {n_windows} M matrices but "
            f"`woi` has {len(windows)} rows."
        )
    grid = _sample_grid(time_ms, inverse)
    first = _saved_indices(time_ms, inverse)
    if "It_win" in inverse:
        cells = inverse["It_win"]
        if len(cells) != n_windows:
            raise ValueError(
                f"Sliding-window inverse has {n_windows} M matrices but "
                f"inverse.It_win has {len(cells)} cells."
            )
        indices = [
            _sensor_indices(samples, time_ms.size, f"inverse.It_win{{{index}}}")
            for index, samples in enumerate(cells, start=1)
        ]
        if first is not None and not np.array_equal(indices[0], first):
            raise ValueError("inverse.It_win{1} disagrees with inverse.It or inverse.pst.")
        return indices

    return [
        first if index == 0 and first is not None else _indices_from_woi(time_ms, window, grid)
        for index, window in enumerate(windows)
    ]
