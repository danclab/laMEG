"""
Internal source reconstruction I/O helpers.

This module contains MATLAB/HDF5 inverse loading and the legacy
``load_source_time_series`` reconstruction path. Public users should import
``load_source_time_series`` from ``lameg.source``.
"""

import os
from functools import partial

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.sparse import csc_matrix, issparse

from lameg._mat_sparse import h5_to_csc, is_h5_sparse, sparse_shape
from lameg._source_windows import single_window_indices, sliding_window_indices
from lameg.invert import (
    _mat_to_csc,
    check_inversion_exists,
)
from lameg.util import load_meg_sensor_data


def _project_full_epoch(mu_matrix, sensor_data):
    """Apply a spatial filter to each trial without a temporal projection."""
    if sensor_data.ndim == 2:
        return np.asarray(mu_matrix @ sensor_data)

    # Keep the trial axis, even for one trial. Allocate the full output
    # once and limit temporary storage to one trial.
    source_ts = np.empty(
        (mu_matrix.shape[0], *sensor_data.shape[1:]),
        dtype=np.result_type(mu_matrix.dtype, sensor_data.dtype),
    )
    for trial in range(sensor_data.shape[2]):
        source_ts[:, :, trial] = mu_matrix @ sensor_data[:, :, trial]
    return source_ts


# pylint: disable=too-many-branches,too-many-statements
def load_source_time_series(
    data_fname,
    mu_matrix=None,
    inv_fname=None,
    vertices=None,
    inversion_idx=0,
):
    """
    Load or compute source-space time series from MEG data.

    Apply a supplied spatial filter to the full sensor epoch or reconstruct
    activity from an inverse stored in the MEG data file or an external file.
    Optionally restrict the reconstruction to a subset of vertices.

    Backward-compatible storage support
    -----------------------------------
    - Single-window inversions using ``inverse.M``.
    - Legacy multi-window inversions using embedded ``inverse.M_win``.
    - New disk-backed multi-window inversions using ``inverse.M_win_files``.

    For overlapping windows, source estimates are averaged sample-by-sample
    exactly as in the previous ``M_win`` implementation.

    Parameters
    ----------
    data_fname : str
        Path to the MEG dataset (SPM-compatible .mat file).
    mu_matrix : np.ndarray or scipy.sparse matrix, optional
        Spatial filter (sources × sensors) applied directly to every time point
        of each trial. Its columns must match the good MEG channels in the
        order returned by ``load_meg_sensor_data``. When supplied, no saved
        inverse or temporal projector is used.
    inv_fname : str, optional
        Path to a file containing the precomputed inverse solution. If None, the inversion stored
        within `data_fname` is used. Ignored when ``mu_matrix`` is supplied.
    vertices : list of int, optional
        List of vertex indices to extract source time series from. If None, all vertices are used.
    inversion_idx: int, optional
        Index of the saved inversion (default 0). Ignored with an explicit ``mu_matrix``.

    Returns
    -------
    source_ts : np.ndarray
        Source-space time series (sources × time, optionally × trial).
    time : np.ndarray
        Time vector in milliseconds. A supplied filter and sliding windows retain
        the full epoch. A saved single-window inverse returns the fitted samples.
    mu_matrix : np.ndarray or scipy.sparse matrix or None
        Spatial filter for the selected vertices, or None for sliding windows.

    Notes
    -----
    - If both `mu_matrix` and `inv_fname` are None, the function attempts to load the inverse
      solution embedded in `data_fname`.
    - When `vertices` is specified, only the corresponding subset of the inverse matrix is used.
    - Supports both single-trial and multi-trial MEG data structures.

    A saved single-window reconstruction uses SPM's one-based indices
    (inverse.It) and checks their times against inverse.pst when available.
    Older files can use pst alone, then woi, then the full epoch. An ambiguous
    length mismatch raises ValueError instead of padding or trimming data.

    Multi-woi behavior (embedded or external window matrices):
      - For each window i, compute mu_i = M_win[i] @ U (optionally vertex-subsetted),
        apply it at the exact samples in It_win[i] when available.
        For older files, use first-window timing and infer the rest from woi.
      - If windows overlap, average source estimates at overlapping time points
        (per source, per trial) using a per-timepoint contribution count.
      - Output has the SAME time axis as the sensor data (sources x time x trial).
    """

    sensor_data, time_ms, _ = load_meg_sensor_data(data_fname)

    # A localizer's spatial filter can be reused on a different epoch,
    # including baseline samples outside the window used to estimate it.
    if mu_matrix is not None:
        if mu_matrix.ndim != 2 or mu_matrix.shape[1] != sensor_data.shape[0]:
            raise ValueError(
                f"mu_matrix must have shape (sources, {sensor_data.shape[0]}) "
                f"for the good MEG channels, got {mu_matrix.shape}."
            )
        if vertices is not None:
            if issparse(mu_matrix) and mu_matrix.format not in ("csr", "csc"):
                mu_matrix = mu_matrix.tocsr()
            mu_matrix = mu_matrix[vertices, :]
        return _project_full_epoch(mu_matrix, sensor_data), time_ms, mu_matrix

    if inv_fname is None:
        inv_fname = data_fname

    check_inversion_exists(inv_fname, inversion_idx=inversion_idx)
    invc = _load_inverse_components(inv_fname, inversion_idx=inversion_idx)

    u_matrix = invc["U"]
    n_spatial_modes = u_matrix.shape[0]

    n_time = sensor_data.shape[1]
    n_trials = 1
    if sensor_data.ndim == 3:
        n_trials = sensor_data.shape[2]

    # ------------------------------------------------------------------
    # Multi-WOI path: legacy embedded or new disk-backed M matrices.
    # ------------------------------------------------------------------
    multi_woi = any(
        key in invc for key in ("M_win", "M_win_hdf5_paths", "M_win_files")
    )
    if multi_woi:
        loaders = _make_window_matrix_loaders(invc, inv_fname, data_fname)
        win_indices = sliding_window_indices(time_ms, invc, loaders["n_windows"])

        # Determine output source count without constructing MU for all sources.
        first_matrix = _ensure_m_orientation(
            _load_window_matrix(loaders, 0, rows=vertices),
            n_spatial_modes,
        )
        n_sources = first_matrix.shape[0]
        del first_matrix

        if sensor_data.ndim == 3:
            source_sum = np.zeros((n_sources, n_time, n_trials), dtype=float)
            count = np.zeros((n_time,), dtype=np.int32)

            for index, time_idx in enumerate(win_indices):
                if time_idx.size == 0:
                    continue

                m_i = _ensure_m_orientation(
                    _load_window_matrix(loaders, index, rows=vertices), n_spatial_modes
                )

                mu_i = m_i @ u_matrix

                for trial_idx in range(n_trials):
                    src_seg = np.asarray(mu_i @ sensor_data[:, time_idx, trial_idx])
                    source_sum[:, time_idx, trial_idx] += src_seg

                count[time_idx] += 1
                del m_i, mu_i

            nz_idx = count > 0
            source_ts = np.zeros_like(source_sum)
            source_ts[:, nz_idx, :] = source_sum[:, nz_idx, :] / count[nz_idx][None, :, None]

        else:
            source_sum = np.zeros((n_sources, n_time), dtype=float)
            count = np.zeros((n_time,), dtype=np.int32)

            for index, time_idx in enumerate(win_indices):
                if time_idx.size == 0:
                    continue

                m_i = _ensure_m_orientation(
                    _load_window_matrix(loaders, index, rows=vertices), n_spatial_modes
                )

                mu_i = m_i @ u_matrix
                src_seg = np.asarray(mu_i @ sensor_data[:, time_idx])
                source_sum[:, time_idx] += src_seg
                count[time_idx] += 1

                del m_i, mu_i, src_seg

            nz_idx = count > 0
            source_ts = np.zeros_like(source_sum)
            source_ts[:, nz_idx] = source_sum[:, nz_idx] / count[nz_idx][None, :]

        # As before, there is no single MU matrix for a sliding-window inverse.
        return source_ts, time_ms, None

    # The rows of T correspond to the samples SPM actually inverted.
    time_idx = single_window_indices(time_ms, invc)
    temp_projector_mat = invc["TT"]

    m_matrix = _ensure_m_orientation(invc["M"], n_spatial_modes)
    if vertices is not None:
        m_matrix = m_matrix[vertices, :]
    mu_matrix = m_matrix @ u_matrix

    if sensor_data.ndim == 3:
        source_ts = np.empty((mu_matrix.shape[0], time_idx.size, n_trials), dtype=float)
        for trial_idx in range(n_trials):
            yproj = sensor_data[:, time_idx, trial_idx] @ temp_projector_mat
            source_ts[:, :, trial_idx] = mu_matrix @ yproj
    else:
        yproj = sensor_data[:, time_idx] @ temp_projector_mat
        source_ts = np.asarray(mu_matrix @ yproj)

    return source_ts, time_ms[time_idx], mu_matrix


def _load_inverse_components(inv_fname, inversion_idx=0):
    """Load inverse metadata without eagerly loading window matrices."""
    try:
        return _load_hdf5_inverse_components(
            inv_fname,
            inversion_idx,
        )
    except OSError:
        return _load_mat_inverse_components(
            inv_fname,
            inversion_idx,
        )


def _read_window_samples(cells):
    """Read the vector of MATLAB cells before closing the inverse file."""
    if isinstance(cells, h5py.Dataset):
        if h5py.check_dtype(ref=cells.dtype) is None or cells.ndim > 2 or (
                cells.ndim == 2 and 1 not in cells.shape):
            raise ValueError("inverse.It_win must be a vector of MATLAB cells.")
        samples = []
        for index, ref in enumerate(cells[()].ravel(), start=1):
            obj = cells.file[ref] if ref else None
            if not isinstance(obj, h5py.Dataset) or obj.attrs.get("MATLAB_empty", False):
                raise ValueError(f"Missing sample indices in inverse.It_win{{{index}}}.")
            samples.append(obj[()])
        return samples

    # scipy.io.loadmat(simplify_cells=True) squeezes row and column cells.
    # Keep each vector intact, including windows of equal length.
    if isinstance(cells, np.ndarray) and cells.dtype == object and cells.squeeze().ndim <= 1:
        return list(cells.ravel())
    if isinstance(cells, (list, tuple)):
        return list(cells)
    raise ValueError("inverse.It_win must be a vector of MATLAB cells.")


def _load_time_fields(header, inverse, out):
    """Read SPM window metadata in MATLAB's logical array orientation."""
    if "It_win" in inverse:
        out["It_win"] = _read_window_samples(inverse["It_win"])
    for name in ("It", "pst", "woi"):
        value = inverse.get(name)
        if isinstance(value, h5py.Dataset):
            if value.attrs.get("MATLAB_empty", False):
                continue
            value = value[()].T
        if value is None or not np.size(value):
            continue
        value = np.asarray(value, dtype=float)
        if name == "woi":
            windows = np.atleast_2d(value)
            if windows.shape[1] != 2 and windows.shape[0] == 2:
                windows = windows.T
            if windows.ndim != 2 or windows.shape[1] != 2:
                raise ValueError("inverse.woi must have two columns.")
            out[name] = windows
        else:
            out[name] = value.ravel()

    if "woi" not in out and "M" not in out:
        raise ValueError("Found windowed M but no `woi` field in the inverse.")
    for name in ("Fsample", "timeOnset"):
        if name in header:
            out[name] = float(np.asarray(header[name]).item())


def _load_hdf5_inverse_components(inv_fname, inversion_idx):
    """Load inverse metadata from a MATLAB v7.3/HDF5 file."""
    with h5py.File(inv_fname, "r") as file:
        inv_root = file[
            file["D"]["other"]["inv"][inversion_idx][0]
        ]["inverse"]

        u_ref = inv_root["U"][0][0]
        u_obj = file[u_ref]
        if isinstance(u_obj, h5py.Group):
            # U maps sensors to spatial modes. A sparse U can still have an
            # all-zero final mode, so use the row count saved by MATLAB.
            u_matrix = h5_to_csc(u_obj)
        else:
            u_matrix = np.asarray(u_obj)

        temporal_projector = inv_root["T"][()].T
        temp_projector_mat = (
            temporal_projector
            @ temporal_projector.T
        )
        out = {
            "U": u_matrix,
            "TT": temp_projector_mat,
        }

        if "M_win_files" in inv_root:
            out["M_win_files"] = _h5_read_cellstr(
                file,
                inv_root["M_win_files"],
            )
            out["M_win_variable"] = (
                _h5_read_string(
                    file,
                    inv_root["M_win_variable"],
                )
                if "M_win_variable" in inv_root
                else "M_window"
            )
            out["M_win_storage"] = (
                _h5_read_string(
                    file,
                    inv_root["M_win_storage"],
                )
                if "M_win_storage" in inv_root
                else "external_per_window_v7.3"
            )

        elif "M_win" in inv_root:
            mwin_refs = np.asarray(
                inv_root["M_win"][()]
            ).squeeze()
            if mwin_refs.ndim == 0:
                mwin_refs = np.array([mwin_refs])

            out["M_win_hdf5_paths"] = [
                _h5_ref(file, ref).name
                for ref in np.asarray(
                    mwin_refs
                ).ravel(order="F")
            ]

        else:
            out["M"] = _h5_matrix_from_object(
                inv_root["M"]
            )

        _load_time_fields(file["D"], inv_root, out)
        return out


def _load_mat_inverse_components(inv_fname, inversion_idx):
    """Load inverse metadata from a pre-v7.3 MATLAB file."""
    mat = loadmat(
        inv_fname,
        simplify_cells=True,
    )
    # simplify_cells unwraps a single inversion and single-mode arrays.
    slots = mat["D"]["other"]["inv"]
    if isinstance(slots, dict):
        slots = [slots]
    inv = slots[inversion_idx]["inverse"]
    u_raw = inv["U"]
    if isinstance(u_raw, (list, tuple)) or (
            isinstance(u_raw, np.ndarray) and u_raw.dtype == object):
        u_raw = u_raw[0]

    # scipy.io.loadmat already gives samples x modes, unlike raw HDF5.
    basis = np.asarray(inv["T"])
    if basis.ndim < 2:
        basis = basis.reshape(-1, 1)
    out = {"U": _mat_to_csc(u_raw), "TT": basis @ basis.T}

    if (
        "M_win_files" in inv
        and inv["M_win_files"] is not None
    ):
        out["M_win_files"] = _normalize_string_list(
            inv["M_win_files"]
        )
        out["M_win_variable"] = _normalize_scalar_string(
            inv.get("M_win_variable"),
            default="M_window",
        )
        out["M_win_storage"] = _normalize_scalar_string(
            inv.get("M_win_storage"),
            default="external_per_window_v7.3",
        )

    elif (
        "M_win" in inv
        and inv["M_win"] is not None
    ):
        m_win_raw = inv["M_win"]
        if not isinstance(
            m_win_raw,
            (list, tuple, np.ndarray),
        ):
            m_win_raw = [m_win_raw]

        out["M_win"] = [
            matrix
            if issparse(matrix)
            else csc_matrix(matrix)
            for matrix in list(m_win_raw)
        ]

    else:
        out["M"] = _mat_to_csc(inv["M"])

    _load_time_fields(mat["D"], inv, out)
    return out


def _load_external_window_full(
    index,
    *,
    files,
    variable,
    n_spatial_modes,
):
    """Load one external window matrix in source x mode orientation."""
    return _ensure_m_orientation(
        _load_h5_matrix(
            files[index],
            variable,
        ),
        n_spatial_modes,
    )


def _load_external_window_rows(
    index,
    rows,
    *,
    files,
    variable,
    n_spatial_modes,
):
    """Load selected rows from one external window matrix."""
    return _load_h5_matrix_rows(
        files[index],
        variable,
        rows,
        n_spatial_modes,
    )


def _load_embedded_h5_window_full(
    index,
    *,
    inv_fname,
    object_paths,
    n_spatial_modes,
):
    """Load one embedded v7.3 window matrix."""
    return _ensure_m_orientation(
        _load_h5_matrix_by_path(
            inv_fname,
            object_paths[index],
        ),
        n_spatial_modes,
    )


def _load_embedded_h5_window_rows(
    index,
    rows,
    *,
    inv_fname,
    object_paths,
    n_spatial_modes,
):
    """Load selected rows from one embedded v7.3 window matrix."""
    return _load_h5_matrix_rows_by_path(
        inv_fname,
        object_paths[index],
        rows,
        n_spatial_modes,
    )


def _load_legacy_window_full(
    index,
    *,
    matrices,
    n_spatial_modes,
):
    """Load one legacy in-memory window matrix."""
    return _ensure_m_orientation(
        matrices[index],
        n_spatial_modes,
    )


def _load_legacy_window_rows(
    index,
    rows,
    *,
    matrices,
    n_spatial_modes,
):
    """Load selected rows from one legacy in-memory window matrix."""
    matrix = _load_legacy_window_full(
        index,
        matrices=matrices,
        n_spatial_modes=n_spatial_modes,
    )
    return matrix[rows, :]


def _make_window_matrix_loaders(
    invc,
    inv_fname,
    data_fname,
):
    """Create lazy full/row loaders for a sliding-window inverse."""
    n_spatial_modes = invc["U"].shape[0]

    if "M_win_files" in invc:
        stored_files = invc["M_win_files"]
        m_variable = invc.get(
            "M_win_variable",
            "M_window",
        )
        resolved_files = [
            _resolve_m_win_file(
                fname,
                inv_fname=inv_fname,
                data_fname=data_fname,
            )
            for fname in stored_files
        ]

        load_full = partial(
            _load_external_window_full,
            files=resolved_files,
            variable=m_variable,
            n_spatial_modes=n_spatial_modes,
        )
        load_rows = partial(
            _load_external_window_rows,
            files=resolved_files,
            variable=m_variable,
            n_spatial_modes=n_spatial_modes,
        )
        n_sources, _ = _h5_matrix_shape(
            resolved_files[0],
            m_variable,
            n_spatial_modes,
        )

        return {
            "n_windows": len(resolved_files),
            "n_sources": n_sources,
            "load_full": load_full,
            "load_rows": load_rows,
        }

    if "M_win_hdf5_paths" in invc:
        object_paths = invc["M_win_hdf5_paths"]

        load_full = partial(
            _load_embedded_h5_window_full,
            inv_fname=inv_fname,
            object_paths=object_paths,
            n_spatial_modes=n_spatial_modes,
        )
        load_rows = partial(
            _load_embedded_h5_window_rows,
            inv_fname=inv_fname,
            object_paths=object_paths,
            n_spatial_modes=n_spatial_modes,
        )
        n_sources, _ = _h5_matrix_shape_by_path(
            inv_fname,
            object_paths[0],
            n_spatial_modes,
        )

        return {
            "n_windows": len(object_paths),
            "n_sources": n_sources,
            "load_full": load_full,
            "load_rows": load_rows,
        }

    matrices = invc["M_win"]
    load_full = partial(
        _load_legacy_window_full,
        matrices=matrices,
        n_spatial_modes=n_spatial_modes,
    )
    load_rows = partial(
        _load_legacy_window_rows,
        matrices=matrices,
        n_spatial_modes=n_spatial_modes,
    )
    first_matrix = load_full(0)

    return {
        "n_windows": len(matrices),
        "n_sources": first_matrix.shape[0],
        "load_full": load_full,
        "load_rows": load_rows,
    }


def _load_window_matrix(loaders, index, rows=None):
    """Load a whole window matrix or a selected row subset."""
    if rows is None:
        return loaders["load_full"](index)
    return loaders["load_rows"](index, rows)



def _h5_read_cellstr(file, dataset):
    """Read a MATLAB v7.3 cell array of character vectors."""
    refs = np.asarray(dataset[()]).ravel(order="F")
    values = []
    for ref in refs:
        if isinstance(ref, h5py.Reference):
            if bool(ref):
                values.append(_h5_read_string(file, ref))
        else:
            values.append(_decode_matlab_char_array(ref))
    return values

def _h5_read_string(file, obj):
    """Read a MATLAB v7.3 char value, including a cell/reference wrapper."""
    if isinstance(obj, h5py.Reference):
        obj = file[obj]

    if isinstance(obj, h5py.Dataset):
        ref_dtype = h5py.check_dtype(ref=obj.dtype)
        if ref_dtype is not None:
            refs = np.asarray(obj[()]).ravel(order="F")
            refs = [ref for ref in refs if bool(ref)]
            if not refs:
                return ""
            return _h5_read_string(file, refs[0])
        return _decode_matlab_char_array(obj[()])

    return _decode_matlab_char_array(obj)

def _normalize_scalar_string(value, default=""):
    values = _normalize_string_list(value)
    return values[0] if values else default

def _normalize_string_list(value):
    """Normalize scipy.io.loadmat cell/string output to list[str]."""
    if value is None:
        return []

    if isinstance(value, str):
        return [value]
    if isinstance(value, bytes):
        return [value.decode("utf-8", errors="replace")]

    arr = np.asarray(value, dtype=object)
    values = []
    for item in arr.ravel(order="F"):
        while isinstance(item, np.ndarray) and item.size == 1:
            item = item.item()

        if isinstance(item, str):
            values.append(item)
        elif isinstance(item, bytes):
            values.append(item.decode("utf-8", errors="replace"))
        elif isinstance(item, np.ndarray):
            values.append(_decode_matlab_char_array(item))
        else:
            values.append(str(item))

    return values

def _decode_matlab_char_array(value):
    """Decode a MATLAB char array read through h5py or scipy.io.loadmat."""
    arr = np.asarray(value)
    result = str(value)

    if arr.size == 0:
        result = ""

    elif arr.dtype.kind == "U":
        result = "".join(
            arr.ravel(order="F").tolist()
        ).rstrip("\x00")

    elif arr.dtype.kind == "S":
        result = b"".join(
            arr.ravel(order="F").tolist()
        ).decode(
            "utf-8",
            errors="replace",
        ).rstrip("\x00")

    elif np.issubdtype(
        arr.dtype,
        np.integer,
    ):
        codes = arr.astype(
            np.uint32,
            copy=False,
        ).ravel(order="F")
        result = "".join(
            chr(int(code))
            for code in codes
            if int(code) != 0
        )

    elif arr.size == 1:
        item = arr.item()
        result = (
            item.decode(
                "utf-8",
                errors="replace",
            )
            if isinstance(item, bytes)
            else str(item)
        )

    return result

def _load_h5_matrix_rows(file_name, object_name, rows, n_spatial_modes):
    """Read selected logical source rows from one v7.3 MAT/HDF5 matrix."""
    with h5py.File(file_name, "r") as file:
        if object_name not in file:
            raise KeyError(f"{object_name!r} not found in {file_name!r}.")
        return _h5_matrix_rows_from_object(file[object_name], rows, n_spatial_modes)

def _load_h5_matrix_rows_by_path(file_name, object_path, rows, n_spatial_modes):
    """Read selected logical source rows from an internal HDF5 object path."""
    with h5py.File(file_name, "r") as file:
        return _h5_matrix_rows_from_object(file[object_path], rows, n_spatial_modes)

def _h5_matrix_rows_from_object(obj, rows, n_spatial_modes):
    """Read selected logical source rows from a MATLAB v7.3 matrix object.

    Dense MATLAB arrays are commonly exposed by h5py with transposed dimensions.
    This helper detects that orientation from ``n_spatial_modes`` and performs
    the row selection before materializing the matrix in Python.
    """
    rows = np.asarray(rows, dtype=np.int64).ravel()
    if rows.size == 0:
        return np.empty((0, n_spatial_modes), dtype=float)
    if np.any(rows < 0):
        raise IndexError("Source row indices must be non-negative.")

    if is_h5_sparse(obj):
        # A requested vertex indexes a source, even when its entire row of
        # weights is zero. Recover the full shape before selecting vertices.
        matrix = _ensure_m_orientation(h5_to_csc(obj), n_spatial_modes)
        if rows.max() >= matrix.shape[0]:
            raise IndexError("Source row index exceeds inverse matrix dimensions.")
        return matrix[rows, :]

    if not isinstance(obj, h5py.Dataset):
        raise TypeError(f"Unsupported HDF5 MATLAB matrix object: {type(obj)!r}")

    if obj.ndim != 2:
        raise ValueError(f"Expected a 2-D inverse matrix, got shape {obj.shape}.")

    # h5py requires increasing, unique indices. Read each source once, then
    # restore the caller's order and any repeated vertices with inverse_idx.
    unique_rows, inverse_idx = np.unique(rows, return_inverse=True)

    if obj.shape[1] == n_spatial_modes:
        if unique_rows[-1] >= obj.shape[0]:
            raise IndexError("Source row index exceeds inverse matrix dimensions.")
        selected = np.asarray(obj[unique_rows, :])

    elif obj.shape[0] == n_spatial_modes:
        if unique_rows[-1] >= obj.shape[1]:
            raise IndexError("Source row index exceeds inverse matrix dimensions.")
        selected = np.asarray(obj[:, unique_rows]).T

    else:
        raise ValueError(
            "Window inverse matrix is incompatible with inverse.U: "
            f"stored shape={obj.shape}, expected one dimension to equal "
            f"{n_spatial_modes} spatial modes."
        )

    return selected[inverse_idx, :]

def _h5_matrix_shape(file_name, object_name, n_spatial_modes):
    """Return logical matrix shape without loading a dense matrix."""
    with h5py.File(file_name, "r") as file:
        if object_name not in file:
            raise KeyError(f"{object_name!r} not found in {file_name!r}.")
        return _h5_matrix_shape_from_object(file[object_name], n_spatial_modes)

def _h5_matrix_shape_by_path(file_name, object_path, n_spatial_modes):
    """Return logical matrix shape for a known internal HDF5 object path."""
    with h5py.File(file_name, "r") as file:
        return _h5_matrix_shape_from_object(file[object_path], n_spatial_modes)

def _h5_matrix_shape_from_object(obj, n_spatial_modes):
    """Return logical ``(n_sources, n_spatial_modes)`` for a v7.3 matrix."""
    if is_h5_sparse(obj):
        # Native MATLAB sparse groups store their dimensions separately from
        # their weights, so a shape query can skip reading the coefficients.
        shape = sparse_shape(obj)
    elif isinstance(obj, h5py.Dataset) and obj.ndim == 2:
        shape = obj.shape
    else:
        raise TypeError(f"Unsupported HDF5 MATLAB matrix object: {type(obj)!r}")
    return shape[::-1] if _m_needs_transpose(shape, n_spatial_modes) else shape


def _m_needs_transpose(shape, n_spatial_modes):
    # M must multiply U as (sources × modes) @ (modes × sensors). U gives
    # us the mode count. For square M both axes match, so keep the stored order.
    if shape[1] == n_spatial_modes:
        return False
    if shape[0] == n_spatial_modes:
        return True
    raise ValueError(
        "Window inverse matrix is incompatible with inverse.U: "
        f"stored shape={shape}, expected one dimension to equal "
        f"{n_spatial_modes} spatial modes."
    )

def _ensure_m_orientation(m_matrix, n_spatial_modes):
    """Ensure M is sources x spatial_modes.

    MATLAB v7.3 dense arrays can appear transposed when accessed directly via
    h5py. Sparse MATLAB matrices retain their logical dimensions. This check
    makes the loader robust to either representation.
    """
    if m_matrix.ndim != 2:
        raise ValueError(f"Expected a 2-D inverse matrix, got shape {m_matrix.shape}.")

    if _m_needs_transpose(m_matrix.shape, n_spatial_modes):
        return m_matrix.T.tocsc() if issparse(m_matrix) else m_matrix.T
    return m_matrix

def _load_h5_matrix(file_name, object_name):
    """Load one dense/sparse matrix from a MATLAB v7.3 HDF5 file."""
    with h5py.File(file_name, "r") as file:
        if object_name not in file:
            raise KeyError(f"{object_name!r} not found in {file_name!r}.")
        return _h5_matrix_from_object(file[object_name])

def _load_h5_matrix_by_path(file_name, object_path):
    """Load one matrix from a known internal HDF5 object path."""
    with h5py.File(file_name, "r") as file:
        return _h5_matrix_from_object(file[object_path])

def _resolve_m_win_file(stored_path, inv_fname, data_fname):
    """Resolve a stored M-window path relative to inverse/data locations."""
    stored_path = os.fspath(stored_path).strip()
    if not stored_path:
        raise ValueError("Encountered an empty entry in inverse.M_win_files.")

    # Files are normally generated on POSIX, but normalizing backslashes makes
    # copied inversions a little more portable.
    stored_path = stored_path.replace("\\", os.sep)

    if os.path.isabs(stored_path):
        candidates = [stored_path]
    else:
        candidates = []
        for base_file in (inv_fname, data_fname):
            if base_file is None:
                continue
            candidate = os.path.normpath(
                os.path.join(os.path.dirname(os.path.abspath(base_file)), stored_path)
            )
            if candidate not in candidates:
                candidates.append(candidate)

    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not locate external sliding-window inverse matrix. "
        f"Stored path: {stored_path!r}; tried: {candidates!r}."
    )

def _h5_matrix_from_object(obj):
    """Convert a MATLAB v7.3 dense/sparse matrix object to NumPy/SciPy."""
    if is_h5_sparse(obj):
        return h5_to_csc(obj)
    if isinstance(obj, h5py.Dataset):
        return np.asarray(obj[()])
    raise TypeError(f"Unsupported HDF5 MATLAB matrix object: {type(obj)!r}")

def _h5_ref(file, ref):
    return file[ref]
