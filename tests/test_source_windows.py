"""Regression tests for the correspondence between SPM samples and source data."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.io import savemat
from scipy.sparse import coo_matrix, csc_matrix, issparse

from lameg import _source_export, _source_io, invert
from lameg._source_io import _read_window_samples
from lameg._source_windows import single_window_indices, sliding_window_indices
from lameg.invert import _compute_wois


TIMES = (np.arange(601) / 600 - 0.5) * 1000


def _cell(*values):
    """MATLAB row cell array without NumPy expanding identically shaped items."""
    array = np.empty((1, len(values)), dtype=object)
    for index, value in enumerate(values):
        array[0, index] = value
    return array


def _write_inverse(path, hdf5, basis, **fields):
    """Store an SPM-style inverse, preserving each format's dimension order."""
    header = {"timeOnset": -0.5, "Fsample": 600}
    if not hdf5:
        fields["T"] = basis
        fields["U"] = _cell(csc_matrix(np.eye(2)))
        header["other"] = {"inv": _cell({"inverse": fields})}
        savemat(str(path), {"D": header})
        return

    with h5py.File(path, "w") as file:
        data = file.create_group("D")
        for key, value in header.items():
            data[key] = [[value]]
        slot = file.create_group("slot")
        refs = data.create_group("other").create_dataset("inv", (1, 1), dtype=h5py.ref_dtype)
        refs[0, 0] = slot.ref
        inv = slot.create_group("inverse")
        inv["T"] = basis.T
        inv.create_dataset("U", (1, 1), dtype=h5py.ref_dtype)[0, 0] = file.create_dataset(
            "spatial", data=np.eye(2)
        ).ref
        if "It_win" in fields:
            samples = fields.pop("It_win").ravel()
            refs = inv.create_dataset("It_win", (len(samples), 1), dtype=h5py.ref_dtype)
            for index, vector in enumerate(samples):
                refs[index, 0] = file.create_dataset(
                    f"samples{index}", data=np.atleast_2d(vector).T
                ).ref
        if "M_win" in fields:
            matrices = fields.pop("M_win")
            refs = inv.create_dataset("M_win", (len(matrices), 1), dtype=h5py.ref_dtype)
            for index, matrix in enumerate(matrices):
                refs[index, 0] = file.create_dataset(f"window{index}", data=matrix.T).ref
        if "M_win_files" in fields:
            names = fields.pop("M_win_files")
            refs = inv.create_dataset("M_win_files", (len(names), 1), dtype=h5py.ref_dtype)
            for index, name in enumerate(names):
                chars = np.array([ord(char) for char in name], dtype=np.uint16)
                refs[index, 0] = file.create_dataset(f"name{index}", data=chars[:, None]).ref
        for key, value in fields.items():
            inv[key] = np.atleast_2d(value).T


@pytest.mark.parametrize("hdf5", [False, True])
@pytest.mark.parametrize("trials", [False, True])
@pytest.mark.parametrize("n_modes", [1, 2])
def test_restricted_inverse(tmp_path, monkeypatch, hdf5, trials, n_modes):
    """Only the saved inverse crops the epoch and temporally projects the pulse."""
    path = tmp_path / "inverse.mat"
    basis = np.column_stack((np.ones(16), np.tile([1, -1], 8)))[:, :n_modes] / 4
    matrix = np.array([[1., 0.], [2., 3.], [0., 1.]])
    _write_inverse(path, hdf5, basis, M=matrix, woi=[0, 25],
                   It=np.arange(301, 317), pst=np.arange(16) * 1000 / 600)
    sensors = np.zeros((2, 601))
    sensors[0, 315] = 1
    sensors[1, TIMES < -100] = 4  # Baseline outside the 0–25 ms localizer.
    if trials:
        sensors = np.stack((sensors, -sensors), axis=2)
    monkeypatch.setattr(_source_io, "load_meg_sensor_data", lambda _: (sensors, TIMES, None))

    fitted, fit_times, _ = _source_io.load_source_time_series(
        "data.mat", inv_fname=str(path), vertices=[1]
    )
    expected = 2 * (basis @ basis.T)[-1:, :]
    if trials:
        expected = np.stack((expected, -expected), axis=2)
    np.testing.assert_array_equal(fit_times, TIMES[300:316])
    np.testing.assert_allclose(fitted, expected)

    full, times, selected = _source_io.load_source_time_series(
        "data.mat", inv_fname=str(path), vertices=[1], mu_matrix=matrix
    )
    np.testing.assert_array_equal(times, TIMES)
    np.testing.assert_array_equal(selected, matrix[[1]])
    np.testing.assert_allclose(full, 2 * sensors[:1] + 3 * sensors[1:])
    np.testing.assert_allclose(full[:, times < -100], 3 * sensors[1:, TIMES < -100])


@pytest.mark.parametrize("matrix_type", [np.asarray, csc_matrix, coo_matrix])
@pytest.mark.parametrize("vertices", [None, [2, 0, 2]])
@pytest.mark.parametrize("n_trials", [None, 1, 3])
def test_supplied_mu_without_inverse(tmp_path, monkeypatch, matrix_type, vertices, n_trials):
    """An explicit spatial filter works on sensor data with no inversion metadata."""
    times = np.arange(-3, 4)
    shape = (2, times.size) if n_trials is None else (2, times.size, n_trials)
    sensors = np.arange(np.prod(shape), dtype=float).reshape(shape, order="F")
    monkeypatch.setattr(_source_io, "load_meg_sensor_data", lambda _: (sensors, times, None))
    matrix = np.array([[1., -1.], [0., 2.], [3., 1.]])
    supplied = matrix_type(matrix)

    values, actual_times, selected = _source_io.load_source_time_series(
        str(tmp_path / "sensors.mat"), mu_matrix=supplied, vertices=vertices
    )

    rows = matrix if vertices is None else matrix[vertices]
    expected = np.einsum("vc,ct...->vt...", rows, sensors)
    np.testing.assert_array_equal(actual_times, times)
    np.testing.assert_allclose(values, expected)
    assert issparse(selected) == issparse(supplied)
    np.testing.assert_array_equal(selected.toarray() if issparse(selected) else selected, rows)


@pytest.mark.parametrize("shape", [(2,), (3, 1), (3, 2, 1)])
def test_supplied_mu_sensor_mismatch(monkeypatch, shape):
    """Each column must correspond to one good MEG channel."""
    sensors = np.zeros((2, TIMES.size))
    monkeypatch.setattr(_source_io, "load_meg_sensor_data", lambda _: (sensors, TIMES, None))
    with pytest.raises(ValueError, match="mu_matrix"):
        _source_io.load_source_time_series("data.mat", mu_matrix=np.ones(shape))


@pytest.mark.parametrize("metadata, first, stop", [
    ({"It": [2, 3], "woi": [[0, 25]]}, 1, 3),
    ({"pst": [0., 1000 / 600]}, 300, 302),
    ({"woi": [[0, 25]]}, 300, 316),
    ({"woi": [[100, 200]]}, 360, 421),
    ({"woi": [[1, 24]]}, 300, 314),
    ({"woi": [[-335, -285]]}, 99, 130),
    ({"woi": [[-np.inf, np.inf]]}, 0, 601),
    ({"It": np.arange(2, 602)}, 1, 601),
    ({}, 0, 601),
])
def test_sample_selection(metadata, first, stop):
    """Use saved samples before nominal bounds, even a single sample from full length."""
    indices = single_window_indices(TIMES, dict(metadata, TT=np.eye(stop - first)))
    np.testing.assert_array_equal(indices, np.arange(first, stop))


@pytest.mark.parametrize("metadata, message", [
    ({"timeOnset": -0.4}, "timeOnset"),
    ({"Fsample": 500}, "Fsample"),
    ({"It": [0, 1]}, "one-based"),
    ({"It": [1.5, 2]}, "one-based"),
    ({"It": [601, 602]}, "one-based"),
    ({"It": [2, 2]}, "increasing"),
    ({"It": [301, 302], "pst": [1, 2]}, "pst"),
    ({"It": [301, 302, 303]}, "Temporal projector"),
    ({"woi": [[0, 25], [25, 50]]}, "single window"),
    ({}, "Temporal projector"),
])
def test_invalid_sample_metadata(metadata, message):
    """Reject inconsistent timing instead of shifting or zero-padding a signal."""
    with pytest.raises(ValueError, match=message):
        single_window_indices(TIMES, dict(metadata, TT=np.eye(2)))


def test_saved_indices_only_describe_first_window():
    """Never reuse the first window's time samples for a subsequent matrix."""
    inverse = {"It": [301, 302], "woi": [[0, 3], [25, 50]]}
    first, second = sliding_window_indices(TIMES, inverse, 2)
    np.testing.assert_array_equal(first, [300, 301])
    np.testing.assert_array_equal(second, np.arange(315, 331))
    with pytest.raises(ValueError, match="M matrices"):
        sliding_window_indices(TIMES, inverse, 3)


def _sliding_inverse(path, storage, exact):
    """Make two touching windows plus a third with off-grid bounds."""
    matrices = [gain * np.eye(2) for gain in (1, 3, 5)]
    if storage == "external":
        names = []
        for index, matrix in enumerate(matrices):
            names.append(f"M_win_{index}.mat")
            with h5py.File(path.parent / names[-1], "w") as file:
                file["M_window"] = matrix.T
        fields = {"M_win_files": names}
    elif storage == "embedded":
        fields = {"M_win": matrices}
    else:
        fields = {"M_win": _cell(*[csc_matrix(matrix) for matrix in matrices])}
    if exact:
        # A one-sample shift changes the overlap. The last vector includes
        # a gap, so its endpoints alone cannot reproduce the sample set.
        fields["It_win"] = _cell(np.arange(301, 317), np.arange(315, 331), [361, 362, 364])
    _write_inverse(path, storage != "mat", np.ones((16, 1)) / 4, It=np.arange(301, 317),
                   pst=TIMES[300:316], woi=[[0, 25], [25, 50], [101, 124]], **fields)


@pytest.mark.parametrize("storage", ["external", "embedded", "mat"])
@pytest.mark.parametrize("trials", [False, True])
@pytest.mark.parametrize("memory", [1., 1e-10])
@pytest.mark.parametrize("exact", [False, True])
def test_sliding_reconstruction(tmp_path, monkeypatch, storage, trials, memory, exact):
    """Both export strategies and the loader must agree on samples and overlap means."""
    path = tmp_path / "sliding.mat"
    _sliding_inverse(path, storage, exact)
    sensors = np.ones((2, TIMES.size))
    if trials:
        sensors = np.stack((sensors, -2 * sensors), axis=2)
    for module in (_source_io, _source_export):
        monkeypatch.setattr(module, "load_meg_sensor_data", lambda _: (sensors, TIMES, None))

    expected = np.zeros_like(sensors)
    start, stop = (314, 330) if exact else (315, 331)
    third = [360, 361, 363] if exact else slice(360, 374)
    expected[:, 300:start] = sensors[:, 300:start]
    expected[:, start:316] = 2 * sensors[:, start:316]
    expected[:, 316:stop] = 3 * sensors[:, 316:stop]
    expected[:, third] = 5 * sensors[:, third]
    counts = np.zeros(TIMES.size)
    counts[300:stop] = counts[third] = 1
    counts[start:316] = 2

    values, times, matrix = _source_io.load_source_time_series(str(path))
    assert matrix is None
    np.testing.assert_array_equal(times, TIMES)
    np.testing.assert_allclose(values, expected)

    surfaces = SimpleNamespace(n_layers=2, layer_spacing=[1., 0.], subj_id="test",
                               get_vertices_per_layer=lambda **kwargs: 1)
    monkeypatch.setattr(_source_export, "load_forward_model_vertices",
                        lambda *args, **kwargs: np.zeros((2, 3)))
    output = _source_export.export_source_time_series_hdf5(
        str(path), tmp_path / "out.h5", surfaces, max_memory_gb=memory, compression=None
    )
    with h5py.File(output, "r") as file:
        assert file.attrs["export_strategy"] == ("window-major" if memory == 1. else "blockwise")
        np.testing.assert_array_equal(file["time_ms"][()], TIMES)
        np.testing.assert_array_equal(file["window_count"][()], counts)
        np.testing.assert_allclose(file["source_ts"][:, 0], expected)


@pytest.mark.parametrize("cells", [
    [], [[1, 2]], [[1, 2], []], [[1, 2], [0, 1]], [[1, 2], [601, 602]],
    [[1, 2], [3, 3]], [[1, 2], [4, 3]], [[1, 2], [3.5, 4]],
    [[1, 2], [np.nan, 4]], [[1, 2], [[3, 4], [5, 6]]],
    [[1, 2], [3 + 1j]], [[2, 3], [4, 5]],
])
def test_invalid_window_samples(cells):
    """Bad fitted metadata must never fall back to plausible nominal bounds."""
    inverse = {"It": [1, 2], "It_win": cells, "woi": [[-500, -498], [-495, -493]]}
    with pytest.raises(ValueError, match="It_win"):
        sliding_window_indices(TIMES, inverse, 2)


def test_fitted_samples_without_legacy_fields():
    """Complete cells work independently of the first-window compatibility fields."""
    inverse = {"It_win": [[1, 2], [600, 601]], "woi": [[-500, -498], [498, 500]]}
    first, last = sliding_window_indices(TIMES, inverse, 2)
    np.testing.assert_array_equal(first, [0, 1])
    np.testing.assert_array_equal(last, [599, 600])
    with pytest.raises(ValueError, match="It_win"):
        sliding_window_indices(TIMES, dict(inverse, pst=TIMES[1:3]), 2)


def test_invalid_sample_cells(tmp_path):
    """Reject missing cells, MATLAB empty placeholders and numeric impostors."""
    with h5py.File(tmp_path / "bad.mat", "w") as file:
        cells = file.create_dataset("It_win", (2, 1), dtype=h5py.ref_dtype)
        cells[0, 0] = file.create_dataset("first", data=[[1], [2]]).ref
        empty = file.create_dataset("empty", data=[1, 0])
        empty.attrs["MATLAB_empty"] = 1
        for bad in (cells, empty, np.ones((2, 2))):
            with pytest.raises(ValueError, match="It_win"):
                _read_window_samples(bad)
        cells[1, 0] = empty.ref
        with pytest.raises(ValueError, match="It_win"):
            _read_window_samples(cells)


@pytest.mark.parametrize("rate", [250, 500, 512, 600, 1000, 1200, 2048])
def test_sliding_bounds_against_integer_arithmetic(rate, monkeypatch):
    """Check all tutorial-style windows, including clipped edges, without float masks."""
    times = (np.arange(rate + 1) / rate - 0.5) * 1000
    monkeypatch.setattr(invert, "load_meg_sensor_data", lambda _: (None, times, None))
    for width in (25, 50, 100):
        bounds = _compute_wois("test.mat", win_size=width, n_temp_modes=1)
        # spm_cfg_eeg_inv_invertiter applies fix to the bounds in milliseconds.
        stored = np.trunc(bounds).astype(np.int64)
        inverse = {"Fsample": rate, "timeOnset": -0.5, "woi": stored}
        indices = sliding_window_indices(times, inverse, len(stored))
        for (start, stop), samples in zip(stored, indices):
            first = (start + 500) * rate // 1000
            steps = (stop - start) * rate // 1000
            assert np.array_equal(samples, np.arange(first, first + steps + 1))
