"""Regression tests for the correspondence between SPM samples and source data."""

import h5py
import numpy as np
import pytest
from scipy.io import savemat
from scipy.sparse import csc_matrix

from lameg import _source_io
from lameg._source_windows import single_window_indices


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
        for key, value in fields.items():
            inv[key] = np.atleast_2d(value).T


@pytest.mark.parametrize("hdf5", [False, True])
@pytest.mark.parametrize("trials", [False, True])
@pytest.mark.parametrize("n_modes", [1, 2])
def test_restricted_inverse(tmp_path, monkeypatch, hdf5, trials, n_modes):
    """A pulse at 25 ms contributes to the whole projection, including the endpoint."""
    path = tmp_path / "inverse.mat"
    basis = np.column_stack((np.ones(16), np.tile([1, -1], 8)))[:, :n_modes] / 4
    matrix = np.array([[1., 0.], [2., 3.], [0., 1.]])
    _write_inverse(path, hdf5, basis, M=matrix, woi=[0, 25],
                   It=np.arange(301, 317), pst=np.arange(16) * 1000 / 600)
    sensors = np.zeros((2, 601))
    sensors[0, 315] = 1
    if trials:
        sensors = np.stack((sensors, -sensors), axis=2)
    monkeypatch.setattr(_source_io, "load_meg_sensor_data", lambda _: (sensors, TIMES, None))

    for supplied in (None, matrix):
        values, times, _ = _source_io.load_source_time_series(
            "data.mat", inv_fname=str(path), vertices=[1], mu_matrix=supplied
        )
        expected = 2 * (basis @ basis.T)[-1:, :]
        if trials:
            expected = np.stack((expected, -expected), axis=2)
        np.testing.assert_array_equal(times, TIMES[300:316])
        np.testing.assert_allclose(values, expected)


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
