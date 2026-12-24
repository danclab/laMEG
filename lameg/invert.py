"""
Laminar source inversion, sliding-window inference, and MEG-MRI coregistration tools using SPM.

This module provides a high-level Python interface for MEG source reconstruction and
forward modeling via the SPM standalone engine. It supports classic Empirical Bayesian
Beamformer (EBB), a laminar extension of EBB ("EBBlayer"), and Multiple Sparse Priors
(MSP), together with utilities for reading inversion outputs and assessing forward-model
sensitivity across cortical depth.

Main functionalities
--------------------
- **Coregistration**: Aligns MEG sensor data with anatomical MRI and cortical surface meshes,
  and constructs a forward model using an SPM-compatible head model (typically the Nolte
  single-shell approximation).
- **Empirical Bayesian Beamformer (EBB)**: Performs source inversion using classic EBB with
  optional cross-validation and source reconstruction matrix export.
- **Laminar EBB (EBBlayer)**: Performs multilayer source inversion using a laminar extension
  of EBB that combines multiple source priors, including independent, correlated-sum, and
  correlated-difference laminar source families.
- **Multiple Sparse Priors (MSP)**: Performs sparse Bayesian inversion with optional
  vertex-level priors to constrain source localization.
- **Sliding-window inversion**:
  - Classic EBB over successive time windows for time-resolved free energy estimation.
  - EBBlayer over successive time windows for time-resolved laminar inference.
  - MSP over successive time windows with a fixed prior vertex.
- **Reconstruction and inspection utilities**:
  - Load source-space time series from stored inversions or a provided reconstruction matrix.
  - Verify the existence of inversion structures in SPM data files.
  - Extract cortical mesh vertex coordinates from forward models.
  - Quantify vertex-wise lead-field differences across cortical depth.

Notes
-----
- All inversion and coregistration routines depend on a valid SPM standalone installation
  accessible through the `spm_context` interface.
- Meshes are provided through a `LayerSurfaceSet` object, typically containing pial, white,
  and intermediate laminar surfaces.
- For multilayer inversions, mesh smoothing is performed geodesically within layers using
  `spm_eeg_smoothmesh_multilayer_mm`.
- EBBlayer is intended for laminar inference on multilayer meshes and is used automatically
  by the layer-wise inversion wrappers in this module.
- This module supports both MATLAB v7.3+ (HDF5) and pre-v7.3 file formats for SPM data.
"""

# pylint: disable=C0302
# pylint: disable=duplicate-code
import os
from pathlib import Path
import h5py
import numpy as np
from scipy.io import savemat, loadmat
from scipy.sparse import csc_matrix, issparse

from lameg._mat_sparse import h5_to_csc as _h5_to_csc, is_h5_sparse
from lameg._gain_cache import (gain_reference, inversion_slot, open_spm_header,
                               validate_slot_index, verified_gain)
from lameg._spm_gain import (attach_forward_operator, check_spm_gain_cache,
                             validate_inversion_forward)
from lameg._forward_support import map_surface_vertices
from lameg.util import load_meg_sensor_data, spm_context, batch
import matlab # pylint: disable=wrong-import-order,import-error


def coregister(fid_coords, data_fname, surf_set, layer_name=None, stage='ds',
               orientation='link_vector', fixed=True, fid_labels=('nas', 'lpa', 'rpa'),
               iskull_fname=None, oskull_fname=None, scalp_fname=None,
               forward_model_type='Single Shell', inversion_idx=0, viz=True, spm_instance=None):
    """
    Perform MEG-MRI coregistration and compute the forward model using the Nolte single-shell
    method.

    This function uses SPM's standalone interface to coregister MEG sensor data to the subject's
    anatomy. It constructs a forward model based on a specified laminar surface mesh (from a
    LayerSurfaceSet) and fiducial-based alignment between headshape and MRI coordinates. The
    laminar surface is selected by layer name, processing stage, and orientation parameters. The
    forward model type can be chosen from several SPM-compatible MEG models.

    Parameters
    ----------
    fid_coords : dict
        Dictionary of fiducial landmark coordinates, e.g.:
        ``{'nas': [x, y, z], 'lpa': [x, y, z], 'rpa': [x, y, z]}``
        Values must be expressed in native MRI coordinates (millimeters).
    data_fname : str
        Path to the MEG dataset (SPM-compatible format).
    surf_set : LayerSurfaceSet
        The subject's surface set containing laminar meshes.
    layer_name : str or None, optional
        Layer surface to use for forward modeling (e.g., 'pial', 'white', or fractional layer).
        If None, the multilayer combined surface is used.
    stage : str, optional
        Processing stage of the surface mesh (default: 'ds').
    orientation : str, optional
        Orientation model used for dipole alignment (default: 'link_vector').
    fixed : bool, optional
        Whether to use fixed dipole orientations across layers (default: True).
    fid_labels : sequence of str, optional
        Labels for fiducial points, typically ('nas', 'lpa', 'rpa').
    iskull_fname : str or None, optional
        Path to the inner-skull surface. If None, an empty string is passed to SPM.
    oskull_fname : str or None, optional
        Path to the outer-skull surface. If None, an empty string is passed to SPM.
    scalp_fname : str or None, optional
        Path to the scalp/outer-skin surface. If None, an empty string is passed to SPM.
    forward_model_type : {'Single Sphere', 'MEG Local Spheres', 'Single Shell',
    'MEG OpenMEEG BEM'}, optional
        MEG forward model to use. Defaults to 'Single Shell'.
    inversion_idx: int, optional
        Index of the forward model to create within the SPM data object (default: 0).
    viz : bool, optional
        Whether to display SPM's coregistration and forward model visualization (default: True).
    spm_instance : spm_standalone, optional
        Active standalone SPM instance. If None, a temporary instance is created and closed after
        execution.

    Notes
    -----
    - The function constructs and executes an SPM batch job using the provided fiducials and
      mesh information.
    - The forward model uses the **Nolte single-shell** MEG head model.
    - The mesh is derived from the `LayerSurfaceSet` and passed to SPM as a custom cortical
      surface.
    """
    mesh_fname = surf_set.get_mesh_path(layer_name=layer_name, stage=stage,
                                        orientation=orientation, fixed=fixed)

    if iskull_fname is None:
        iskull_fname = ''
    if oskull_fname is None:
        oskull_fname = ''
    if scalp_fname is None:
        scalp_fname = ''

    # Define the structured dtype for 'specification' with nested 'type'
    spec_dtype = np.dtype([('type', 'O')])

    # Define the structured dtype for the top-level 'fiducial'
    fid_dtype = np.dtype([
        ('fidname', 'O'),
        ('specification', spec_dtype)
    ])

    # Construct the structured array correctly for each fiducial entry
    fiducials = np.zeros(3, dtype=fid_dtype)
    fiducials['fidname'] = list(fid_labels)
    fiducials['specification']['type'][0] = np.array(fid_coords['nas'],
                                                     dtype=float)
    fiducials['specification']['type'][1] = np.array(fid_coords['lpa'],
                                                     dtype=float)
    fiducials['specification']['type'][2] = np.array(fid_coords['rpa'],
                                                     dtype=float)

    cfg = {
        "spm": {
            "meeg": {
                "source": {
                    "headmodel": {
                        "D": np.asarray([data_fname],
                                        dtype="object"),
                        "val": (float(inversion_idx) + 1),
                        "comment": "",
                        "meshing": {
                            "meshes": {
                                "custom": {
                                    "mri": np.asarray(
                                        [f'{surf_set.mri_file},1'],
                                        dtype="object"
                                    ),
                                    "cortex": np.asarray(
                                        [mesh_fname],
                                        dtype="object"
                                    ),
                                    "iskull": np.asarray(
                                        [iskull_fname],
                                        dtype="object"
                                    ),
                                    "oskull": np.asarray(
                                        [oskull_fname],
                                        dtype="object"
                                    ),
                                    "scalp": np.asarray(
                                        [scalp_fname],
                                        dtype="object"
                                    )
                                }
                            },
                            "meshres": 2
                        },
                        "coregistration": {
                            "coregspecify": {
                                "fiducial": fiducials,
                                "useheadshape": 0
                            }
                        },
                        "forward": {
                            "eeg": 'EEG BEM',
                            "meg": forward_model_type
                        }
                    }
                }
            }
        }

    }
    batch(cfg, viz=viz, spm_instance=spm_instance)


def opm_headmodel(data_fname, surf_set, coordsystem_fname=None,
                  layer_name=None, stage='ds',orientation='link_vector',
                  fixed=True,  iskull_fname=None, oskull_fname=None,
                  scalp_fname=None, voltype='Single Shell', meshres=2,
                  lead=False, viz=True, spm_instance=None):

    """
    Compute an OPM forward model via SPM's spm_opm_headmodel, using a laminar
    surface mesh from a LayerSurfaceSet as the cortical surface.

    For data produced by setup_opm_simulation(), sensors and MRI are already
    in the same space, so leave coordsystem_fname=None and pass mri_fname.

    Parameters
    ----------
    data_fname : str
        Path to the MEG dataset (.mat). For simulated data, this is the file
        returned by setup_opm_simulation(). Passed as S.D.
    surf_set : LayerSurfaceSet
        Used to derive the cortical mesh (S.cortex), same convention as
        coregister() / setup_opm_simulation().
    coordsystem_fname : str or None
        Path to a BIDS coordsystem.json (real-data fiducial registration).
        Leave None for simulated data.
    layer_name : str or None, optional
        Surface layer to use for inversion (e.g., 'pial', 'white', or a fractional layer).
        If None, the full multilayer surface is used.
    stage : str, optional
        Processing stage of the surface mesh (default: 'ds').
    orientation : str, optional
        Orientation model used for dipole alignment (default: 'link_vector').
    fixed : bool, optional
        Whether to use fixed dipole orientations across layers (default: True).
    iskull_fname, oskull_fname, scalp_fname : str or None
        Custom skull/scalp meshes; empty string passed to SPM if None,
        letting SPM fall back to inverse-normalised meshes.
    voltype : str, optional
        Volume conductor model (default: 'Single Shell').
    meshres : int, optional
        Mesh resolution 1/2/3 (default: 2).
    lead : bool, optional
        Whether to compute and return the lead field.
    viz : bool, optional
        Whether to display SPM's coregistration/forward-model checks.
    spm_instance : spm_standalone, optional
        Active standalone SPM instance. If None, spm_context() creates and
        tears down a temporary one.

    Returns
    -------
    lead_field : np.ndarray or None
        Lead field, if lead=True; otherwise None. D is saved to data_fname's
        directory.
    """
    mesh_fname = surf_set.get_mesh_path(layer_name=layer_name, stage=stage,
                                        orientation=orientation, fixed=fixed)

    if iskull_fname is None:
        iskull_fname = ''
    if oskull_fname is None:
        oskull_fname = ''
    if scalp_fname is None:
        scalp_fname = ''
    if coordsystem_fname is None:
        coordsystem_fname = ''
    headshape_fname = ''

    config = {
        'D': data_fname,
        'coordsystem': coordsystem_fname,
        'sMRI': surf_set.mri_file,
        'template': float(0),
        'headshape': headshape_fname,
        'cortex': mesh_fname,
        'scalp': scalp_fname,
        'oskull': oskull_fname,
        'iskull': iskull_fname,
        'voltype': voltype,
        'meshres': float(meshres),
        'lead': float(1 if lead else 0),
    }

    with spm_context(spm_instance) as spm:
        spm.spm_standalone(
            "eval",
            f"""
            spm('defaults', 'EEG');
            spm_get_defaults('cmdline',{int(not viz)});
            """,
            nargout=0
        )
        spm.spm_opm_headmodel(config, nargout=0)

    lead_field = None
    if lead:
        data_path, data_file_name = os.path.split(data_fname)
        data_base = os.path.splitext(data_file_name)[0]
        gainmat_fname = os.path.join(data_path, f'SPMgainmatrix_{data_base}_1.mat')
        with h5py.File(gainmat_fname, 'r') as file:
            lead_field = np.array(file['G'][()])

    return lead_field

def invert_ebb(data_fname, surf_set, layer_name=None, stage='ds',
               orientation='link_vector', fixed=True, patch_size=5, n_temp_modes=4,
               n_spatial_modes='auto', foi=None, woi=None, hann_windowing=False, n_folds=1,
               ideal_pc_test=0, inversion_idx=0, viz=True, return_mu_matrix=False,
               spm_instance=None, forward_operator=None):
    """
    Perform Empirical Bayesian Beamformer (EBB) source inversion on MEG data.

    This function runs the SPM EBB source reconstruction pipeline on MEG data that has already been
    coregistered with an anatomical mesh. It first smooths the specified cortical or laminar mesh,
    then prepares spatial and temporal modes, and finally computes source inversion using SPM's
    EBB algorithm. Optionally, it returns the full projection matrix used to reconstruct source
    activity.

    Parameters
    ----------
    data_fname : str
        Path to the MEG dataset (SPM-compatible .mat file).
    surf_set : LayerSurfaceSet
        The subject's surface set containing laminar meshes.
    layer_name : str or None, optional
        Surface layer to use for inversion (e.g., 'pial', 'white', or a fractional layer).
        If None, the full multilayer surface is used.
    stage : str, optional
        Processing stage of the surface mesh (default: 'ds').
    orientation : str, optional
        Orientation model used for dipoles (default: 'link_vector').
    fixed : bool, optional
        Whether to use fixed dipole orientations across layers (default: True).
    patch_size : float, optional
        Full-width at half-maximum (FWHM) of cortical patch smoothing in millimeters (default: 5).
    n_temp_modes : int, optional
        Number of temporal modes for dimensionality reduction (default: 4).
    n_spatial_modes : int, 'auto', or 'all' (default: 'auto')
        Number of spatial modes for data reduction. If 'all', the maximal amount, corresponding to
        the number of channels, is used. If 'auto', the amount will be based on the rank of the
        lead field covariance
    foi : list of float, optional
        Frequency range of interest [low, high] in Hz (default: [0, 256]).
    woi : list of float, optional
        Time window of interest [start, end] in ms (default: full epoch).
    hann_windowing : bool, optional
        Whether to apply Hann windowing to data before inversion (default: False).
    n_folds : int, optional
        Number of cross-validation folds for spatial mode testing (default: 1).
    ideal_pc_test : float, optional
        Fraction of channels to leave out during cross-validation (default: 0).
    inversion_idx: int, optional
        Index of the inversion to create within the SPM data object (default: 0).
    viz : bool, optional
        Whether to display SPM's inversion progress and diagnostic plots (default: True).
    return_mu_matrix : bool, optional
        If True, return the full source reconstruction matrix (default: False).
    spm_instance : spm_standalone, optional
        Active standalone SPM instance. If None, a temporary instance is created and closed after
        execution.
    forward_operator : ForwardOperator, optional
        Signed MEG gain for the registered surface set or selected layer. The
        operator is installed in `inversion_idx` before spatial modes are computed.

    Returns
    -------
    results : list
        A list containing:
        - free_energy : float
            Model evidence (free energy) from the inversion.
        - cv_err : float
            Cross-validation error across data folds.
        - mu_matrix : scipy.sparse.csc_matrix, optional
            Source reconstruction matrix (returned only if `return_mu_matrix=True`).

    Notes
    -----
    - Register the selected mesh in the target slot using `coregister()` or `opm_headmodel()`.
    - Mesh smoothing uses `spm_eeg_smoothmesh_multilayer_mm`.
    - Spatial mode preparation and cross-validation use `spm_eeg_inv_prep_modes_xval`.
    """
    return _invert_ebb_base(
        data_fname=data_fname,
        surf_set=surf_set,
        layer_name=layer_name,
        stage=stage,
        orientation=orientation,
        fixed=fixed,
        patch_size=patch_size,
        n_temp_modes=n_temp_modes,
        n_spatial_modes=n_spatial_modes,
        foi=foi,
        woi=woi,
        hann_windowing=hann_windowing,
        n_folds=n_folds,
        ideal_pc_test=ideal_pc_test,
        inversion_idx=inversion_idx,
        viz=viz,
        return_mu_matrix=return_mu_matrix,
        spm_instance=spm_instance,
        forward_operator=forward_operator,
        layerwise=False
    )


def invert_ebb_layer(data_fname, surf_set, layer_name=None, stage='ds',
                     orientation='link_vector', fixed=True, patch_size=5,
                     n_temp_modes=4, n_spatial_modes='auto', foi=None, woi=None,
                     hann_windowing=False, n_folds=1, ideal_pc_test=0,
                     diag_vertex=None, sum_pair_topk=None, diff_pair_topk=None,
                     inversion_idx=0, viz=True, return_mu_matrix=False,
                     spm_instance=None, forward_operator=None, *,
                     diff_use_r=True, diff_min_relative_norm=1e-8,
                     mix=True, smooth_pri=True, res_pri=False,
                     alpha_t95=None, alpha_t99=None,
                     sum_pair_compete=None):
    """
    Perform laminar Empirical Bayesian Beamformer (EBBlayer) source inversion.

    EBBlayer constructs three source covariance families:

    1. IND: independent single-layer EBB priors.
    2. SUM: positively correlated layer pairs with continuously optimized
       mixing ratios and exclusion of single-layer endpoint optima.
    3. DIFF: negatively correlated layer pairs with optimized or fixed
       mixing ratios.

    The families are independently normalized by their projected sensor
    covariance traces, where positive and finite. They are subsequently
    combined, optionally using column-specific mixing, lead-field-norm
    regression and spatial averaging of local laminar covariance matrices.

    ReML estimates the overall combined source covariance scale and the
    sensor noise scale.

    Parameters
    ----------
    data_fname : str
        Path to the SPM-compatible M/EEG dataset.
    surf_set : LayerSurfaceSet
        Subject-specific surface set containing laminar meshes.
    layer_name : None, optional
        Use the full registered multilayer mesh.
    stage : str, optional
        Surface processing stage.
    orientation : str, optional
        Dipole orientation model.
    fixed : bool, optional
        Whether dipole orientations are fixed.
    patch_size : float, optional
        Spatial patch FWHM in millimetres.
    n_temp_modes : int, optional
        Number of temporal modes.
    n_spatial_modes : int, 'auto', or 'all', optional
        Number of spatial modes.
    foi : array-like, optional
        Frequency range of interest in Hz.
    woi : array-like, optional
        Time window of interest in milliseconds.
    hann_windowing : bool, optional
        Apply Hann windowing.
    n_folds : int, optional
        Number of cross-validation folds.
    ideal_pc_test : float, optional
        Fraction of channels withheld for cross-validation.
    diag_vertex : int or None, optional
        Original zero-based within-layer vertex index for pair diagnostics.
    sum_pair_topk : int or None, optional
        Maximum number of eligible SUM pairs retained per cortical column.
        Defaults to min(2, number of available layer pairs).
    diff_pair_topk : int or None, optional
        Maximum number of eligible DIFF pairs retained per cortical column.
        Defaults to min(2, number of available layer pairs).
    inversion_idx : int, optional
        Zero-based inversion index.
    viz : bool, optional
        Display SPM inversion progress and plots.
    return_mu_matrix : bool, optional
        Return the source reconstruction matrix.
    spm_instance : spm_standalone, optional
        Active SPM standalone instance.
    forward_operator : ForwardOperator, optional
        Precomputed signed gain for the registered surface set.
    diff_use_r : bool, optional
        Optimize the DIFF ratio over stationary solutions with
        1/3 <= r <= 3 that exceed both single-layer endpoint scores.
        If False, use fixed equal-amplitude differences (r=1).
        Default is True.
    diff_min_relative_norm : float, optional
        Minimum relative norm of the DIFF sensor-space lead field:
        ||g_a - r*g_b|| / max(||g_a||, r*||g_b||).
        Default is 1e-8.
    mix : bool, optional
        With the competitive EBBlayer solver, each pair family's gain
        over IND drives a sigmoid that reduces the IND weight. SUM and
        DIFF compete for the remaining weight via a softmax of the gains.
        If False, add the three normalized families. Default is True.
    smooth_pri : bool, optional
        Spatially average local laminar covariance matrices across cortical
        columns using the middle-layer patch kernel.
        Does not control patch smoothing during EBB scoring.
        Default is True.
    res_pri : bool, optional
        Regress combined prior marginal variances on lead-field norms
        within cortical columns using congruence rescaling.
        Default is False.
    alpha_t95 : float or None, optional
        Fractional gain over the best IND score at which each individual
        sigmoid gives about 5% suppression. None uses the SPM default
        (0.05). Only used with mix=True.
    alpha_t99 : float or None, optional
        Gain at about 95% suppression for each sigmoid. None uses the
        SPM default (0.20). Must exceed alpha_t95. The gap also sets
        the scale of SUM versus DIFF competition. Explicit thresholds
        require the SPM batch configuration with both threshold fields.
    sum_pair_compete : bool or None, optional
        With mix=True, True favors higher-scoring retained SUM pairs
        using the sigmoid scale set by alpha_t95 and alpha_t99. False
        uses raw scores. Has no effect with fewer than two retained
        SUM pairs in a column. None omits the field and uses SPM's
        default (enabled in builds with this option). Explicit values
        require the updated SPM batch configuration and solver.

    Returns
    -------
    results : list
        Free energy, cross-validation error and, optionally, the source
        reconstruction matrix.
    """
    return _invert_ebb_base(
        data_fname=data_fname,
        surf_set=surf_set,
        layer_name=layer_name,
        stage=stage,
        orientation=orientation,
        fixed=fixed,
        patch_size=patch_size,
        n_temp_modes=n_temp_modes,
        n_spatial_modes=n_spatial_modes,
        foi=foi,
        woi=woi,
        hann_windowing=hann_windowing,
        n_folds=n_folds,
        ideal_pc_test=ideal_pc_test,
        inversion_idx=inversion_idx,
        viz=viz,
        return_mu_matrix=return_mu_matrix,
        spm_instance=spm_instance,
        forward_operator=forward_operator,
        layerwise=True,
        ebblayer_diag_vertex=diag_vertex,
        ebblayer_sum_pair_topk=sum_pair_topk,
        ebblayer_diff_pair_topk=diff_pair_topk,
        ebblayer_diff_use_r=diff_use_r,
        ebblayer_diff_min_relative_norm=diff_min_relative_norm,
        ebblayer_mix=mix,
        ebblayer_smooth_pri=smooth_pri,
        ebblayer_res_pri=res_pri,
        ebblayer_alpha_t95=alpha_t95,
        ebblayer_alpha_t99=alpha_t99,
        ebblayer_sum_pair_compete=sum_pair_compete
    )


def invert_msp(data_fname, surf_set, layer_name=None, stage='ds',
               orientation='link_vector', fixed=True, priors=None, patch_size=5, n_temp_modes=4,
               n_spatial_modes='auto', foi=None, woi=None, hann_windowing=False, n_folds=1,
               ideal_pc_test=0, inversion_idx=0, viz=True, return_mu_matrix=False,
               spm_instance=None, forward_operator=None):
    """
    Perform Multiple Sparse Priors (MSP) source inversion on MEG data.

    This function runs SPM's MSP source reconstruction pipeline using a specified cortical or
    laminar surface mesh. The procedure includes mesh smoothing, spatial mode preparation, and
    inversion using MSP. Optional vertex-level priors can be provided to constrain the inversion to
    specific cortical patches. The MEG dataset must already be coregistered with the provided
    surface mesh.

    Parameters
    ----------
    data_fname : str
        Path to the MEG dataset (SPM-compatible .mat file).
    surf_set : LayerSurfaceSet
        The subject's surface set containing laminar meshes.
    layer_name : str or None, optional
        Surface layer to use for inversion (e.g., 'pial', 'white', or a fractional layer).
        If None, the full multilayer surface is used.
    stage : str, optional
        Processing stage of the surface mesh (default: 'ds').
    orientation : str, optional
        Orientation model used for dipoles (default: 'link_vector').
    fixed : bool, optional
        Whether to use fixed dipole orientations across layers (default: True).
    priors : list of int, optional
        Zero-based MSP vertex indices in the original mesh (layer-major for
        a multilayer inversion). Prepared surfaces map them to retained vertices.
        If None or empty, random patches are used as priors.
    patch_size : float, optional
        Full-width at half-maximum (FWHM) of cortical patch smoothing in millimeters (default: 5).
    n_temp_modes : int, optional
        Number of temporal modes for dimensionality reduction (default: 4).
    n_spatial_modes : int, 'auto', or 'all' (default: 'auto')
        Number of spatial modes for data reduction. If 'all', the maximal amount, corresponding to
        the number of channels, is used. If 'auto', the amount will be based on the rank of the
        lead field covariance
    foi : list of float, optional
        Frequency range of interest [low, high] in Hz (default: [0, 256]).
    woi : list of float, optional
        Time window of interest [start, end] in ms (default: full epoch).
    hann_windowing : bool, optional
        Whether to apply Hann windowing to data before inversion (default: False).
    n_folds : int, optional
        Number of cross-validation folds for spatial mode testing (default: 1).
    ideal_pc_test : float, optional
        Fraction of channels to leave out during cross-validation (default: 0).
    inversion_idx: int, optional
        Index of the inversion to create within the SPM data object (default: 0).
    viz : bool, optional
        Whether to display SPM's inversion progress and diagnostic plots (default: True).
    return_mu_matrix : bool, optional
        If True, return the full source reconstruction matrix (default: False).
    spm_instance : spm_standalone, optional
        Active standalone SPM instance. If None, a temporary instance is created and closed after
        execution.
    forward_operator : ForwardOperator, optional
        Signed MEG gain for the registered surface set or selected layer. The
        operator is installed in `inversion_idx` before spatial modes are computed.

    Returns
    -------
    results : list
        A list containing:
        - free_energy : float
            Model evidence (free energy) from the inversion.
        - cv_err : float
            Cross-validation error across data folds.
        - mu_matrix : scipy.sparse.csc_matrix, optional
            Source reconstruction matrix (returned only if `return_mu_matrix=True`).

    Notes
    -----
    - Register the selected mesh in the target slot using `coregister()` or `opm_headmodel()`.
    - If `priors` are provided, they are converted to 1-based indices to match MATLAB conventions.
    - Mesh smoothing uses `spm_eeg_smoothmesh_multilayer_mm`.
    - Spatial mode preparation and cross-validation use `spm_eeg_inv_prep_modes_xval`.
    """

    # The caller names the seed on the original GIfTI. After a BEM exclusion, the
    # same integer can refer to a different vertex on the smaller inversion mesh.
    # For a combined mesh the mapping also converts the offset of each layer.
    indices = map_surface_vertices(surf_set, _prior_indices(priors),
                                  multilayer=layer_name is None)
    norm = _normalize_inversion_inputs(
        foi=foi,
        woi=woi,
        n_spatial_modes=n_spatial_modes
    )

    spatialmodename, nmodes, pctest = _prepare_spatial_modes(
        data_fname, surf_set, layer_name, stage, orientation, fixed,
        patch_size, norm['n_spatial_modes'],
        n_folds=n_folds,
        ideal_pc_test=ideal_pc_test,
        inversion_idx=inversion_idx, spm_instance=spm_instance,
        forward_operator=forward_operator, priors=indices
    )

    # Validating the gain uses zero-based Python indices. SPM's patch file is the
    # first place that needs one-based indices. An empty list selects random patches.
    patchfilename = None
    if indices.size:
        data_dir = os.path.dirname(data_fname)
        patchfilename = os.path.join(data_dir, f'patch_{inversion_idx}.mat')
        savemat(patchfilename, {'Ip': indices + 1})

    cfg = _build_invertiter_cfg(
        data_fname=data_fname,
        inversion_idx=inversion_idx,
        invtype='MSP',
        woi=norm['woi'],
        foi=norm['foi'],
        nsmodes=nmodes,
        spatialmodename=spatialmodename,
        n_temp_modes=n_temp_modes,
        patch_size=patch_size,
        hann_windowing=hann_windowing,
        pctest=pctest,
        n_folds=n_folds,
        patchfilename=patchfilename
    )
    batch(cfg, viz=viz, spm_instance=spm_instance)

    return _read_inversion_results(
        data_fname,
        inversion_idx=inversion_idx,
        return_mu_matrix=return_mu_matrix
    )


def invert_sliding_window_ebb(data_fname, surf_set, layer_name=None, stage='ds',
                              orientation='link_vector', fixed=True, patch_size=5, n_temp_modes=1,
                              n_spatial_modes='auto', wois=None, win_size=50, win_overlap=True,
                              foi=None, hann_windowing=True, inversion_idx=0,
                              viz=True, spm_instance=None, forward_operator=None):
    """
    Perform Empirical Bayesian Beamformer (EBB) source inversion over sliding time windows.

    This function applies SPM's EBB source reconstruction algorithm within successive overlapping
    or non-overlapping time windows, enabling time-resolved estimation of source model evidence
    (free energy). It smooths the surface mesh, prepares spatial modes, and repeatedly inverts the
    MEG data across windows. The MEG dataset must already be coregistered with the surface mesh.

    Parameters
    ----------
    data_fname : str
        Path to the MEG dataset (SPM-compatible .mat file).
    surf_set : LayerSurfaceSet
        The subject's surface set containing laminar meshes.
    layer_name : str or None, optional
        Surface layer to use for inversion (e.g., 'pial', 'white', or a fractional layer).
        If None, the full multilayer surface is used.
    stage : str, optional
        Processing stage of the surface mesh (default: 'ds').
    orientation : str, optional
        Orientation model used for dipoles (default: 'link_vector').
    fixed : bool, optional
        Whether to use fixed dipole orientations across layers (default: True).
    patch_size : float, optional
        Full-width at half-maximum (FWHM) of cortical patch smoothing in millimeters (default: 5).
    n_temp_modes : int, optional
        Number of temporal modes for dimensionality reduction (default: 1).
    n_spatial_modes : int, 'auto', or 'all' (default: 'auto')
        Number of spatial modes for data reduction. If 'all', the maximal amount, corresponding to
        the number of channels, is used. If 'auto', the amount will be based on the rank of the
        lead field covariance
    wois : list of float, optional
        List of time windows of interest [start, end] pairs in ms (default: None).
        If None, wois are generated on the full epoch, based on win_size and win_overlap
        (parameters ignored otherwise).
    win_size : float, optional
        Duration of each sliding window in milliseconds (default: 50).
    win_overlap : bool, optional
        Whether consecutive windows overlap (default: True).
    foi : list of float, optional
        Frequency range of interest [low, high] in Hz (default: [0, 256]).
    hann_windowing : bool, optional
        Whether to apply Hann windowing to each window before inversion (default: True).
    inversion_idx: int, optional
        Index of the inversion to create within the SPM data object (default: 0).
    viz : bool, optional
        Whether to display SPM's inversion progress and diagnostic plots (default: True).
    spm_instance : spm_standalone, optional
        Active standalone SPM instance. If None, a temporary instance is created and closed after
        execution.
    forward_operator : ForwardOperator, optional
        Signed MEG gain for the registered surface set or selected layer. The
        operator is installed in `inversion_idx` before spatial modes are computed.

    Returns
    -------
    results : list
        A list containing:
        - free_energy : ndarray
            Array of model evidence (free energy) values across time windows.
        - wois : ndarray, shape (n_windows, 2)
            Time windows of interest in milliseconds.
    Notes
    -----
    - Register the selected mesh in the target slot using `coregister()` or `opm_headmodel()`.
    - Mesh smoothing uses `spm_eeg_smoothmesh_multilayer_mm`.
    - Spatial mode preparation uses `spm_eeg_inv_prep_modes_xval`.
    - Each windowed inversion uses the **Empirical Bayesian Beamformer (EBB)** algorithm in SPM.
    """

    return _invert_sliding_window_ebb_base(
        data_fname=data_fname,
        surf_set=surf_set,
        layer_name=layer_name,
        stage=stage,
        orientation=orientation,
        fixed=fixed,
        patch_size=patch_size,
        n_temp_modes=n_temp_modes,
        win_size=win_size,
        win_overlap=win_overlap,
        n_spatial_modes=n_spatial_modes,
        foi=foi,
        wois=wois,
        hann_windowing=hann_windowing,
        inversion_idx=inversion_idx,
        viz=viz,
        spm_instance=spm_instance,
        forward_operator=forward_operator,
        layerwise=False
    )


def invert_sliding_window_ebb_layer(
        data_fname, surf_set, layer_name=None, stage='ds',
        orientation='link_vector', fixed=True, patch_size=5,
        n_temp_modes=1, n_spatial_modes='auto', wois=None, win_size=50,
        win_overlap=True, foi=None, hann_windowing=True,
        inversion_idx=0, viz=True, spm_instance=None,
        forward_operator=None, sum_pair_topk=None, diff_pair_topk=None,
        *, diag_vertex=None, diff_use_r=True,
        diff_min_relative_norm=1e-8, mix=True,
        smooth_pri=True, res_pri=False, alpha_t95=None, alpha_t99=None,
        sum_pair_compete=None):
    """
    Perform sliding-window laminar Empirical Bayesian Beamformer
    (EBBlayer) source inversion.

    Each time window is inverted independently using the EBBlayer
    algorithm implemented by invert_ebb_layer.

    Parameters
    ----------
    data_fname : str
        Path to the SPM-compatible M/EEG dataset.
    surf_set : LayerSurfaceSet
        Subject-specific surface set containing laminar meshes.
    layer_name : None, optional
        Use the full registered multilayer mesh.
    stage : str, optional
        Surface processing stage.
    orientation : str, optional
        Dipole orientation model.
    fixed : bool, optional
        Whether dipole orientations are fixed.
    patch_size : float, optional
        Spatial patch FWHM in millimetres.
    n_temp_modes : int, optional
        Number of temporal modes per window.
    n_spatial_modes : int, 'auto', or 'all', optional
        Number of spatial modes.
    wois : array-like or None, optional
        Time windows of interest, shape (n_windows, 2), in milliseconds.
        If None, windows are generated automatically.
    win_size : float, optional
        Sliding-window duration in milliseconds.
    win_overlap : bool, optional
        Whether consecutive windows overlap.
    foi : array-like, optional
        Frequency range of interest in Hz.
    hann_windowing : bool, optional
        Apply Hann windowing within each window.
    inversion_idx : int, optional
        Zero-based inversion index.
    viz : bool, optional
        Display SPM inversion progress and plots.
    spm_instance : spm_standalone, optional
        Active SPM standalone instance.
    forward_operator : ForwardOperator, optional
        Precomputed signed gain for the registered surface set.
    sum_pair_topk : int or None, optional
        Maximum number of eligible SUM pairs per cortical column.
        Defaults to min(2, number of available layer pairs).
    diff_pair_topk : int or None, optional
        Maximum number of eligible DIFF pairs per cortical column.
        Defaults to min(2, number of available layer pairs).
    diag_vertex : int or None, optional
        Original zero-based within-layer vertex index for which
        pair diagnostics are retained in each window.
    diff_use_r : bool, optional
        Optimize the DIFF ratio within 1/3 <= r <= 3. If False, use r=1.
        Default is True.
    diff_min_relative_norm : float, optional
        Minimum relative norm of the DIFF sensor-space lead field.
        Default is 1e-8.
    mix : bool, optional
        With the competitive EBBlayer solver, each pair family's gain
        over IND drives a sigmoid that reduces the IND weight. SUM and
        DIFF compete for the remaining weight via a softmax of the gains.
        If False, add the three normalized families. Default is True.
    smooth_pri : bool, optional
        Spatially average local laminar covariance matrices across
        cortical columns. Default is True.
    res_pri : bool, optional
        Regress combined prior marginal variances on lead-field norms.
        Default is False.
    alpha_t95 : float or None, optional
        Fractional gain over the best IND score at which each individual
        sigmoid gives about 5% suppression. None uses the SPM default
        (0.05). Only used with mix=True.
    alpha_t99 : float or None, optional
        Gain at about 95% suppression for each sigmoid. None uses the
        SPM default (0.20). Must exceed alpha_t95. The gap also sets
        the scale of SUM versus DIFF competition. Explicit thresholds
        require the SPM batch configuration with both threshold fields.
    sum_pair_compete : bool or None, optional
        With mix=True, True favors higher-scoring retained SUM pairs
        using the sigmoid scale set by alpha_t95 and alpha_t99. False
        uses raw scores. Has no effect with fewer than two retained
        SUM pairs in a column. None omits the field and uses SPM's
        default (enabled in builds with this option). Explicit values
        require the updated SPM batch configuration and solver.

    Returns
    -------
    results : list
        free_energy : ndarray
            Variational free energy for each time window.
        wois : ndarray
            Time windows of interest in milliseconds.

    See Also
    --------
    invert_ebb_layer
    """
    return _invert_sliding_window_ebb_base(
        data_fname=data_fname,
        surf_set=surf_set,
        layer_name=layer_name,
        stage=stage,
        orientation=orientation,
        fixed=fixed,
        patch_size=patch_size,
        n_temp_modes=n_temp_modes,
        win_size=win_size,
        win_overlap=win_overlap,
        n_spatial_modes=n_spatial_modes,
        foi=foi,
        wois=wois,
        hann_windowing=hann_windowing,
        inversion_idx=inversion_idx,
        viz=viz,
        spm_instance=spm_instance,
        forward_operator=forward_operator,
        layerwise=True,
        ebblayer_diag_vertex=diag_vertex,
        ebblayer_sum_pair_topk=sum_pair_topk,
        ebblayer_diff_pair_topk=diff_pair_topk,
        ebblayer_diff_use_r=diff_use_r,
        ebblayer_diff_min_relative_norm=diff_min_relative_norm,
        ebblayer_mix=mix,
        ebblayer_smooth_pri=smooth_pri,
        ebblayer_res_pri=res_pri,
        ebblayer_alpha_t95=alpha_t95,
        ebblayer_alpha_t99=alpha_t99,
        ebblayer_sum_pair_compete=sum_pair_compete
    )


def invert_sliding_window_msp(prior, data_fname, surf_set, layer_name=None, stage='ds',
                              orientation='link_vector', fixed=True, patch_size=5, n_temp_modes=1,
                              n_spatial_modes='auto', wois=None, win_size=50, win_overlap=True,
                              foi=None, hann_windowing=True, inversion_idx=0, viz=True,
                              spm_instance=None, forward_operator=None):
    """
    Perform Multiple Sparse Priors (MSP) source inversion over sliding time windows.

    This function applies SPM's MSP source reconstruction algorithm within successive overlapping
    or non-overlapping time windows, enabling time-resolved estimation of source model evidence
    (free energy). It smooths the surface mesh, prepares spatial modes, and repeatedly inverts the
    MEG data across windows using a fixed spatial prior centered on a specified vertex. The MEG
    dataset must already be coregistered with the surface mesh.

    Parameters
    ----------
    prior : int
        Zero-based MSP vertex index in the original mesh (layer-major for a
        multilayer inversion). Prepared surfaces map it to a retained vertex.
    data_fname : str
        Path to the MEG dataset (SPM-compatible .mat file).
    surf_set : LayerSurfaceSet
        The subject's surface set containing laminar meshes.
    layer_name : str or None, optional
        Surface layer to use for inversion (e.g., 'pial', 'white', or a fractional layer).
        If None, the full multilayer surface is used.
    stage : str, optional
        Processing stage of the surface mesh (default: 'ds').
    orientation : str, optional
        Orientation model used for dipoles (default: 'link_vector').
    fixed : bool, optional
        Whether to use fixed dipole orientations across layers (default: True).
    patch_size : float, optional
        Full-width at half-maximum (FWHM) of cortical patch smoothing in millimeters (default: 5).
    n_temp_modes : int, optional
        Number of temporal modes for dimensionality reduction (default: 1).
    n_spatial_modes : int, 'auto', or 'all' (default: 'auto')
        Number of spatial modes for data reduction. If 'all', the maximal amount, corresponding to
        the number of channels, is used. If 'auto', the amount will be based on the rank of the
        lead field covariance
    wois : list of float, optional
        List of time windows of interest [start, end] pairs in ms (default: None).
        If None, wois are generated on the full epoch, based on win_size and win_overlap
        (parameters ignored otherwise).
    win_size : float, optional
        Duration of each sliding window in milliseconds (default: 50).
    win_overlap : bool, optional
        Whether consecutive windows overlap (default: True).
    foi : list of float, optional
        Frequency range of interest [low, high] in Hz (default: [0, 256]).
    hann_windowing : bool, optional
        Whether to apply Hann windowing to each window before inversion (default: True).
    inversion_idx: int, optional
        Index of the inversion to create within the SPM data object (default: 0).
    viz : bool, optional
        Whether to display SPM's inversion progress and diagnostic plots (default: True).
    spm_instance : spm_standalone, optional
        Active standalone SPM instance. If None, a temporary instance is created and closed after
        execution.
    forward_operator : ForwardOperator, optional
        Signed MEG gain for the registered surface set or selected layer. The
        operator is installed in `inversion_idx` before spatial modes are computed.

    Returns
    -------
    results : list
        A list containing:
        - free_energy : ndarray
            Array of model evidence (free energy) values across time windows.
        - wois : ndarray, shape (n_windows, 2)
            Time windows of interest in milliseconds.

    Notes
    -----
    - Register the selected mesh in the target slot using `coregister()` or `opm_headmodel()`.
    - The `prior` index is internally converted to 1-based indexing for MATLAB compatibility.
    - Mesh smoothing uses `spm_eeg_smoothmesh_multilayer_mm`.
    - Spatial mode preparation uses `spm_eeg_inv_prep_modes_xval`.
    - Each windowed inversion uses the **Multiple Sparse Priors (MSP)** algorithm in SPM.
    """

    wois = _compute_wois(
        data_fname=data_fname,
        wois=wois,
        win_size=win_size,
        win_overlap=win_overlap,
        n_temp_modes=n_temp_modes
    )

    # Every time window tests the same anatomical seed. Map it once and use that
    # mesh index for both gain validation and the patch file shared by the windows.
    indices = map_surface_vertices(surf_set, _prior_indices([prior]),
                                  multilayer=layer_name is None)
    norm = _normalize_inversion_inputs(
        foi=foi,
        wois=wois,
        n_spatial_modes=n_spatial_modes
    )

    spatialmodename, nmodes, _ = _prepare_spatial_modes(
        data_fname, surf_set, layer_name, stage, orientation, fixed,
        patch_size, norm['n_spatial_modes'],
        inversion_idx=inversion_idx, spm_instance=spm_instance,
        forward_operator=forward_operator, priors=indices
    )

    data_dir = os.path.dirname(data_fname)
    patchfilename = os.path.join(data_dir, f'patch_{inversion_idx}.mat')
    savemat(patchfilename, {'Ip': indices + 1})

    cfg = _build_invertiter_cfg(
        data_fname=data_fname,
        inversion_idx=inversion_idx,
        invtype='MSP',
        wois=norm['wois'],
        foi=norm['foi'],
        nsmodes=nmodes,
        spatialmodename=spatialmodename,
        n_temp_modes=n_temp_modes,
        patch_size=patch_size,
        hann_windowing=hann_windowing,
        pctest=0,
        n_folds=1,
        patchfilename=patchfilename
    )

    batch(cfg, viz=viz, spm_instance=spm_instance)

    free_energy = _read_sliding_window_free_energy(
        data_fname,
        inversion_idx=inversion_idx
    )

    return [free_energy, norm['wois']]


# pylint: disable=R0912
def _prior_indices(priors):
    """Validate zero-based MSP vertex indices used on the selected cortical mesh."""
    if priors is None:
        return np.array([], dtype=int)
    # Some callers store whole-number IDs in a float array. Verify those values
    # before casting so a fractional seed cannot move to a neighboring vertex.
    indices = np.asarray(priors)
    if not np.issubdtype(indices.dtype, np.integer):
        if (indices.dtype.kind != 'f' or not np.isfinite(indices).all()
                or not np.all(indices == np.floor(indices))):
            raise TypeError("`priors` must contain integer indices")
        indices = indices.astype(int)
    if np.any(indices < 0):
        raise ValueError("`priors` must be non-negative")
    return indices


def _normalize_inversion_inputs(foi=None, woi=None, wois=None,
                                n_spatial_modes=None):
    """
    Normalize common inversion inputs for SPM source inversion.

    Parameters
    ----------
    foi : sequence length 2 or None
        Frequency range of interest. Defaults to [0, 256].
    woi : sequence length 2 or None
        Single time window of interest (ms).
    wois : array-like shape (n_windows, 2) or None
        Multiple windows of interest (ms).
    n_spatial_modes : int or None
        Number of spatial modes. If 'all', returns matlab.double([]). If 'auto', returns 0

    Returns
    -------
    dict
        Keys: 'foi', 'woi', 'wois', 'n_spatial_modes'
    """

    if woi is not None and wois is not None:
        raise ValueError("Specify only one of `woi` or `wois`.")

    # ---- foi ----
    if foi is None:
        foi_arr = np.array([0.0, 256.0])
    else:
        foi_arr = np.asarray(foi).astype(float).squeeze()
        if foi_arr.shape != (2,):
            raise ValueError("`foi` must have shape (2,)")

    # ---- woi ----
    woi_arr = None
    if wois is None:
        if woi is None:
            woi_arr = np.array([-np.inf, np.inf])
        else:
            woi_arr = np.asarray(woi).astype(float).squeeze()
            if woi_arr.shape != (2,):
                raise ValueError("`woi` must have shape (2,)")

    # ---- wois ----
    wois_arr = None
    if wois is not None:
        wois_arr = np.asarray(wois).astype(float)
        if wois_arr.ndim != 2 or wois_arr.shape[1] != 2:
            raise ValueError("`wois` must have shape (n_windows, 2)")

    # ---- spatial modes ----
    if n_spatial_modes=='all':
        n_spatial_modes_norm = matlab.double([])
    elif n_spatial_modes=='auto':
        n_spatial_modes_norm = float(0)
    else:
        n_spatial_modes_norm = float(n_spatial_modes)
        if n_spatial_modes_norm <= 0:
            raise ValueError("`n_spatial_modes` must be > 0")

    return {
        'foi': foi_arr,
        'woi': woi_arr,
        'wois': wois_arr,
        'n_spatial_modes': n_spatial_modes_norm
    }


def _prepare_spatial_modes(data_fname, surf_set, layer_name, stage, orientation, fixed,
                           patch_size, n_spatial_modes, n_folds=1, ideal_pc_test=0,
                           spm_instance=None, inversion_idx=0, forward_operator=None, priors=()):
    """
    Prepare spatial modes for SPM source inversion.

    This function performs the standard preprocessing required before running
    an SPM source inversion. It first smooths the cortical mesh to enforce the
    desired spatial patch size, then computes spatial modes using SPM's
    cross-validation routine (`spm_eeg_inv_prep_modes_xval`). These spatial
    modes reduce the dimensionality of the sensor data and determine the
    projection used during inversion.

    The resulting spatial mode file is saved alongside the input MEEG file and
    is reused by the inversion step.

    Parameters
    ----------
    data_fname : str
        Path to the SPM MEEG `.mat` dataset used for inversion.
    surf_set : LayerSurfaceSet
        Registered surfaces. Layer, stage, orientation and fixed select the mesh.
    priors : sequence of int
        Explicit MSP seeds in zero-based indices of the selected mesh.
    patch_size : float
        Spatial smoothing kernel size in millimetres applied to the mesh
        before inversion.
    n_spatial_modes : int or matlab.double([])
        Number of spatial modes to retain. If `matlab.double([])` is provided,
        SPM determines the number of modes automatically.
    n_folds : int, optional
        Number of folds used for cross-validation when estimating spatial
        modes (default: 1)
    ideal_pc_test : float, optional
        Target percentage of variance explained in the cross-validation test
        set used by SPM when determining spatial modes (default: 0).
    spm_instance : matlab.engine.MatlabEngine or None, optional
        Existing MATLAB engine running SPM. If None, a new SPM context is
        created internally.

    inversion_idx : int, optional
        Zero-based target slot. If it uses a supplied gain, verify the active
        slot and cached gain before computing the spatial modes.

    Returns
    -------
    spatialmodename : str
        Path to the `.mat` file containing the computed spatial modes.
    nmodes : float
        Number of spatial modes retained by SPM.
    pctest : float
        Percentage of variance explained in the cross-validation test set.

    Notes
    -----
    The spatial modes are computed using
    `spm_eeg_inv_prep_modes_xval`, which performs dimensionality reduction
    using sensor covariance structure and cross-validation. The mesh smoothing
    step uses `spm_eeg_smoothmesh_multilayer_mm` to enforce the desired patch
    size on the cortical surface before inversion.
    """
    mesh_fname = surf_set.get_mesh_path(layer_name=layer_name, stage=stage,
                                       orientation=orientation, fixed=fixed)
    n_layers = surf_set.n_layers if layer_name is None else 1
    # A layer comparison may already have installed an external gain. Verify that
    # cache before computing modes. A native SPM slot has no external checksum.
    if forward_operator is None:
        check_spm_gain_cache(data_fname, inversion_idx=inversion_idx)
    else:
        # A direct inversion can select one named block or all blocks in mesh order.
        # Check that correspondence and any MSP seeds before changing the SPM dataset.
        names = surf_set.get_layer_names() if layer_name is None else (layer_name,)
        forward_operator = validate_inversion_forward(
            forward_operator, mesh_fname, names, inversion_idx, priors=priors)
    data_dir, fname_with_ext = os.path.split(data_fname)
    fname, _ = os.path.splitext(fname_with_ext)
    spatialmodesname = os.path.join(data_dir, f'{fname}_testmodes.mat')

    with spm_context(spm_instance) as spm:
        if forward_operator is not None:
            # SPM's mode routine loads the gain from D.val, the active inversion
            # slot. Attachment selects that slot and verifies the gain through SPM.
            attach_forward_operator(data_fname, forward_operator, inversion_idx, spm, mesh_fname)
        # Smoothing follows the registered surface topology. The spatial-mode
        # calculation below uses the corresponding gain at the solver's positions.
        print(f'Smoothing {mesh_fname}')
        spm.spm_eeg_smoothmesh_multilayer_mm(
            mesh_fname,
            float(patch_size),
            float(n_layers),
            nargout=1
        )

        spatialmodename, nmodes, pctest = spm.spm_eeg_inv_prep_modes_xval(
            data_fname,
            n_spatial_modes,
            spatialmodesname,
            float(n_folds),
            float(ideal_pc_test),
            nargout=3
        )

    return spatialmodename, nmodes, pctest


def _build_invertiter_cfg(data_fname, inversion_idx, invtype,
                          foi, nsmodes, spatialmodename, n_temp_modes,
                          patch_size, hann_windowing,
                          woi=None, wois=None,
                          pctest=0, n_folds=1,
                          n_layers=None,
                          patchfilename=None,
                          ebblayer_diag_vertex=None,
                          ebblayer_sum_pair_topk=2,
                          ebblayer_diff_pair_topk=2,
                          ebblayer_diff_use_r=True,
                          ebblayer_diff_min_relative_norm=1e-8,
                          ebblayer_mix=True,
                          ebblayer_smooth_pri=True,
                          ebblayer_res_pri=False,
                          ebblayer_alpha_t95=None,
                          ebblayer_alpha_t99=None,
                          ebblayer_sum_pair_compete=None):
    """
    Build the common SPM invertiter batch configuration.

    Parameters
    ----------
    data_fname : str
        Path to the SPM M/EEG dataset.
    inversion_idx : int
        Zero-based inversion index.
    invtype : str
        SPM inversion type.
    foi : array-like
        Frequency range of interest in Hz.
    nsmodes : int
        Number of spatial modes.
    spatialmodename : str
        Spatial modes file.
    n_temp_modes : int
        Number of temporal modes.
    patch_size : float
        Spatial patch FWHM in millimetres.
    hann_windowing : bool
        Whether to apply Hann windowing.
    woi : array-like or None, optional
        Single time window of interest.
    wois : array-like or None, optional
        Multiple time windows of interest.
    pctest : float, optional
        Cross-validation test percentage.
    n_folds : int, optional
        Number of cross-validation folds.
    n_layers : int or None, optional
        Number of cortical layers.
    patchfilename : str or None, optional
        Fixed patch definition file.
    ebblayer_diag_vertex : int or None, optional
        Zero-based diagnostic vertex on the registered source support.
        Converted to one-based indexing for MATLAB.
    ebblayer_sum_pair_topk : int, optional
        Number of eligible SUM pairs retained per cortical column.
    ebblayer_diff_pair_topk : int, optional
        Number of eligible DIFF pairs retained per cortical column.
    ebblayer_diff_use_r : bool, optional
        Optimize the DIFF mixing ratio rather than use r=1.
    ebblayer_diff_min_relative_norm : float, optional
        Minimum relative DIFF lead-field norm.
    ebblayer_mix : bool, optional
        Apply column-specific covariance family mixing.
    ebblayer_smooth_pri : bool, optional
        Spatially average local laminar covariance matrices.
    ebblayer_res_pri : bool, optional
        Regress combined prior variances on lead-field norms.
    ebblayer_alpha_t95, ebblayer_alpha_t99 : float or None, optional
        EBBlayer sigmoid gain settings. Omit unset fields so that SPM
        supplies its defaults and existing batches remain unchanged.
    ebblayer_sum_pair_compete : bool or None, optional
        Enable soft competition among retained SUM pairs. None omits
        the field for compatibility with earlier SPM batch definitions.

    Returns
    -------
    cfg : dict
        SPM batch configuration dictionary.
    """
    if (woi is None) == (wois is None):
        raise ValueError('Specify exactly one of `woi` or `wois`.')

    custom_cfg = {
        "invfunc": 'Classic',
        "invtype": invtype,
        "woi": woi if woi is not None else wois,
        "foi": np.asarray(foi, dtype=float),
        "hanning": float(hann_windowing),
        "patchfwhm": -float(patch_size),
        "mselect": float(0),
        "nsmodes": float(nsmodes),
        "umodes": np.asarray([spatialmodename], dtype="object"),
        "ntmodes": float(n_temp_modes),
        "priors": {
            "priorsmask": np.asarray([''], dtype="object"),
            "space": 0
        },
        "outinv": '',
    }

    if n_layers is not None:
        custom_cfg["nlayers"] = float(n_layers)

    # EBBlayer algorithm settings. SPM batch menus expect numeric scalars.
    custom_cfg.update({
        "ebblayer_diag_vertex": (
            -1.0 if ebblayer_diag_vertex is None
            else float(ebblayer_diag_vertex) + 1.0
        ),
        "ebblayer_sum_pair_topk": float(ebblayer_sum_pair_topk),
        "ebblayer_diff_pair_topk": float(ebblayer_diff_pair_topk),
        "ebblayer_diff_use_r": float(ebblayer_diff_use_r),
        "ebblayer_diff_min_relative_norm": float(
            ebblayer_diff_min_relative_norm
        ),
        "ebblayer_mix": float(ebblayer_mix),
        "ebblayer_smooth_pri": float(ebblayer_smooth_pri),
        "ebblayer_res_pri": float(ebblayer_res_pri),
    })

    # Older SPM batch definitions do not recognize the optional fields.
    if invtype == 'EBBlayer':
        if ebblayer_sum_pair_compete is not None:
            custom_cfg["ebblayer_sum_pair_compete"] = float(ebblayer_sum_pair_compete)
        if ebblayer_alpha_t95 is not None:
            custom_cfg["ebblayer_alpha_t95"] = float(ebblayer_alpha_t95)
        if ebblayer_alpha_t99 is not None:
            custom_cfg["ebblayer_alpha_t99"] = float(ebblayer_alpha_t99)

    if patchfilename is not None:
        custom_cfg["isfixedpatch"] = {
            "fixedpatch": {
                "fixedfile": np.asarray([patchfilename], dtype="object"),
                "fixedrows": np.array([1, np.inf], dtype=float)
            }
        }
    else:
        custom_cfg["isfixedpatch"] = {
            "randpatch": {
                "npatches": float(512),
                "niter": float(1)
            }
        }

    cfg = {
        "spm": {
            "meeg": {
                "source": {
                    "invertiter": {
                        "D": np.asarray([data_fname], dtype="object"),
                        "val": float(inversion_idx) + 1,
                        "whatconditions": {
                            "all": 1
                        },
                        "isstandard": {
                            "custom": custom_cfg
                        },
                        "modality": np.asarray(['All'], dtype="object"),
                        "crossval": np.asarray(
                            [pctest, n_folds], dtype=float
                        )
                    }
                }
            }
        }
    }

    return cfg


def _compute_wois(data_fname, wois=None, win_size=50, win_overlap=True,
                  n_temp_modes=1):
    """
    Return validated or generated time windows of interest.

    Parameters
    ----------
    data_fname : str
        Path to the SPM MEEG .mat file.
    wois : array-like or None, optional
        Predefined windows of interest, shape (n_windows, 2). If None,
        windows are generated from the dataset time axis.
    win_size : float, optional
        Window duration in milliseconds when generating windows.
    win_overlap : bool, optional
        If True, generate overlapping windows centered on each time sample.
        If False, generate consecutive non-overlapping windows.
    n_temp_modes : int, optional
        Number of temporal modes. Used to validate that each window has
        enough samples for inversion.

    Returns
    -------
    wois : numpy.ndarray
        Array of shape (n_windows, 2) containing window start and end times
        in milliseconds.
    """
    if wois is not None:
        wois = np.asarray(wois).astype(float)
        if wois.ndim != 2 or wois.shape[1] != 2:
            raise ValueError("`wois` must have shape (n_windows, 2)")
        return wois

    _, time, _ = load_meg_sensor_data(data_fname)
    time = np.asarray(time).astype(float).squeeze()

    if time.ndim != 1 or len(time) < 2:
        raise ValueError("Time vector must be one-dimensional with at least 2 samples.")

    if n_temp_modes <= 0:
        raise ValueError("`n_temp_modes` must be > 0.")

    time_step = time[1] - time[0]
    if time_step <= 0:
        raise ValueError("Time vector must be strictly increasing.")

    sampling_rate = 1000.0 / time_step
    win_steps = int(round(float(win_size) / time_step))

    if win_steps < 1:
        raise ValueError("`win_size` is too small for the dataset sampling interval.")

    if (float(win_steps) / float(n_temp_modes)) < 2.0:
        raise ValueError(
            f"win_size={win_size} ms yields only {win_steps} samples ({sampling_rate:.2f} Hz "
            f"sampling). With n_temp_modes={n_temp_modes}, the ratio win_samples / n_temp_modes = "
            f"{win_steps / n_temp_modes:.2f} < 2. Increase win_size or reduce n_temp_modes."
        )

    out_wois = []

    if win_overlap:
        half_win = win_steps / 2.0
        for t_idx in range(len(time)):
            win_l = max(0, int(np.ceil(t_idx - half_win)))
            win_r = min(len(time) - 1, int(np.floor(t_idx + half_win)))
            out_wois.append([time[win_l], time[win_r]])
    else:
        time_steps = np.linspace(
            time[0],
            time[-1],
            int((time[-1] - time[0]) / float(win_size) + 1)
        )
        for i in range(1, len(time_steps)):
            out_wois.append([time_steps[i - 1], time_steps[i]])

    return np.asarray(out_wois).astype(float)


def _read_inversion_results(data_fname, inversion_idx=0, return_mu_matrix=False):
    """
    Read inversion outputs from an SPM MEEG file.

    Parameters
    ----------
    data_fname : str
        Path to the SPM MEEG .mat file.
    inversion_idx : int, optional
        Index of the inversion to read (default: 0).
    return_mu_matrix : bool, optional
        If True, also reconstruct and return the source reconstruction
        matrix M @ U (default: False).

    Returns
    -------
    results : list
        If return_mu_matrix is False:
            [free_energy, cv_err]
        If return_mu_matrix is True:
            [free_energy, cv_err, mu_matrix]
    """
    try:
        with h5py.File(data_fname, 'r') as file:
            inv_struct = file[file['D']['other']['inv'][inversion_idx][0]]['inverse']

            free_energy = np.squeeze(inv_struct['crossF'][()])
            cv_err = np.squeeze(inv_struct['crosserr'][()])

            if not return_mu_matrix:
                return [free_energy, cv_err]

            # SPM can leave trailing source rows empty, e.g. outside an MSP patch.
            # The shared decoder respects the declared row count so each row of
            # M @ U still identifies its registered source.
            weighting_mat = _h5_to_csc(inv_struct['M'])

            u_ref = inv_struct['U'][0][0]
            u_obj = file[u_ref]

            if is_h5_sparse(u_obj):
                data_reduction_mat = _h5_to_csc(u_obj)
            else:
                data_reduction_mat = np.array(u_obj)

            mu_matrix = weighting_mat.dot(data_reduction_mat)
            return [free_energy, cv_err, mu_matrix]

    except OSError:
        mat = loadmat(data_fname, simplify_cells=True)
        inv_struct = mat['D']['other']['inv'][inversion_idx]

        # Be tolerant to whether simplify_cells keeps or removes the 'inverse' level
        if isinstance(inv_struct, dict) and 'inverse' in inv_struct:
            inv_struct = inv_struct['inverse']

        free_energy = np.squeeze(inv_struct['crossF'])
        cv_err = np.squeeze(inv_struct['crosserr'])

        if not return_mu_matrix:
            return [free_energy, cv_err]

        weighting_mat = _mat_to_csc(inv_struct['M'])

        u_matrix = inv_struct['U']
        if isinstance(u_matrix, (list, tuple, np.ndarray)):
            if len(np.shape(u_matrix)) > 0 and np.shape(u_matrix)[0] == 1:
                u_matrix = u_matrix[0]
        data_reduction_mat = _mat_to_csc(u_matrix)

        mu_matrix = weighting_mat.dot(data_reduction_mat)
        return [free_energy, cv_err, mu_matrix]


def _read_sliding_window_free_energy(data_fname, inversion_idx=0):
    """
    Read sliding-window free energy from an SPM MEEG file.

    Parameters
    ----------
    data_fname : str
        Path to the SPM MEEG .mat file.
    inversion_idx : int, optional
        Index of the inversion to read (default: 0).

    Returns
    -------
    free_energy : numpy.ndarray or float
        Free energy values for each sliding window.
    """
    try:
        with h5py.File(data_fname, 'r') as file:
            inv_struct = file[file['D']['other']['inv'][inversion_idx][0]]['inverse']
            free_energy = np.squeeze(inv_struct['crossF'][()])
            return free_energy

    except OSError:
        mat = loadmat(data_fname, simplify_cells=True)
        inv_struct = mat['D']['other']['inv'][inversion_idx]

        if isinstance(inv_struct, dict) and 'inverse' in inv_struct:
            inv_struct = inv_struct['inverse']

        free_energy = np.squeeze(inv_struct['crossF'])
        return free_energy


def _ebblayer_pair_options(n_layers, sum_pair_topk, diff_pair_topk):
    """Determine how many SUM and DIFF pairs SPM can retain for a multilayer mesh."""
    if n_layers < 2:
        raise ValueError("EBBlayer requires a multilayer surface with at least two layers.")
    # Each unordered pair of depths contributes a SUM candidate and a DIFF
    # candidate at one cortical location. Two layers therefore offer one of each.
    n_pairs = n_layers * (n_layers - 1) // 2
    options = {}
    for key, value in (('ebblayer_sum_pair_topk', sum_pair_topk),
                       ('ebblayer_diff_pair_topk', diff_pair_topk)):
        # Adapt the default to the geometry. An explicit count specifies which
        # model to fit, so reject it if it exceeds the available layer pairs.
        if value is None:
            value = min(2, n_pairs)
        elif (isinstance(value, (bool, np.bool_))
              or not isinstance(value, (int, float, np.integer, np.floating))
              or not np.isfinite(value) or int(value) != value or value < 1):
            raise ValueError(f"`{key}` must be a positive integer.")
        if value > n_pairs:
            raise ValueError(f"`{key}` exceeds the number of available layer pairs ({n_pairs}).")
        options[key] = int(value)
    return options


def _ebblayer_options(surf_set, n_layers, layerwise, diag_vertex,
                      sum_pair_topk, diff_pair_topk, diff_use_r,
                      diff_min_relative_norm, mix, smooth_pri, res_pri,
                      alpha_t95=None, alpha_t99=None,
                      sum_pair_compete=None):
    """
    Validate EBBlayer options and map diagnostic vertices onto the
    registered source support.

    Returns a dictionary of EBBlayer-specific arguments for
    _build_invertiter_cfg.
    """
    if not layerwise:
        if diag_vertex is not None:
            raise ValueError("`ebblayer_diag_vertex` is only valid for EBBlayer.")
        return {}

    options = _ebblayer_pair_options(n_layers, sum_pair_topk, diff_pair_topk)

    # Map the original within-layer vertex index onto the registered
    # source support. MATLAB indexing is handled by the batch builder.
    if diag_vertex is not None:
        diagnostic = _prior_indices([diag_vertex])
        options['ebblayer_diag_vertex'] = int(map_surface_vertices(surf_set, diagnostic)[0])

    # Validate logical algorithm switches. Only send explicit overrides
    # for the optional SUM setting so that older SPM builds still work.
    switches = [
        ('ebblayer_diff_use_r', diff_use_r),
        ('ebblayer_mix', mix),
        ('ebblayer_smooth_pri', smooth_pri),
        ('ebblayer_res_pri', res_pri)
    ]
    if sum_pair_compete is not None:
        switches.append(('ebblayer_sum_pair_compete', sum_pair_compete))

    for key, value in switches:
        if not (
            isinstance(value, (bool, np.bool_)) or
            (
                isinstance(value, (int, float, np.integer, np.floating))
                and value in (0, 1)
            )
        ):
            raise ValueError(f"`{key}` must be a boolean or 0/1.")

        options[key] = bool(value)

    # Validate the numerical guard for DIFF lead-field cancellation.
    if (
        isinstance(diff_min_relative_norm, (bool, np.bool_)) or
        not isinstance(
            diff_min_relative_norm,
            (int, float, np.integer, np.floating)
        ) or
        not np.isfinite(diff_min_relative_norm) or
        diff_min_relative_norm < 0
    ):
        raise ValueError(
            "`ebblayer_diff_min_relative_norm` must be "
            "finite and nonnegative."
        )

    options['ebblayer_diff_min_relative_norm'] = float(diff_min_relative_norm)

    # Check overrides before preparing spatial modes or touching the dataset.
    for name, value in (('alpha_t95', alpha_t95), ('alpha_t99', alpha_t99)):
        if value is None:
            continue
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(float(value))):
            raise ValueError(f"`{name}` must be a finite real scalar.")
        options['ebblayer_' + name] = float(value)

    # Match the SPM defaults when only one threshold is overridden.
    if options.get('ebblayer_alpha_t99', 0.20) <= options.get('ebblayer_alpha_t95', 0.05):
        raise ValueError("`alpha_t99` must be greater than `alpha_t95`.")

    return options


def _invert_ebb_base(data_fname, surf_set, layer_name=None, stage='ds',
                     orientation='link_vector', fixed=True, patch_size=5,
                     n_temp_modes=4, n_spatial_modes=None, foi=None, woi=None,
                     hann_windowing=False, n_folds=1, ideal_pc_test=0,
                     inversion_idx=0, viz=True, return_mu_matrix=False,
                     spm_instance=None, layerwise=False,
                     ebblayer_diag_vertex=None,
                     ebblayer_sum_pair_topk=None,
                     ebblayer_diff_pair_topk=None,
                     forward_operator=None,
                     ebblayer_diff_use_r=True,
                     ebblayer_diff_min_relative_norm=1e-8,
                     ebblayer_mix=True,
                     ebblayer_smooth_pri=True,
                     ebblayer_res_pri=False,
                     ebblayer_alpha_t95=None,
                     ebblayer_alpha_t99=None,
                     ebblayer_sum_pair_compete=None):
    """
    Internal implementation for EBB and EBBlayer inversion.

    If layerwise is True, use EBBlayer and validate the corresponding
    algorithm options. Otherwise, use standard EBB.
    """
    n_layers = surf_set.n_layers if layer_name is None else 1

    options = _ebblayer_options(
        surf_set,
        n_layers,
        layerwise,
        ebblayer_diag_vertex,
        ebblayer_sum_pair_topk,
        ebblayer_diff_pair_topk,
        ebblayer_diff_use_r,
        ebblayer_diff_min_relative_norm,
        ebblayer_mix,
        ebblayer_smooth_pri,
        ebblayer_res_pri,
        alpha_t95=ebblayer_alpha_t95,
        alpha_t99=ebblayer_alpha_t99,
        sum_pair_compete=ebblayer_sum_pair_compete
    )

    norm = _normalize_inversion_inputs(
        foi=foi,
        woi=woi,
        n_spatial_modes=n_spatial_modes
    )

    spatialmodename, nmodes, pctest = _prepare_spatial_modes(
        data_fname, surf_set, layer_name, stage, orientation, fixed,
        patch_size, norm['n_spatial_modes'],
        n_folds=n_folds,
        ideal_pc_test=ideal_pc_test,
        inversion_idx=inversion_idx,
        spm_instance=spm_instance,
        forward_operator=forward_operator
    )

    cfg = _build_invertiter_cfg(
        data_fname=data_fname,
        inversion_idx=inversion_idx,
        invtype='EBBlayer' if layerwise else 'EBB',
        woi=norm['woi'],
        foi=norm['foi'],
        nsmodes=nmodes,
        spatialmodename=spatialmodename,
        n_temp_modes=n_temp_modes,
        patch_size=patch_size,
        hann_windowing=hann_windowing,
        pctest=pctest,
        n_folds=n_folds,
        n_layers=n_layers if layerwise else None,
        **options
    )

    batch(cfg, viz=viz, spm_instance=spm_instance)

    return _read_inversion_results(
        data_fname,
        inversion_idx=inversion_idx,
        return_mu_matrix=return_mu_matrix
    )


def _invert_sliding_window_ebb_base(
        data_fname, surf_set, layer_name=None, stage='ds',
        orientation='link_vector', fixed=True, patch_size=5,
        n_temp_modes=1, win_size=50, win_overlap=True,
        n_spatial_modes=None, foi=None, wois=None,
        hann_windowing=False, inversion_idx=0, viz=True,
        spm_instance=None, layerwise=False, forward_operator=None,
        ebblayer_sum_pair_topk=None,
        ebblayer_diff_pair_topk=None,
        ebblayer_diag_vertex=None,
        ebblayer_diff_use_r=True,
        ebblayer_diff_min_relative_norm=1e-8,
        ebblayer_mix=True,
        ebblayer_smooth_pri=True,
        ebblayer_res_pri=False,
        ebblayer_alpha_t95=None,
        ebblayer_alpha_t99=None,
        ebblayer_sum_pair_compete=None):
    """
    Internal implementation for sliding-window EBB and EBBlayer inversion.

    All windows share the same forward model, spatial modes and algorithm
    settings, but their inverse operators are estimated independently.

    Returns
    -------
    results : list
        [free_energy, wois]
    """
    n_layers = surf_set.n_layers if layer_name is None else 1

    options = _ebblayer_options(
        surf_set,
        n_layers,
        layerwise,
        ebblayer_diag_vertex,
        ebblayer_sum_pair_topk,
        ebblayer_diff_pair_topk,
        ebblayer_diff_use_r,
        ebblayer_diff_min_relative_norm,
        ebblayer_mix,
        ebblayer_smooth_pri,
        ebblayer_res_pri,
        alpha_t95=ebblayer_alpha_t95,
        alpha_t99=ebblayer_alpha_t99,
        sum_pair_compete=ebblayer_sum_pair_compete
    )

    wois = _compute_wois(
        data_fname=data_fname,
        wois=wois,
        win_size=win_size,
        win_overlap=win_overlap,
        n_temp_modes=n_temp_modes
    )

    norm = _normalize_inversion_inputs(
        foi=foi,
        wois=wois,
        n_spatial_modes=n_spatial_modes
    )

    spatialmodename, nmodes, _ = _prepare_spatial_modes(
        data_fname, surf_set, layer_name, stage, orientation, fixed,
        patch_size, norm['n_spatial_modes'],
        inversion_idx=inversion_idx,
        spm_instance=spm_instance,
        forward_operator=forward_operator
    )

    cfg = _build_invertiter_cfg(
        data_fname=data_fname,
        inversion_idx=inversion_idx,
        invtype='EBBlayer' if layerwise else 'EBB',
        wois=norm['wois'],
        foi=norm['foi'],
        nsmodes=nmodes,
        spatialmodename=spatialmodename,
        n_temp_modes=n_temp_modes,
        patch_size=patch_size,
        hann_windowing=hann_windowing,
        pctest=0,
        n_folds=1,
        n_layers=n_layers if layerwise else None,
        **options
    )

    batch(cfg, viz=viz, spm_instance=spm_instance)

    free_energy = _read_sliding_window_free_energy(
        data_fname,
        inversion_idx=inversion_idx
    )

    return [free_energy, norm['wois']]


def check_inversion_exists(data_file, inversion_idx=0):
    """
    Verify the presence of source inversion data within an SPM M/EEG dataset file.

    This function checks whether an SPM-compatible M/EEG `.mat` file (either v7.3+ HDF5 or
    pre-v7.3 MATLAB format) contains the required inversion structure (`D.other.inv`), indicating
    that a source reconstruction has been performed.

    Parameters
    ----------
    data_file : str
        Path to the SPM M/EEG `.mat` file.
    inversion_idx: int, optional
        Index of the inversion to use within the SPM data object (default: 0).

    Returns
    -------
    bool
        True if an inversion structure is present in the file.

    Raises
    ------
    KeyError
        If the inversion structure is missing, indicating that source inversion has not been run
        on the dataset.

    Notes
    -----
    - Supports both MATLAB v7.3+ (HDF5) and older pre-v7.3 formats.
    - Used internally by reconstruction utilities such as `load_source_time_series()`.
    """
    try:
        with h5py.File(data_file, 'r') as file:
            if 'inv' not in file['D']['other'] or len(file['D']['other']['inv'])<=inversion_idx:
                raise KeyError('Error: source inversion has not been run on this dataset')
    except OSError:
        mat_contents = loadmat(data_file)
        if 'inv' not in [x[0] for x in mat_contents['D'][0][0]['other'][0][0].dtype.descr] or \
                len(mat_contents['D'][0][0]['other'][0][0]['inv'])<=inversion_idx:
            raise KeyError('Error: source inversion has not been run on this dataset') # pylint: disable=raise-missing-from
    return True


def load_forward_model_vertices(data_file, inversion_idx=0):
    """
    Load the vertex coordinates from the forward model stored in an SPM M/EEG dataset.

    This function extracts the cortical mesh vertices used in the forward model from an
    SPM-compatible `.mat` file, supporting both MATLAB v7.3+ (HDF5) and legacy pre-v7.3 formats.
    The returned array contains the vertex coordinates in MNI space.

    Parameters
    ----------
    data_file : str
        Path to the SPM M/EEG `.mat` file containing the forward model.
    inversion_idx: int, optional
        Index of the forward model to load within the SPM data object (default: 0).

    Returns
    -------
    numpy.ndarray
        Array of vertex coordinates (n_vertices × 3) in MNI space.

    Raises
    ------
    TypeError
        If the file cannot be read as a valid MATLAB file.
    KeyError
        If the forward model or vertex data is missing from the file.

    Notes
    -----
    - For MATLAB v7.3+ files, the function reads directly from the HDF5 hierarchy:
      `D/other/inv/mesh/tess_mni/vert`.
    - For older MATLAB formats, it accesses the corresponding nested struct fields.
    - Typically used after source inversion to recover the 3D cortical geometry associated
      with the lead field model.
    """
    try:
        with h5py.File(data_file, 'r') as file:
            mesh_path = file[file['D']['other']['inv'][inversion_idx][0]]
            verts = mesh_path['mesh']['tess_mni']['vert'][()].T
    except (OSError, KeyError, TypeError):
        try:
            mat_contents = loadmat(data_file, struct_as_record=False, squeeze_me=True)
            verts = mat_contents['D'].other.inv[inversion_idx].mesh.tess_mni.vert
            verts = np.asarray(verts)
        except Exception as exc:
            raise KeyError("Could not load vertex data from the file.") from exc
    return verts


def _rms_gain_cache(data_file, inversion_idx):
    """Resolve the gain selected on one SPM inversion slot, including older headers."""
    validate_slot_index(inversion_idx)
    with open_spm_header(data_file) as header:
        slot = inversion_slot(header, inversion_idx)
        if slot is None:
            raise KeyError("Source inversion has not been run in the requested slot.")
        # RMS can be requested for a different slot from D.val. Read the selected
        # filename and its checksum together from that slot.
        recorded, digest = gain_reference(slot)
    path = Path(data_file)
    if not recorded:
        # Older native headers omit the cache name. SPM's filename embeds the
        # one-based slot number even though callers use zero-based indexing.
        recorded = f'SPMgainmatrix_{path.stem}_{inversion_idx + 1}.mat'
    return path.parent / recorded.replace('\\', '/'), digest


def get_lead_field_rms_diff(data_file, surf_set, inversion_idx=0):
    """Compute the sensor RMS difference between matching pial and white gain columns.

    The selected zero-based SPM inversion slot identifies the gain cache. Older
    slots without a recorded cache name use SPM's conventional dataset-relative
    filename. Registered external caches must match their stored checksum.
    MATLAB v5 and v7.3 caches are supported. Results preserve the
    cache's stored units and conditioning. Gain columns must cover all vertices
    of all layers in the surface set, in contiguous layer-major order.

    Returns one value per cortical column, in the original within-layer order.
    """
    path, digest = _rms_gain_cache(data_file, inversion_idx)
    n_vertices = surf_set.get_vertices_per_layer()
    n_layers = surf_set.n_layers
    if n_vertices < 1 or n_layers < 1:
        raise ValueError("The surface set must contain at least one layer and vertex.")

    def endpoint_rms(source_by_channel):
        if (source_by_channel.ndim != 2 or source_by_channel.shape[0] != n_vertices * n_layers
                or not source_by_channel.shape[1] or source_by_channel.dtype.kind not in 'fiu'):
            raise ValueError("Gain size must match the surface set's layer and vertex counts.")
        # SPM caches store contiguous layer blocks. Intermediate layers are
        # irrelevant to this contrast and can remain on disk for v7.3 files.
        delta = np.subtract(source_by_channel[-n_vertices:], source_by_channel[:n_vertices],
                            dtype=np.float64)
        return np.sqrt(np.mean(np.square(delta, out=delta), axis=1))

    # External registration binds the comparison to the original gain bytes.
    # The v7.3 HDF5 view has sources along axis 0; the v5 reader returns channels
    # along axis 0, so transpose it before using the same endpoint calculation.
    with verified_gain(path, digest):
        if h5py.is_hdf5(path):
            with h5py.File(path, 'r') as cache:
                return endpoint_rms(cache['G'])
        return endpoint_rms(loadmat(path, variable_names=['G'])['G'].T)


def _mat_to_csc(mat):
    return mat if issparse(mat) else csc_matrix(mat)
