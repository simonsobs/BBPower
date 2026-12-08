#!/usr/bin/env python
import numpy as np


def get_bandpower_window(sacc_data=None,
                         wsp_00=None, wsp_02=None, wsp_20=None, wsp_22=None):
    """
    Return bandpower window functions for power spectra. Either reads them
    from a sacc file, or computes them from NaMaster workspaces. In the latter
    case, any filtering transfer function is ignored.

    Arguments
    ---------
    sacc_fn: sacc.sacc.Sacc
        Sacc data set. If not None, this will take precedence.
    wsp_00: pymaster.NmtWorkspace
        Workspace for two spin-0 fields. Ignored if sacc_fn is not None.
    wsp_02: pymaster.NmtWorkspace
        Workspace for spin-0 x spin-2 workspace. Ignored if sacc_fn is given.
    wsp_20: pymaster.NmtWorkspace
        Workspace for spin-0 x spin-2 workspace. Ignored if sacc_fn is given.
    wsp_22: pymaster.NmtWorksapce
        Woekspace for twp spin-2 fields. Ignored if sacc_fn is not None.

    Returns
    -------
    bandpower_window: array-like
        Bandpower window function for 9 field pairs TT,TE,TB,ET,BT,EE,EB,BE,BB.
        Shape (9, nbin, 9, nell).
    """
    field_pairs = ["TT", "TE", "TB", "ET", "BT", "EE", "EB", "BE", "BB"]
    if sacc_data is not None:
        tr = list(sacc_data.tracers.keys())[0]
        _, _, indices = sacc_data.get_ell_cl("cl_bb", tr, tr, return_ind=True)
        bpw = sacc_data.get_bandpower_windows(indices)
        nl, nbin = bpw.weight.shape
        bandpower_window = np.zeros((9, nbin, 9, nl))
        data_types = sacc_data.get_data_types(tracers=(tr, tr))

        # Note that bbpower natively assumes no cross-field pair couplings,
        # i.e., the (9,9) cros-field matrix is diagonal.
        for ifp, fp in enumerate(field_pairs):
            fp = fp.replace("T", "0")
            data_type = f"cl_{fp.lower()}"
            if data_type not in data_types:
                data_type = "cl_bb"

            # Assuming here that every tracer has the same bandpowers
            _, _, indices = sacc_data.get_ell_cl(
                data_type, tr, tr, return_ind=True
            )
            bpw = sacc_data.get_bandpower_windows(indices)
            bandpower_window[ifp, :, ifp, :] += bpw.weight.T
    else:
        # Here we can load the full bandpower window structure, but it will
        # by construction ignore filtering-related terms.
        W00 = wsp_00.get_bandpower_windows()
        W02 = wsp_02.get_bandpower_windows()
        W20 = wsp_20.get_bandpower_windows()
        W22 = wsp_22.get_bandpower_windows()

        nbin = W00.shape[1]
        nell = W00.shape[3]

        bandpower_window = np.zeros((9, nbin, 9, nell))
        bandpower_window[0:1, :, 0:1, :] = W00
        bandpower_window[1:3, :, 1:3, :] = W02
        bandpower_window[3:5, :, 3:5, :] = W20
        bandpower_window[5:9, :, 5:9, :] = W22

    return bandpower_window


def bin_theory_cls(cls, bpwf, cl2dl=False):
    """
    Bandpower convolve theory spectra given a bandpower window function.

    Arguments
    ---------
    cls: dict of arrays
        Dictionary with keys TT, EE, etc. and per-multipole power spectra.
    bpwf: array-like
        Bandpower window function, shape (9, nbin, 9, nl)
    cl2dl: bool
        If True, transform Cl input to Dl output.
    
    Returns
    -------
    clb: dict of arrays
        Dictionary with keys TT, EE, etc. and corresponding bandpowers.
    """
    fields_theory = {"TT": 0, "EE": 1, "BB": 2, "TE": 3}
    fields_all = ["TT", "TE", "TB", "ET", "BT", "EE", "EB", "BE", "BB"]
    nl_th = cls["TT"].shape[0]

    size, n_bins, _, nl = bpwf.shape
    ls = np.arange(nl)
    assert size in [4, 9], "Unexpected number of fields in coupling matrix"
    assert nl <= nl_th, f"Theory spectrum must contain ell up to {nl}."
    if size == 4:
        fields_all = fields_all[-4:]

    cls_dict = {}
    for fp in fields_all:
        if fp in fields_theory:
            cls_dict[fp] = cls[fp][:nl]
            if cl2dl:
                cls_dict[fp] *= ls*(ls+1)/2./np.pi
        else:
            cls_dict[fp] = np.zeros(nl)
    cls_vec = np.array([cls_dict[fp] for fp in fields_all])

    clb = np.dot(bpwf.reshape(size*n_bins, size*nl), cls_vec.reshape(size*nl))
    clb = clb.reshape(size, n_bins)

    return {fp: clb[ifp] for ifp, fp in enumerate(fields_all)}


