#!/usr/bin/env python
import copy
import camb
import numpy as np
import cls_utils as cls


def get_emcee_burnin(chain):
    """
    Returns the burn-in length for the emcee chain based on a conservative
    estimate. If there are not enough converged samples left, raise error.
    """
    import emcee
    import logging
    logging.getLogger("emcee.autocorr").setLevel(logging.ERROR)
    nsamp = chain.shape[1]
    # Assume chain has shape (nwalkers, nsamp, npar_chain)
    tau = emcee.autocorr.integrated_time(chain.transpose(1, 0, 2), quiet=True)
    burnin = int(np.ceil(5 * np.max(tau)))
    if 2*burnin > nsamp and nsamp - burnin < 1000:
        raise ValueError(f"The burnin {burnin} is more than half of the chain,"
                         f" of length {nsamp}, or there are less than 1000 "
                         "samples left.")
    return burnin


def get_Planck2018_cosmo():
    """
    Outputs Planck 2018 LCDM cosmology CAMB parameter dictionary as used by
    BBPower. Should be used in combination with CAMB 1.6.5 to ensure
    compatibility.
    """
    cosmo = {
            "H0": 67.36,
            "As": 2.1e-9,
            "ombh2": 0.02237,
            "omch2": 0.1200,
            "omk": 0.,
            "ns": 0.9649,
            "Alens": 1.0,
            "tau": 0.0544,
            "r": 0.0,
            "mnu": 0.06,
            "lmax": 2550,
            "lens_potential_accuracy": 4,
            "max_eta_k_tensor": 4900,
            "max_l_tensor": 2500,
            "nt": 0.0,
            "ntrun": 0.0,
            "pivot_scalar": 0.05,
            "pivot_tensor": 0.05,
        }
    return cosmo


def get_theory_cls(cosmo_params, lmax, lmin=0, beam_fwhm=None,
                   fully_correlated=False, r=0., AL=1.):
    """
    Computes CAMB theory power spectra given an input cosmology.

    Arguments
    ---------
    :param cosmo_params: dict
        Dictionary containing the cosmology parameters input to CAMB.
        If None, use standard Planck 2018 template used in BBPower
        (https://github.com/simonsobs/BBPower/tree/main/examples/data).
    :param lmax: int
        maximum multipole to output
    :param lmin: int
        minimum multipole to output
    :param beam_fwhm: float
        Beam FWHM to convolve the theory spectrum with, in arcminutes
    :param fully_correlated: bool
        If True, make T, E, and B fully correlated, modifying TE, EB, TB.
    :param r: float
        Tensor-to-scalar ratio input value. Defaults to 0 (no tensor modes).
    :param AL: float
        Lensing scaling factor input value. Defaults to 1 (no delensing).
    """
    if cosmo_params is None:  # Use Planck 2018 standard settings
        cosmo_params = get_Planck2018_cosmo()
    params = copy.deepcopy(cosmo_params)
    params.update({'r': r, 'Alens': AL})
    if params.get("YHe") is None:  # Needed to use with CAMB 1.6.5
        params["YHe"] = np.asarray(
            camb.bbn.get_predictor().Y_He(params["ombh2"], 0.)
        ).item()
    params = camb.set_params(**params)
    results = camb.get_results(params)
    powers = results.get_cmb_power_spectra(params, CMB_unit='muK', raw_cl=True)
    lth = np.arange(lmin, lmax+1)

    if camb.__version__ != "1.6.5":
        print(f"WARNING: you are using CAMB {camb.__version__} to compute "
              "the BB templates. This will likely lead to results different "
              "from the default templates. Install CAMB 1.6.5 to ensure "
              "compatibility.")

    cl_th = {
        "TT": powers["total"][:, 0][lmin:lmax+1],
        "EE": powers["total"][:, 1][lmin:lmax+1],
        "TE": powers["total"][:, 3][lmin:lmax+1],
        "BB": powers["total"][:, 2][lmin:lmax+1]
    }
    for spec in ["EB", "TB"]:
        cl_th[spec] = np.zeros_like(lth, dtype=np.float64)

    if fully_correlated:
        cl_th["TE"] = np.sqrt(cl_th["TT"]*cl_th["EE"])
        cl_th["EB"] = np.sqrt(cl_th["EE"]*cl_th["BB"])
        cl_th["TB"] = np.sqrt(cl_th["TT"]*cl_th["BB"])

    if beam_fwhm is not None:
        sig = beam_fwhm / np.sqrt(8. * np.log(2)) / 60. * np.pi/180.
        bl = np.exp(-0.5*lth*(lth+1)*sig**2)
        cl_th = {spec: cl_th[spec]*bl**2 for spec in cl_th}

    return lth, cl_th


def get_BB_templates(lmax, AL1_r0_template_fn=None, AL1_r1_template_fn=None):
    """
    Ouput CAMB power spectrum templates (C_ell) with standard Planck 2018
    cosmology and two modifications:
    AL=1 and r=0 (cllens), and AL=0 and r=1 (cltens).
    The templates start from lmin = 0. Optionally, reads from files.

    Arguments
    ---------
    lmax: int
        Maximumm multipole to compute in the power spectra
    AL1_r0_template_fn: str
        Directory to txt file without tensor modes and AL=1 scalar modes.
        Must have 5 columns with headers ell  D_TT  D_EE  D_BB  D_TE.
        If both templates are given, read from file.
    AL1_r1_template_fn: str
        Directory to txt file with r=1 tensor modes and AL=1 scalar modes.
        Must have 5 columns with headers ell  D_TT  D_EE  D_BB  D_TE.
        If both templates are given, read from file.

    Returns
    -------
    cltens: dict
        Dictionary with keys TT, EE, BB etc. and values are arrays with per-
        multipole tensor power spectra, shape (lmax+1).
    cllens: dict
        Dictionary with keys TT, EE, BB etc. and values are arrays with per-
        multipole lensing power spectra, shape (lmax+1).
    """
    if AL1_r0_template_fn is not None and AL1_r1_template_fn is not None:
        print("Loading CAMB templates from file.")
        # Load ell and cell
        ls_planck = np.loadtxt(AL1_r0_template_fn)[:, 0]
        cllens_planck = np.loadtxt(AL1_r0_template_fn)[:, 1:]
        cltens_planck = np.loadtxt(AL1_r1_template_fn)[:, 1:]
        cltens_planck = cltens_planck - cllens_planck[:len(cltens_planck), :]

        # Restrict to multipoles > 1
        cllens_planck = cllens_planck[ls_planck >= 2, :]
        cltens_planck = cltens_planck[ls_planck >= 2, :]
        ls_planck = ls_planck[ls_planck >= 2]

        # Compute C_ell
        dl2cl = 1. / (ls_planck*(ls_planck + 1)/2./np.pi)
        cllens_planck *= dl2cl[:, None]
        cltens_planck *= dl2cl[:, None]

        # Add in multipoles 0 and 1
        ls_planck = np.concatenate(([0, 1], ls_planck))[:lmax+1]
        cllens = np.vstack((np.zeros((2, 4)), cllens_planck))[:lmax+1, :]
        cltens = np.vstack((np.zeros((2, 4)), cltens_planck))[:lmax+1, :]

        # Make dictionaries
        cllens = {k: v for k, v in zip(["TT", "EE", "BB", "TE"], cllens.T)}
        cltens = {k: v for k, v in zip(["TT", "EE", "BB", "TE"], cltens.T)}
    else:
        print("Generating CAMB templates.")
        cosmo = get_Planck2018_cosmo()
        _, cltens = get_theory_cls(cosmo, lmax, r=1., AL=0.)
        _, cllens = get_theory_cls(cosmo, lmax, r=0., AL=1.)

    return cltens, cllens


def get_gaussian_r_AL(lb, cb, bpwf, cov_b, AL_fid=1., b=None,
                      marg_over_AL=True, return_temp=False,
                      lmin_analysis=30, lmax_analysis=300,
                      AL1_r0_template_fn=None,
                      AL1_r1_template_fn=None,
                      bandpowers_unitless=False):
    """
    Computes exact (r, Alens) best-fit and covariance from CMB bandpowers and
    covariance, assuming Gaussianity, and ignoring priors. Optionally, fix
    Alens to AL_fid and solve the 1D problem.

    Arguments
    ---------
    lb: numpy.ndarray
        Effective bandpower values per bin
    cb: numpy.ndarray
        measured CMB bandpower values, shape (nfield, nbin) or (nbin).
        nfield has to be at least 4 (if only polarization field are present),
        or should contain EE, EB, BE, BB in the last 4 positions. Otherwise,
        just contains BB.
    bpwf: numpy.ndarray
        Shape (nfield, nbin, nfield, nl) or (nbin, nl).
        Bandpower window function.
    cov_b: numpy.ndarray
        measured CMB error bars, shape (nfield, nbin, nfield, nbin) or
        (nbin, nbin).
    r_fid: float
        fiducial r value
    AL_fid: float
        fiducial A_Lens value
    b: pymaster.NmtBin
        NaMaster multipole binning object. Takes precendence over lb if given.
    marg_over_AL: bool
        If True, marginalize over AL, otherwise keep it fixed at AL_fid.
    lmin_analysis: int
        Minimum multipole to consider in the analysis. Defaults to 30.
    lmax_analysis: int
        Maximum multipole to consider in the analysis. Defaults to 300.
    AL1_r0_template_fn: str, optional.
        Directory to txt file without tensor modes and AL=1 scalar modes.
        Must have 5 columns with headers ell  D_TT  D_EE  D_BB  D_TE.
        If both templates are given, read from file.
    AL1_r1_template_fn: str, optional.
        Directory to txt file with r=1 tensor modes and AL=1 scalar modes.
        Must have 5 columns with headers ell  D_TT  D_EE  D_BB  D_TE.
        If both templates are given, read from file.
    bandpowers_unitless: bool
        If True, assumes that cb and sqrt(cov_b[i,j]) are given in units of the
        fiducial model's lensing bandpowers.

    Returns
    -------
    best_fit: float or array-like
        Maximum-likelihood estimate on r (and AL, if marg_over_AL is True).
    cov: float or array-like
        Gaussian covariance on r and AL (shape (2, 2)), or variance on r,
        if marg_over_AL is False.
    """
    if b is not None:
        lb = b.get_effective_ells()
    nl = bpwf.shape[-1]
    msk_lb = np.logical_and(lb >= lmin_analysis,
                            lb <= min(nl-1, lmax_analysis))

    if b is not None:
        ls = np.arange(nl)
        # Get lmin and lmax based on constrained bandpower set
        lmin_ls = b.get_ell_min(np.where(lb == lb[msk_lb][0])[0][0])
        lmax_ls = b.get_ell_max(np.where(lb == lb[msk_lb][-1])[0][0])
        msk_ls = np.logical_and(ls >= lmin_ls, ls <= lmax_ls)

    cltens, cllens = get_BB_templates(
        nl-1,
        AL1_r0_template_fn=AL1_r0_template_fn,
        AL1_r1_template_fn=AL1_r1_template_fn
    )

    if return_temp:
        return np.arange(nl), cltens, cllens

    cbtens = cls.bin_theory_cls(cltens, bpwf)["BB"][msk_lb]
    cblens = cls.bin_theory_cls(cllens, bpwf)["BB"][msk_lb]

    if b is None:
        # We find the multipole mask based on the support of the pol bandpowers
        tol = 1e-4  # ignore multipoles with <0.01% contributions
        W_abs = np.abs(bpwf[:, msk_lb, :, :])
        peak = W_abs.max(axis=-1, keepdims=True)
        msk_ls = np.any(W_abs > tol * peak, axis=(0, 1, 2))

    # We ignore temperature powers, and restrict to analysis ell range
    bpwf = bpwf[-4:, :, -4:, msk_ls][:, msk_lb, :, :]
    if cov_b.ndim == 4:  # If covariance contains more then just BB
        cov_b = cov_b[-1, msk_lb, -1, :][..., msk_lb]
    elif cov_b.ndim == 2:  # If covariance contains just BB
        cov_b = cov_b[msk_lb, :][:, msk_lb]
    else:
        raise ValueError(f"BPWF has wrong shape {bpwf.shape}.")
    cb = cb[msk_lb]

    if bandpowers_unitless:
        cb *= cblens
        cov_b *= np.outer(cblens, cblens)
    Sinv_cb = np.linalg.solve(cov_b, cb)

    if not marg_over_AL:  # 1D problem
        T, L = cbtens, cblens
        F = T.T @ np.linalg.solve(cov_b, T)
        Sinv_L = np.linalg.solve(cov_b, L)
        best_fit = T.T @ (Sinv_cb - AL_fid*Sinv_L) / F
        cov = 1. / F
    else:  # 2D problem
        T = np.column_stack([cbtens, cblens])
        F = T.T @ np.linalg.solve(cov_b, T)
        best_fit = np.linalg.solve(F, T.T @ Sinv_cb)
        cov = np.linalg.inv(F)
    return best_fit, cov
