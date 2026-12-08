import yaml
import sacc
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import cosmo_utils as cos

from getdist import plots, MCSamples
from getdist.gaussian_mixtures import GaussianND
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'


labels_dict = {
    'A_lens': '$A_{\\rm lens}$',
    'r_tensor': '$r$',
    'beta_d': '$\\beta_d$',
    'epsilon_ds': '$\\epsilon_{ds}$',
    'alpha_d_bb': '$\\alpha_d^{BB}$',
    'amp_d_bb': '$A_d^{BB}$',
    'alpha_d_ee': '$\\alpha_d^{EE}$',
    'amp_d_ee': '$A_d^{EE}$',
    'beta_s': '$\\beta_s$',
    'alpha_s_bb': '$\\alpha_s^{BB}$',
    'amp_s_bb': '$A_s^{BB}$',
    'alpha_s_ee': '$\\alpha_s^{EE}$',
    'amp_s_ee': '$A_s^{EE}$',
    'amp_s_beta': '$B_s$',
    'amp_d_beta': '$B_d$',
    'gamma_d_beta': '$\\gamma_d',
    'gamma_s_beta': '$\\gamma_s$'
}


def _yaml_loader(config):
    """
    Custom yaml loader to load the configuration file.
    """
    def path_constructor(loader, node):
        return "/".join(loader.construct_sequence(node))
    yaml.SafeLoader.add_constructor("!path", path_constructor)
    with open(config, "r") as f:
        return yaml.load(f, Loader=yaml.SafeLoader)


def main(args):
    """
    Plot power spectra and per-bandpower parameter estimates for the
    per-bandpower model of BBPower. Reads in the nominal model chain and
    compares the per-bandpower Fisher estimate in the (r, Alens) plane with 
    the nominal MCMC results.
    """
    config = _yaml_loader(args.config)
    plot_dir = f"{config['chains_dir']}/plots"
    if not os.path.isdir(plot_dir):
        print(f"Making directory {plot_dir}")
        os.makedirs(plot_dir, exist_ok=True)
    lmin = max(config["BBPlotter"]["lmin_plot"], config["BBCompSep"]["l_min"])
    lmax = min(config["BBPlotter"]["lmax_plot"], config["BBCompSep"]["l_max"])

    # Plot best-fit C_ells
    map_sets = list(config["global"]["map_sets"].keys())
    nbands = len(map_sets)
    fn_sacc = config['global']['data']['cells_coadded']

    fig, axes = plt.subplots(len(map_sets), 1, figsize=(5, 2.5*nbands),
                             gridspec_kw={'hspace': 0.})

    for i_map_set in range(nbands):
        ax = axes[i_map_set]
        tr = map_sets[i_map_set]

        l_data, cl_data, cov_data = sacc.Sacc.load_fits(fn_sacc).get_ell_cl(
            "cl_bb", tr, tr, return_cov=True)
        msk_data = np.logical_and(l_data <= config["BBCompSep"]["l_max"],
                                  l_data >= config["BBCompSep"]["l_min"])
        l_data = l_data[msk_data]
        cl_data = cl_data[msk_data]
        cov_data = cov_data[msk_data][:, msk_data]

        err_data = np.sqrt(np.diag(cov_data))
        n_bpws = len(l_data)

        for comp in ["cmb", "synch", "dust", "all"]:
            label = "" if comp == "all" else f"_{comp}"
            ls = ":" if comp == "all" else "-"
            fn_sacc_fiducial = f"{config['chains_dir']}/cls_fid.fits"
            fn_sacc_best_fit = f"{config['chains_dir']}/cells_model{label}.fits"  # noqa: E501
            s = sacc.Sacc.load_fits(fn_sacc_best_fit)
            lb, db = s.get_ell_cl("cl_bb", tr, tr)
            lbmsk = np.logical_and(lb <= lmax, lb >= lmin)
            ax.plot(lb[lbmsk], db[lbmsk], label=comp, ls=ls)
            if comp == "all":
                ax.errorbar(l_data[lbmsk], cl_data[lbmsk], err_data[lbmsk],
                            color="k", ls="", marker=".", label="data")
                if os.path.isfile(fn_sacc_fiducial):
                    s_fid = sacc.Sacc.load_fits(fn_sacc_fiducial)
                    lb_fid, db_fid = s_fid.get_ell_cl("cl_bb", tr, tr)
                    lmsk = np.logical_and(lb_fid >= lmin, lb_fid <= lmax)
                    ax.plot(lb_fid[lmsk], db_fid[lmsk], "k--",
                            label="fiducial")
        ax.set_title(tr, y=0.9, va="top", fontsize=9)
        ax.set_ylabel(r"$D^{BB}_\ell$")
    axes[-1].set_xlabel(r"$\ell$")
    axes[0].legend(frameon=False, bbox_to_anchor=(1.03, 1), loc='upper left')
    fig.align_ylabels()

    plt.suptitle("Component-wise best-fit spectra",
                 fontsize=16, fontweight="bold", y=0.92)
    plt.savefig(f"{plot_dir}/ellwise_best_fit.pdf", bbox_inches="tight")
    print(f"{plot_dir}/ellwise_best_fit.pdf")

    # Plot per-ell parameters
    chains_fn = config["chains_dir"] + "/emcee_bpw{i_bpw:02}.npz"
    chains_0 = np.load(chains_fn.format(i_bpw=1))
    npar = len(chains_0["names"])

    fig, axes = plt.subplots(npar, nbands, figsize=(3*nbands, npar*2),
                             sharex=True, sharey='row',
                             gridspec_kw={'hspace': 0., 'wspace': 0.})

    for i_map_set in range(nbands):
        tr = map_sets[i_map_set]
        chains = []

        for i_bpw in range(n_bpws):
            chains += [np.load(chains_fn.format(i_bpw=i_bpw))]

        for ipar, par in enumerate(chains_0["names"]):
            ax = axes[ipar, i_map_set]
            if par == "r_tensor":
                r_best = np.load(
                    config["chains_dir"]+'/fisher_per_bandpower.npz'
                )["r_best"]
                sigma_r = np.load(
                    config["chains_dir"]+'/fisher_per_bandpower.npz'
                )["sigma_r"]
                ax.axhspan(r_best-sigma_r, r_best+sigma_r, alpha=0.3,
                           color=plt.get_cmap("tab10")(ipar))
            if par == "A_lens":
                AL_best = np.load(
                    config["chains_dir"]+'/fisher_per_bandpower.npz'
                    )["AL_best"]
                sigma_AL = np.load(
                    config["chains_dir"]+'/fisher_per_bandpower.npz'
                )["sigma_AL"]
                ax.axhspan(AL_best-sigma_AL, AL_best+sigma_AL, alpha=0.3,
                           color=plt.get_cmap("tab10")(ipar))
            samps = np.array([chains[i_bpw]["chain"][..., ipar].flatten()
                              for i_bpw in range(n_bpws)], dtype=np.float64)
            mean = np.mean(samps, axis=-1)
            std = np.std(samps, axis=-1)
            ax.errorbar(
                l_data, mean, std, marker=".", ls="",
                c=plt.get_cmap("tab10")(ipar))
            if i_map_set == 0:
                ax.set_ylabel(labels_dict[par])
            else:
                ax.tick_params(axis='y', labelleft=False)
            ax.set_title(tr, y=0.9, va="top", fontsize=7)
        axes[-1, i_map_set].set_xlabel(r"$\ell$")

    fig.align_ylabels()
    plt.suptitle("Bandpower-wise frequency model parameters",
                 fontsize=16, fontweight="bold", y=0.92)

    plt.savefig(f"{plot_dir}/ellwise_parameters.pdf", bbox_inches="tight")
    print(f"{plot_dir}/ellwise_parameters.pdf")

    # Read MCMC samples from vanilla likelihood
    chains_fn = config["chains_dir"] + "/emcee.npz"
    chains = np.load(chains_fn)

    names_common = list(set(list(chains['names'])))
    msk_common = np.array([n in names_common for n in chains['names']])
    _, _, npar_chain = chains['chain'].shape

    burnin = cos.get_emcee_burnin(chains["chain"])
    chain = chains['chain'][:, burnin:, :].reshape([-1, npar_chain])[:, msk_common]  # noqa
    names_common = np.array(chains['names'])[msk_common]
    labels = [labels_dict[n].replace("$", "") for n in names_common]

    samples = MCSamples(samples=chain, names=names_common, labels=labels)
    file = np.load(f"{config['chains_dir']}/fisher_per_bandpower.npz")
    bestfit = np.array([file["r_best"], file["AL_best"]], dtype=np.float64)
    cov = file["covar_r_AL"]

    # Plot MCMC samples vs 2D Gaussian contours
    gauss = GaussianND(mean=bestfit, cov=cov, names=['r_tensor', 'A_lens'],
                       labels=[r'r', r'A_L'])
    samples_gauss = gauss.MCSamples(100000, random_state=42)

    limits = {}
    for p in ['r_tensor', 'A_lens']:
        vals = np.concatenate([s.samples[:, s.index[p]]
                               for s in [samples, samples_gauss]])
        lo, hi = np.quantile(vals, [0.0005, 0.9995])
        limits[p] = (lo - 0.05*(hi-lo), hi + 0.05*(hi-lo))

    g = plots.get_single_plotter(width_inch=7)
    g.settings.title_limit_labels = False
    g.triangle_plot([samples, samples_gauss],
                    params=['r_tensor', 'A_lens'],
                    filled=True,
                    contour_colors=['royalblue', 'darkorange'],
                    legend_labels=['Full', 'Per bandpower'],
                    param_limits=limits)

    for i, p in enumerate(['r_tensor', 'A_lens']):
        ax = g.subplots[i, i]
        for j, s in enumerate([samples, samples_gauss]):
            q32, q68 = np.quantile(s.samples[:, s.index[p]], [0.32, 0.68])
            ax.text(
                0.98, 0.95 - 0.13*j,
                rf'${q32:.3f} < $'+labels_dict[p]+rf'$ < {q68:.3f}$',
                transform=ax.transAxes,
                ha='right', va='top',
                color=['royalblue', 'darkorange'][j],
                fontsize=10
            )
    plt.savefig(f"{plot_dir}/triangle_per_bandpower.pdf", bbox_inches='tight')
    print(f"{plot_dir}/triangle_per_bandpower.pdf")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str,
        help="Path to yaml file with pipeline configuration"
    )

    args = parser.parse_args()
    main(args)
