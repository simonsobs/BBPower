import argparse
from copy import deepcopy
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
import numpy as np

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
)

# Seed file layout: MAGIC + salt + nonce + encrypted seed (with 16-byte tag).
# Any change to the layout or to the scrypt settings needs a new MAGIC, since
# existing seed files could otherwise no longer be opened.
MAGIC = b"BLINDSEED1\n"
SALT_BYTES = 16
NONCE_BYTES = 12
SEED_BYTES = 32
TAG_BYTES = 16
SCRYPT_SETTINGS = {'n': 2**17, 'r': 8, 'p': 1}  # 128 MB per attempt
MIN_PASSPHRASE = 12

# Parameters setting a reference frequency or scale, which are never blinded
PIVOTS = ['nu0', 'ell0', 'decorr_nu01', 'decorr_nu02']
# Spectra to blind, which are the only ones in the blinded file
POL_SPECTRA = ['cl_ee', 'cl_eb', 'cl_be', 'cl_bb']
# Additional parameters used to blind EE, EB and BE: an amplitude of the
# scalar CMB EE spectrum, and a polarization rotation angle in degrees.
CMB_PARAMETERS = {'cmb_amplitude': 1., 'cmb_angle': 0.}
# Default maximum shifts of fixed parameters. For others it is 10%.
FIXED_MAX_SHIFTS = {'r_tensor': 0.1, 'cmb_angle': 1.}


def _get_cipher(passphrase, salt):
    """
    Returns the AES-256-GCM cipher whose key is derived from a passphrase.
    """
    kdf = Scrypt(salt=salt, length=32, **SCRYPT_SETTINGS)
    return AESGCM(kdf.derive(passphrase.encode('utf-8')))


def encrypt_seed(seed, passphrase):
    """
    Encrypts a seed with a passphrase. Returns the contents of a seed file.
    """
    salt = secrets.token_bytes(SALT_BYTES)
    nonce = secrets.token_bytes(NONCE_BYTES)
    cipher = _get_cipher(passphrase, salt)
    return MAGIC + salt + nonce + cipher.encrypt(nonce, seed, MAGIC)


def decrypt_seed(contents, passphrase):
    """
    Decrypts the contents of a seed file. Raises InvalidTag if the passphrase
    is wrong or the contents were altered.
    """
    i_nonce = len(MAGIC) + SALT_BYTES
    i_seed = i_nonce + NONCE_BYTES
    cipher = _get_cipher(passphrase, contents[len(MAGIC):i_nonce])
    return cipher.decrypt(contents[i_nonce:i_seed], contents[i_seed:], MAGIC)


def load_seed(fname):
    """
    Prompts for the passphrase of a seed file and returns the seed.
    """
    with open(fname, 'rb') as f:
        contents = f.read()
    size = len(MAGIC) + SALT_BYTES + NONCE_BYTES + SEED_BYTES + TAG_BYTES
    if not contents.startswith(MAGIC) or len(contents) != size:
        raise ValueError(f"{fname} is not a seed file, or it is damaged")
    passphrase = getpass.getpass(f"Passphrase for {fname}: ")
    try:
        return decrypt_seed(contents, passphrase)
    except InvalidTag:
        raise ValueError(f"Could not decrypt {fname}: wrong passphrase "
                         "or damaged file") from None


def combine_seeds(seeds):
    """
    Hashes several seeds into one secret key. Their order doesn't matter, and
    the key is unknown to anyone missing at least one of them.
    """
    if len(set(seeds)) != len(seeds):
        raise ValueError("The seeds must be different from each other")
    return hashlib.sha256(b"blinding-v1" + b"".join(sorted(seeds))).digest()


def random_uniform(key, name):
    """
    Returns a number in [0, 1) that depends only on the key and on a name.
    Every parameter thus keeps its random number no matter which other
    parameters are in the model.
    """
    digest = hmac.new(key, f"shift:{name}".encode('utf-8'),
                      hashlib.sha256).digest()
    return int.from_bytes(digest[:8], 'big') / 2**64


def _parameter_sections(config):
    """
    Iterates over all dictionaries of parameters in the BBCompSep config.
    """
    yield config['cmb_model']['params']
    for c_name, comp in config['fg_model'].items():
        if c_name.startswith('component_'):
            for tag in ['sed_parameters', 'cross', 'decorr', 'moments']:
                yield comp.get(tag) or {}
            for section in (comp.get('cl_parameters') or {}).values():
                yield section or {}
    systematics = config.get('systematics') or {}
    for bandpass in (systematics.get('bandpasses') or {}).values():
        yield bandpass.get('parameters') or {}


def get_pivots(config):
    """
    Returns the names of all reference frequencies and scales. These are
    conventions instead of physical parameters, so they are never blinded.
    """
    return [name for section in _parameter_sections(config)
            for name, p in section.items() if p[0] in PIVOTS]


def free_parameters(config, names):
    """
    Returns a copy of the config where the given parameters are not fixed.
    The model hard-codes the values of some fixed parameters (e.g. those of
    SEDs), so they need to be free in order to shift them.
    """
    config = deepcopy(config)
    for section in _parameter_sections(config):
        for name, p in section.items():
            if name in names and p[1] == 'fixed':
                # This prior is never used, only its central value is
                section[name] = [p[0], 'Gaussian', [p[2][0], 1.]]
    return config


def get_shift_ranges(config, max_shifts=None, reference=None):
    """
    Finds the reference value of each parameter to blind, and the range its
    shifted value will be drawn from. Nothing here is secret.

    By default all parameters are blinded, both free and fixed, except for
    reference frequencies and scales. They start from their initial or fixed
    value in the config file, and go up to
        * Gaussian priors: half a sigma to either side.
        * tophat priors: halfway to either edge. If an edge is infinite, the
          distance to the other one is used.
        * fixed: 0.1 for r_tensor, and 10% of their value for all others.
    The parameters in CMB_PARAMETERS are added to those in the config file.
    Their maximum shifts are 10% for the amplitude and 1 degree for the angle.

    Parameters
    ----------
    config : dict
        Configuration of BBCompSep.
    max_shifts : dict
        Maximum shift to either side for individual parameters, overriding
        the default. Parameters are not blinded if this is zero.
    reference : dict
        Reference values of free parameters, overriding the initial ones.

    Returns
    -------
    ranges : dict
        Tuple (reference, lower edge, upper edge) for each parameter.
    """
    from param_manager import ParameterManager

    params = ParameterManager(config)
    pivots = get_pivots(config)
    max_shifts = {k: float(v) for k, v in (max_shifts or {}).items()}
    reference = {k: float(v) for k, v in (reference or {}).items()}
    fixed = {k: v for k, v in params.p_fixed if k not in pivots}
    fixed.update(CMB_PARAMETERS)
    for name in max_shifts:
        if name not in fixed and name not in params.p_free_names:
            raise KeyError(f"max_shifts: {name} is not a model parameter "
                           "that can be blinded")
        if not 0 <= max_shifts[name] < np.inf:
            raise ValueError(f"max_shifts: wrong value for {name}")
    for name in reference:
        if name not in params.p_free_names:
            raise KeyError(f"reference: {name} is not a free parameter")

    ranges = {}
    for name, prior, p0 in zip(params.p_free_names, params.p_free_priors,
                               params.p0):
        ref = reference.get(name, float(p0))
        is_gaussian = prior[1].lower() == 'gaussian'
        if is_gaussian:
            edge_lo, edge_hi = -np.inf, np.inf
        else:
            edge_lo, edge_hi = float(prior[2][0]), float(prior[2][2])
        if not edge_lo <= ref <= edge_hi:
            raise ValueError(f"Reference value of {name} is outside its prior")

        if name in max_shifts:
            if max_shifts[name] == 0:
                continue
            down = up = max_shifts[name]
        elif is_gaussian:
            down = up = 0.5 * float(prior[2][1])
        else:
            down, up = 0.5 * (ref - edge_lo), 0.5 * (edge_hi - ref)
            if np.isinf(down):
                down = up
            if np.isinf(up):
                up = down
        lo, hi = max(ref - down, edge_lo), min(ref + up, edge_hi)
        if not (np.isfinite([lo, hi]).all() and lo < hi):
            raise ValueError(f"Can't choose a shift for {name} from its "
                             "prior. Please add it to max_shifts.")
        ranges[name] = (ref, lo, hi)

    for name, value in fixed.items():
        default = FIXED_MAX_SHIFTS.get(name, 0.1 * abs(value))
        shift = max_shifts.get(name, default)
        if shift > 0:
            ranges[name] = (value, value - shift, value + shift)
        elif name not in max_shifts:
            raise ValueError(f"Can't choose a shift for {name}, since it is "
                             "fixed to zero. Please add it to max_shifts "
                             "(use 0 to leave it unblinded).")
    if not ranges:
        raise ValueError("There are no parameters to blind")
    return ranges


def group_data(s):
    """
    Returns the indices of the data points of a sacc object for each spectrum,
    in a dictionary with keys (data type, tracers).
    """
    groups = {}
    for i, d in enumerate(s.data):
        groups.setdefault((d.data_type, tuple(d.tracers)), []).append(i)
    return {k: np.array(v) for k, v in groups.items()}


def select_polarization(s):
    """
    Removes all spectra involving temperature from a sacc object. They aren't
    blinded, so they can't be in the blinded file.
    """
    keep = np.array([d.data_type in POL_SPECTRA for d in s.data], dtype=bool)
    if not np.any(keep):
        raise ValueError("The sacc file has no polarization spectra")
    s.keep_indices(keep)


def get_model_config(config, s):
    """
    Returns a copy of the BBCompSep config that describes all the maps and
    polarization channels in a sacc object, instead of just those to be used
    in the fit.
    """
    groups = group_data(s)
    cl_types = {cl_typ for cl_typ, _ in groups}

    # Sort the maps such that (map1, map2) is always the order in the file
    partners = {}
    for _, (tr1, tr2) in groups:
        partners.setdefault(tr1, set()).add(tr2)
        partners.setdefault(tr2, set())
    tr_names = sorted(partners, key=lambda tr: -len(partners[tr]))
    order = {tr: i for i, tr in enumerate(tr_names)}
    if any(order[tr1] > order[tr2] for _, (tr1, tr2) in groups):
        raise ValueError("The order of the maps in the sacc file "
                         "isn't the same for all spectra")
    missing = [tr for tr in config['map_sets'] if tr not in order]
    if missing:
        raise ValueError(f"Map sets missing in the sacc file: {missing}")

    config = deepcopy(config)
    config['map_sets'] = {tr: config['map_sets'].get(tr) for tr in tr_names}
    pols = [p for p in ['E', 'B'] if f'cl_{p}{p}'.lower() in cl_types]
    if not set(config['pol_channels']) <= set(pols):
        raise ValueError("Polarization channels missing in the sacc file")
    config['pol_channels'] = pols
    return config


def setup_model(compsep, s, map_sets):
    """
    Prepares a BBCompSep object to evaluate its model for all E and B spectra
    in a sacc object. This is used instead of `BBCompSep.parse_sacc_file`,
    since that applies scale cuts, and writes the unblinded data to disk.

    Parameters
    ----------
    compsep : BBCompSep
        Its config must come from `get_model_config`.
    s : sacc.Sacc
        Data to blind.
    map_sets : list
        Names of the maps in the original config, whose order determines
        which bandpass systematics correspond to each map.
    """
    from bandpasses import Bandpass
    from fg_model import FGModel
    from param_manager import ParameterManager

    config = compsep.config
    groups = group_data(s)
    tr_names = list(config['map_sets'])
    compsep.pols = config['pol_channels']
    compsep.nfreqs = len(tr_names)
    compsep.npol = len(compsep.pols)
    compsep.nmaps = compsep.nfreqs * compsep.npol
    compsep.index_ut = np.triu_indices(compsep.nmaps)
    compsep.ncross = (compsep.nmaps * (compsep.nmaps + 1)) // 2
    compsep.pol_order = dict(zip(compsep.pols, range(compsep.npol)))
    compsep.vector_indices = compsep.vector_to_matrix(
        np.arange(compsep.ncross, dtype=int)
    ).astype(int)

    # Bandpasses. Number 0 has no systematics.
    compsep.bpss = []
    for tn in tr_names:
        number = map_sets.index(tn) + 1 if tn in map_sets else 0
        t = s.tracers[tn]
        dnu = np.zeros_like(t.nu)
        dnu[1:-1] = 0.5 * (t.nu[2:] - t.nu[:-2])
        dnu[0] = t.nu[1] - t.nu[0]
        dnu[-1] = t.nu[-1] - t.nu[-2]
        compsep.bpss.append(Bandpass(t.nu, dnu, t.bandpass, number, config))

    # Multipoles and bandpower windows
    pol = compsep.pols[0].lower()
    ind0 = groups[(f'cl_{pol}{pol}', (tr_names[0], tr_names[0]))]
    compsep.n_bpws = len(ind0)
    win0 = s.data[ind0[0]]['window']
    mask_w = win0.values > 1
    compsep.bpw_l = win0.values[mask_w]
    compsep.n_ell = len(compsep.bpw_l)
    compsep.dl2cl = 2 * np.pi / (compsep.bpw_l * (compsep.bpw_l + 1))
    compsep.windows = np.zeros([compsep.ncross, compsep.n_bpws,
                                compsep.n_ell])
    for b1, b2, p1, p2, _, _, ind_vec in compsep._freq_pol_iterator():
        cl_typ = f'cl_{compsep.pols[p1]}{compsep.pols[p2]}'.lower()
        ind = groups.get((cl_typ, (b1, b2)), [])
        if len(ind) != compsep.n_bpws:
            raise ValueError("All power spectra need to be "
                             "sampled at the same ells")
        w = s.get_bandpower_windows(ind)
        compsep.windows[ind_vec] = w.weight[mask_w, :].T

    # Model
    if config['fg_model'].get('use_moments'):
        compsep.precompute_w3j()
    compsep.load_cmb()
    compsep.fg_model = FGModel(config)
    compsep.params = ParameterManager(config)


def get_model_shift(compsep, s, reference, shifted):
    """
    Computes the difference between the BBCompSep model for two sets of
    parameters. Returns it for all data points of a sacc object, in the same
    order.
    """
    cls = compsep.model(shifted) - compsep.model(reference)
    index = {tr: i for i, tr in enumerate(compsep.config['map_sets'])}
    pols = {p.lower(): i for i, p in enumerate(compsep.pols)}
    shift = np.zeros(len(s.data))
    for (cl_typ, (tr1, tr2)), ind in group_data(s).items():
        p1, p2 = cl_typ[-2:]
        if p1 in pols and p2 in pols:
            shift[ind] = cls[:, pols[p1] + compsep.npol * index[tr1],
                             pols[p2] + compsep.npol * index[tr2]]
    return shift


def get_cmb_shift(fname_template, s, amplitude, angle):
    """
    Computes the effect on EE, EB and BE of scaling the scalar CMB EE spectrum
    by an amplitude, and rotating the polarization by an angle in degrees.
    In the BBCompSep model these spectra may otherwise be constant or zero.
    BB is left out so that its shift can be fully described by the parameters
    in the config file.
    """
    template = np.loadtxt(fname_template)
    angle = np.radians(angle)
    factors = {'cl_ee': amplitude - 1,
               'cl_eb': 0.5 * np.sin(4 * angle),
               'cl_be': 0.5 * np.sin(4 * angle)}
    shift = np.zeros(len(s.data))
    for (cl_typ, _), ind in group_data(s).items():
        if cl_typ not in factors:
            continue
        w = s.get_bandpower_windows(ind)
        mask = w.values > 1
        ell = w.values[mask]
        if ell.max() > template[-1, 0]:
            raise ValueError(f"{fname_template} doesn't reach the maximum "
                             "multipole of the bandpower windows")
        cl_ee = (np.interp(ell, template[:, 0], template[:, 2]) *
                 2 * np.pi / (ell * (ell + 1)))
        shift[ind] = factors[cl_typ] * np.dot(w.weight[mask, :].T, cl_ee)
    return shift


def blind_sacc(s, compsep, key, ranges):
    """
    Adds to the data of a sacc object the difference between the model at
    randomly shifted parameters and at their reference values.
    Neither the shifts nor the difference are ever returned or printed.
    The BBCompSep object must have been prepared with `setup_model`.
    """
    reference = compsep.params.build_params(compsep.params.p0)
    reference.update(CMB_PARAMETERS)
    reference.update({name: r[0] for name, r in ranges.items()})
    shifted = dict(reference)
    for name, (_, lo, hi) in ranges.items():
        shifted[name] = lo + (hi - lo) * random_uniform(key, name)

    shift = get_model_shift(compsep, s, reference, shifted)
    shift += get_cmb_shift(compsep.config['cmb_model']['cmb_templates'][0], s,
                           shifted['cmb_amplitude'], shifted['cmb_angle'])
    if not np.all(np.isfinite(shift)):
        raise ValueError("The model is not finite")
    s.mean = s.mean + shift


def get_blinding_id(key, config, ranges):
    """
    Returns a code identifying the seeds and the model used for blinding.
    It is safe to share, since it reveals nothing about the shifts.
    """
    setup = {k: config.get(k) for k in ['map_sets', 'pol_channels',
                                        'cmb_model', 'fg_model',
                                        'systematics']}
    text = json.dumps([setup, ranges], sort_keys=True, default=str)
    return hmac.new(key, f"id:{text}".encode('utf-8'),
                    hashlib.sha256).hexdigest()[:16]


def get_blinded_fname(fname):
    """
    Adds the suffix _blinded to a file name, before its extension.
    """
    root, ext = os.path.splitext(fname)
    return f"{root}_blinded{ext}"


class BBBlinding(object):
    """
    Blinding stage
    This stage manages the encrypted random seeds used to blind the analysis,
    and uses them to blind power spectra. Each seed belongs to one person, who
    is the only one to know its passphrase. Seeds are never printed, nor
    written to disk unencrypted.
    """
    def __init__(self, args):
        """
        Initialize from the command line arguments.

        Parameters
        ----------
        args : argparse.Namespace
            Command line arguments.
        """
        self.args = args
        self.mode = args.mode

    def ask_new_passphrase(self, fname):
        """
        Prompt twice for a new passphrase, without displaying it.
        """
        passphrase = getpass.getpass(f"New passphrase for {fname}: ")
        if len(passphrase) < MIN_PASSPHRASE:
            raise ValueError("The passphrase must have at least "
                             f"{MIN_PASSPHRASE} characters")
        if getpass.getpass("Repeat passphrase: ") != passphrase:
            raise ValueError("The passphrases do not match")
        return passphrase

    def create(self):
        """
        Generate a random seed and store it, encrypted, in a new file that
        only its owner can read. Existing files are never overwritten.
        """
        fname = self.args.seed_file
        if os.path.lexists(fname):
            raise FileExistsError(f"{fname} already exists")
        passphrase = self.ask_new_passphrase(fname)
        contents = encrypt_seed(secrets.token_bytes(SEED_BYTES), passphrase)

        fd = os.open(fname, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as f:
            f.write(contents)
        print(f"Encrypted seed written to {fname}. "
              "It cannot be recovered if you lose the passphrase.")

    def blind(self):
        """
        Blind the power spectra in the `cells_coadded` file of a BBPower
        config file, and write them to a new file with suffix _blinded.
        """
        import sacc
        from compsep_nopipe import BBCompSep, _yaml_loader
        from param_manager import ParameterManager

        compsep = BBCompSep(self.args)
        config = compsep.config
        if config.get('sim_ids') is not None:
            # Comparing a simulation before and after gives away the shifts
            raise ValueError("Only data can be blinded, not simulations. "
                             "Please set sim_ids to null.")
        opts = _yaml_loader(self.args.config).get('BBBlinding') or {}
        for opt in opts:
            if opt not in ['max_shifts', 'reference']:
                raise KeyError(f"Unknown BBBlinding option {opt}")
        fname_in = compsep.data['cells_coadded']
        fname_out = get_blinded_fname(fname_in)
        if os.path.lexists(fname_out):
            raise FileExistsError(f"{fname_out} already exists")

        s = sacc.Sacc.load_fits(fname_in)
        if 'blinding_id' in s.metadata:
            raise ValueError(f"{fname_in} is already blinded")
        n_data = len(s.data)
        select_polarization(s)
        print(f"Keeping {len(s.data)} of {n_data} data points. "
              "Spectra involving temperature are left out.")
        map_sets = list(config['map_sets'])
        config = get_model_config(config, s)
        params = ParameterManager(config)
        ranges = get_shift_ranges(config, **opts)

        print("Parameters to blind, and range of their shifted values:")
        for name, (ref, lo, hi) in ranges.items():
            print(f"  {name}: [{lo:.4g}, {hi:.4g}], reference {ref:.4g}")
        not_blinded = [name for name in
                       list(dict(params.p_fixed)) + params.p_free_names +
                       list(CMB_PARAMETERS) if name not in ranges]
        print("Parameters NOT blinded:", ", ".join(not_blinded) or "none")

        # Anything wrong with the inputs shows up before asking for passphrases
        compsep.config = free_parameters(config, ranges)
        setup_model(compsep, s, map_sets)
        for p in compsep.pols:
            if not any(2*p in comp['cl']
                       for comp in compsep.fg_model.components.values()):
                print(f"WARNING: the config file has no {2*p} foregrounds, "
                      f"so only the CMB is blinded in {2*p}")

        key = combine_seeds([load_seed(f) for f in self.args.seed_files])
        blind_sacc(s, compsep, key, ranges)
        s.metadata['blinding_id'] = get_blinding_id(key, config, ranges)
        s.save_fits(fname_out, overwrite=False)
        print(f"Blinded data written to {fname_out}")
        print("Blinding ID:", s.metadata['blinding_id'])

    def run(self):
        """
        Execute the selected mode.
        """
        if self.mode == 'create':
            self.create()
        elif self.mode == 'blind':
            self.blind()
        else:
            raise ValueError("Unknown mode")


def main(args):
    """
    Execute the BBBlinding stage with arguments args:
        * mode: string.
          What to do. 'create' generates one new encrypted seed. 'blind'
          blinds the data power spectra of a BBPower run.
        * seed_file: string.
          Path to the encrypted seed file to create.
        * config: string.
          Path to configuration file with input parameters, for 'blind'.
        * seed_files: list of two strings.
          Paths to the encrypted seed files to use, for 'blind'.
    """
    blinding = BBBlinding(args)
    blinding.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="BBPower blinding")
    parser.add_argument(
        "--mode", type=str, required=True, choices=['create', 'blind'],
        help="'create' generates one new encrypted seed. "
             "'blind' blinds the data power spectra of a BBPower run"
    )
    parser.add_argument(
        "--seed_file", type=str,
        help="Path to the encrypted seed file to create (mode 'create')"
    )
    parser.add_argument(
        "--config", type=str,
        help="Path to yaml file with pipeline configuration (mode 'blind')"
    )
    parser.add_argument(
        "--seed_files", type=str, nargs=2, metavar=("SEED1", "SEED2"),
        help="Paths to the two encrypted seed files to use (mode 'blind')"
    )

    args = parser.parse_args()
    if args.mode == 'create' and not args.seed_file:
        parser.error("mode 'create' needs --seed_file")
    if args.mode == 'blind' and not (args.config and args.seed_files):
        parser.error("mode 'blind' needs --config and --seed_files")
    main(args)
