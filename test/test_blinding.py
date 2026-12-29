"""
Tests of the blinding module, using small made-up spectra. Run with
    python -m pytest test/test_blinding.py
"""
import argparse
import os
import stat
import sys

import numpy as np
import pytest
import sacc
import yaml

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(BASE, 'bbpower'))

import blinding  # noqa
from compsep_nopipe import BBCompSep  # noqa

SEEDS = {'alice.seed': (b'a' * 32, 'alice passphrase'),
         'bob.seed': (b'b' * 32, 'bob passphrase')}


def make_config(dirname, pols):
    def cl_parameters(comp, amp, alpha):
        return {pp: {f'amp_{comp}_{pp}': ['amp', 'tophat', [0., amp, 'inf']],
                     f'alpha_{comp}_{pp}': ['alpha', 'tophat',
                                            [-2., alpha, 1.]],
                     f'l0_{comp}_{pp}': ['ell0', 'fixed', [80.]]}
                for pp in ['EE', 'BB']}

    templates = [os.path.join(BASE, 'examples', 'data', f)
                 for f in ['camb_lens_nobb.dat', 'camb_lens_r1.dat']]
    fname = os.path.join(dirname, 'cells.fits')
    config = {
        'global': {
            'sim_ids': None,
            'data': {'cells_coadded': fname, 'cells_coadded_cov': fname},
            'map_sets': {'map2': {'beam_file': None},
                         'map3': {'beam_file': None}}},
        'BBCompSep': {
            'likelihood_type': 'chi2',
            'pol_channels': pols, 'l_min': 60, 'l_max': 200,
            'cmb_model': {
                'cmb_templates': templates,
                'params': {'r_tensor': ['r_tensor', 'fixed', [0.]],
                           'A_lens': ['A_lens', 'Gaussian', [1., 1.]]}},
            'fg_model': {
                'component_1': {
                    'name': 'Dust', 'sed': 'Dust',
                    'cl': {'EE': 'ClPowerLaw', 'BB': 'ClPowerLaw'},
                    'sed_parameters': {
                        'beta_d': ['beta_d', 'Gaussian', [1.5, 0.2]],
                        'temp_d': ['temp', 'fixed', [20.]],
                        'nu0_d': ['nu0', 'fixed', [353.]]},
                    'cl_parameters': cl_parameters('d', 5., -0.2),
                    'cross': {'eps_ds': ['component_2', 'tophat',
                                         [-1., 0., 1.]]}},
                'component_2': {
                    'name': 'Synchrotron', 'sed': 'Synchrotron',
                    'cl': {'EE': 'ClPowerLaw', 'BB': 'ClPowerLaw'},
                    'sed_parameters': {
                        'beta_s': ['beta_pl', 'Gaussian', [-3., 0.3]],
                        'nu0_s': ['nu0', 'fixed', [23.]]},
                    'cl_parameters': cl_parameters('s', 2., -0.4)}}},
        'BBBlinding': None}
    if len(pols) == 2:
        # Makes EB and BE different from each other
        config['BBCompSep']['systematics'] = {'bandpasses': {'bandpass_1': {
            'parameters': {'angle_1': ['angle', 'Gaussian', [1., 2.]]}}}}
    return config


def make_sacc(fname):
    """Random data, for one map more than those in the config file"""
    s = sacc.Sacc()
    names = ['map1', 'map2', 'map3']
    for name, nu0 in zip(names, [90., 150., 220.]):
        nu = np.linspace(0.9 * nu0, 1.1 * nu0, 5)
        s.add_tracer('NuMap', name, quantity='cmb_polarization', spin=2,
                     nu=nu, bandpass=np.ones(5), ell=np.arange(300),
                     beam=np.ones(300), nu_unit='GHz', map_unit='uK_CMB')
    ells = np.arange(2, 302)
    weight = np.zeros([300, 10])
    for i in range(10):
        weight[30*i:30*(i+1), i] = 1./30
    window = sacc.BandpowerWindow(ells, weight)
    ell_b = ells @ weight
    rng = np.random.default_rng(0)
    for i1, n1 in enumerate(names):
        for n2 in names[i1:]:
            for pp in ['00', '0e', '0b', 'e0', 'ee', 'eb',
                       'b0', 'be', 'bb']:
                s.add_ell_cl(f'cl_{pp}', n1, n2, ell_b, rng.normal(size=10),
                             window=window)
    s.add_covariance(np.diag(rng.uniform(1, 2, size=len(s.data))))
    s.save_fits(fname)


class Setup:
    def __init__(self, dirname, monkeypatch, pols=('B',)):
        self.config = make_config(str(dirname), list(pols))
        self.data = self.config['global']['data']['cells_coadded']
        self.blinded = str(dirname / 'cells_blinded.fits')
        self.dirname = dirname
        make_sacc(self.data)
        passphrases = {}
        for name, (seed, passphrase) in SEEDS.items():
            fname = dirname / name
            fname.write_bytes(blinding.encrypt_seed(seed, passphrase))
            passphrases[f"Passphrase for {fname}: "] = passphrase
        monkeypatch.setattr(blinding.getpass, 'getpass',
                            lambda prompt: passphrases[prompt])

    def args(self, seeds=tuple(SEEDS)):
        fname = self.dirname / 'config.yml'
        fname.write_text(yaml.safe_dump(self.config))
        return argparse.Namespace(
            mode='blind', config=str(fname), seed_file=None,
            seed_files=[str(self.dirname / s) for s in seeds])

    def compsep(self, fname):
        """What BBCompSep makes of a file"""
        data = self.config['global']['data']
        data['cells_coadded'] = data['cells_coadded_cov'] = fname
        c = BBCompSep(self.args())
        c.sim_id = None
        c.output_dir = str(self.dirname)
        c.setup_compsep()
        data['cells_coadded'] = data['cells_coadded_cov'] = self.data
        return c


def get_binned_ee():
    """Scalar CMB EE spectrum in the bandpowers of `make_sacc`"""
    fname = os.path.join(BASE, 'examples', 'data', 'camb_lens_nobb.dat')
    template = np.loadtxt(fname)[1:301]
    ell = template[:, 0]
    assert ell[0] == 2 and ell[-1] == 301
    return (template[:, 2] * 2 * np.pi / ell / (ell + 1)
            ).reshape([10, 30]).mean(axis=1)


@pytest.mark.parametrize('pols', [['B'], ['E', 'B']])
def test_blinded_file_in_compsep(tmp_path, monkeypatch, pols):
    setup = Setup(tmp_path, monkeypatch, pols)
    blinding.main(setup.args())
    before, after = setup.compsep(setup.data), setup.compsep(setup.blinded)

    # Work out the shifts independently. The model hard-codes the dust
    # temperature if it's fixed, so it must be free here.
    sed = setup.config['BBCompSep']['fg_model']['component_1']
    sed['sed_parameters']['temp_d'] = ['temp', 'Gaussian', [20., 1.]]
    c = setup.compsep(setup.data)
    key = blinding.combine_seeds([v[0] for v in SEEDS.values()])
    config = make_config(str(tmp_path), pols)['BBCompSep']
    config['pol_channels'] = ['E', 'B']
    ranges = blinding.get_shift_ranges(config)
    assert set(c.params.p_free_names) | {'r_tensor'} <= set(ranges)
    reference = c.params.build_params(c.params.p0)
    shifted = dict(reference)
    for name, (ref, lo, hi) in ranges.items():
        assert ref == reference.get(name, ref)
        shifted[name] = lo + (hi-lo) * blinding.random_uniform(key, name)
    delta = c.model(shifted) - c.model(reference)

    if len(pols) == 2:
        # Additional CMB shifts. The scale cuts keep bandpowers 2 to 6.
        cl_ee = get_binned_ee()[2:7, None, None]
        angle = np.radians(shifted['cmb_angle'])
        is_b = np.array([False, True, False, True])
        is_ee = ~is_b[:, None] & ~is_b[None, :]
        is_eb = is_b[:, None] != is_b[None, :]
        delta += (shifted['cmb_amplitude'] - 1) * cl_ee * is_ee
        delta += 0.5 * np.sin(4 * angle) * cl_ee * is_eb

    scale = np.abs(delta).max()
    assert scale > 0
    np.testing.assert_allclose(after.bbdata - before.bbdata, delta,
                               rtol=0, atol=1e-6*scale)
    np.testing.assert_array_equal(after.bbcovar, before.bbcovar)


def test_blinded_file_contents(tmp_path, monkeypatch, capsys):
    setup = Setup(tmp_path, monkeypatch)
    original = open(setup.data, 'rb').read()
    blinding.main(setup.args())
    assert open(setup.data, 'rb').read() == original

    s0 = sacc.Sacc.load_fits(setup.data)
    s1 = sacc.Sacc.load_fits(setup.blinded)
    # All polarization data are there and blinded, including other maps
    assert list(s1.tracers) == ['map1', 'map2', 'map3']
    keep = np.array(['0' not in d.data_type for d in s0.data])
    assert np.sum(keep) == 6 * 4 * 10
    s0.keep_indices(keep)
    assert ([(d.data_type, d.tracers, d['ell']) for d in s1.data] ==
            [(d.data_type, d.tracers, d['ell']) for d in s0.data])
    assert np.all(s1.mean != s0.mean)
    np.testing.assert_array_equal(s1.covariance.covmat, s0.covariance.covmat)
    assert s1.metadata['blinding_id'] in capsys.readouterr().out

    # Blinding again would overwrite the file, or blind it twice
    with pytest.raises(FileExistsError):
        blinding.main(setup.args())
    setup.config['global']['data']['cells_coadded'] = setup.blinded
    with pytest.raises(ValueError, match="already blinded"):
        blinding.main(setup.args())


def test_seed_order_does_not_matter(tmp_path, monkeypatch):
    setup = Setup(tmp_path, monkeypatch)
    means = []
    for seeds in [('alice.seed', 'bob.seed'), ('bob.seed', 'alice.seed')]:
        blinding.main(setup.args(seeds))
        s = sacc.Sacc.load_fits(setup.blinded)
        means.append((s.metadata['blinding_id'], list(s.mean)))
        os.remove(setup.blinded)
    assert means[0] == means[1]
    with pytest.raises(ValueError, match="different"):
        blinding.main(setup.args(('bob.seed', 'bob.seed')))
    assert not os.path.exists(setup.blinded)


def test_refuses(tmp_path, monkeypatch):
    setup = Setup(tmp_path, monkeypatch)
    setup.config['global']['sim_ids'] = '0,10'
    with pytest.raises(ValueError, match="simulations"):
        blinding.main(setup.args())
    setup.config['global']['sim_ids'] = None
    params = setup.config['BBCompSep']['cmb_model']['params']
    params['birefringence'] = ['birefringence', 'fixed', [0.]]
    with pytest.raises(ValueError, match="fixed to zero"):
        blinding.main(setup.args())
    setup.config['BBBlinding'] = {'max_shift': {}}
    with pytest.raises(KeyError):
        blinding.main(setup.args())
    assert not os.path.exists(setup.blinded)


def test_shift_ranges(tmp_path):
    config = make_config(str(tmp_path), ['B'])['BBCompSep']
    r = blinding.get_shift_ranges(config)
    assert r['r_tensor'] == pytest.approx((0., -0.1, 0.1))
    assert r['temp_d'] == pytest.approx((20., 18., 22.))
    assert r['cmb_amplitude'] == pytest.approx((1., 0.9, 1.1))
    assert r['cmb_angle'] == pytest.approx((0., -1., 1.))
    assert not [name for name in r if name.startswith(('nu0', 'l0'))]
    assert r['A_lens'] == pytest.approx((1., 0.5, 1.5))
    assert r['amp_d_BB'] == pytest.approx((5., 2.5, 7.5))
    assert r['alpha_d_BB'] == pytest.approx((-0.2, -1.1, 0.4))

    r = blinding.get_shift_ranges(
        config, max_shifts={'amp_d_BB': 6., 'A_lens': 0., 'temp_d': 0.},
        reference={'amp_d_BB': 3.})
    assert r['amp_d_BB'] == pytest.approx((3., 0., 9.))
    assert 'A_lens' not in r and 'temp_d' not in r
    with pytest.raises(KeyError):
        blinding.get_shift_ranges(config, max_shifts={'nu0_d': 1.})
    with pytest.raises(KeyError):
        blinding.get_shift_ranges(config, max_shifts={'typo': 1.})
    with pytest.raises(KeyError):
        blinding.get_shift_ranges(config, reference={'r_tensor': 1.})
    with pytest.raises(ValueError):
        blinding.get_shift_ranges(config, reference={'amp_d_BB': -1.})


def test_seed_files(tmp_path, monkeypatch):
    fname = tmp_path / 'new.seed'
    args = argparse.Namespace(mode='create', seed_file=str(fname))

    def answer(*replies):
        it = iter(replies)
        monkeypatch.setattr(blinding.getpass, 'getpass', lambda _: next(it))

    answer('too short')
    with pytest.raises(ValueError):
        blinding.main(args)
    answer('a good passphrase', 'a different one')
    with pytest.raises(ValueError):
        blinding.main(args)
    assert not fname.exists()

    answer('a good passphrase', 'a good passphrase')
    blinding.main(args)
    assert stat.S_IMODE(fname.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        blinding.main(args)
    answer('a good passphrase')
    assert len(blinding.load_seed(fname)) == 32

    answer('a wrong passphrase')
    with pytest.raises(ValueError, match="Could not decrypt"):
        blinding.load_seed(fname)
    contents = bytearray(fname.read_bytes())
    contents[-1] ^= 1
    fname.write_bytes(contents)
    answer('a good passphrase')
    with pytest.raises(ValueError, match="Could not decrypt"):
        blinding.load_seed(fname)
    fname.write_bytes(b'something else')
    with pytest.raises(ValueError, match="not a seed file"):
        blinding.load_seed(fname)
