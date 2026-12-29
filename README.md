BBPower - the C_ell-based pipeline for BB
-----------------------------------------

This repo hosts a pipeline that carries out a maps-to-params analysis of multi-frequency polarization data to constrain primordial B-modes using a power-spectrum-based component separation scheme. The pipeline is built following the BBPipe framework. [BBPipe](https://github.com/simonsobs/BBPipe) is a pipeline constructor used to connect different pipeline stages in terms of their outputs and required inputs, and it's one of BBPower's dependencies.

### Dependencies
You should install the following non-standard python packages in order to use BBPower:
- [BBPipe](https://github.com/simonsobs/BBPipe)
- [sacc](https://pypi.org/project/sacc/)
- [fgbuster](https://github.com/fgbuster)
- [emcee](https://pypi.org/project/emcee/)
- [cryptography](https://pypi.org/project/cryptography/) (only for blinding)

### Using the code
First of all, have a look at the BBPipe documentation to get a broad idea of how the pipeline structure works. Then, have a look at one of the test suites in the `test` directory. For instance, a quick pipeline that takes calculated power spectra, runs an MCMC on them and creates a bunch of plots, is contained in the following files:
- [test/test_sampling.yml](test/test_sampling.yml) describes the raw inputs of the pipeline (in this case, multi-frequency power spectra) and its stages (in this case, two stages, a likelihood sampling stage and a plotting stage).
- [test/test_config_sampling.yml](test/test_config_sampling.yml) describes the configuration options for the different stages. This includes, for instance, the cosmological and foreground model, parameter priors, sampler options etc. All the possible options are thoroughly described there.
- [test/run_sampling_test.sh](test/run_sampling_test.sh) contains the commands that would be needed to run this pipeline. The commands of the form `python -m bbpower ...` are output by `BBPipe` if you just run `bbpipe ./test/test_sampling.yml --dry-run`.

### Blinding
`bbpower/blinding.py` manages the encrypted random seeds used to blind the analysis. To create one, run
```bash
python bbpower/blinding.py --mode create --seed_file my_name.seed
```
and choose a passphrase when prompted. The seed is never displayed, and it cannot be recovered if you lose the file or its passphrase.

To blind the data of a BBPower run, two people need to create a seed each. Then run
```bash
python bbpower/blinding.py --mode blind --config config.yml --seed_files alice.seed bob.seed
```
and type both passphrases. This reads the `cells_coadded` file in the config file, and writes a copy of it with the suffix `_blinded`. To each bandpower it adds the difference between the model at randomly shifted parameters and the model at their reference values. The model (CMB, foregrounds, systematics) is the one described in the `BBCompSep` section. Then set both `cells_coadded` and `cells_coadded_cov` to the blinded file to run the analysis.

The reference values are the initial values in the config file, unless you give others (e.g. Planck 2018 best fits). They should never come from a fit to the data being blinded. All parameters are shifted, both free and fixed, except for reference frequencies and scales (`nu0`, `ell0`). By default, the maximum shifts are half a sigma (Gaussian priors), halfway to the edges of the prior (tophat priors), or 10% of the value (fixed parameters, except for `r_tensor`, which uses 0.1). Parameters fixed to zero, other than `r_tensor`, must be listed in `max_shifts`. This section of the config file is otherwise optional:
```yaml
BBBlinding:
    # Maximum shift to either side. Use 0 to leave a parameter unblinded.
    max_shifts:
        r_tensor: 0.1
    # Reference values of free parameters, if different from the initial ones.
    reference:
        beta_d: 1.53
```
Some things to keep in mind:
- The blinded file contains the EE, EB, BE and BB spectra of all maps, including those not used in the config file. Spectra involving temperature are left out. All multipoles are blinded, regardless of `l_min` and `l_max`.
- EE, EB and BE get an additional shift, from two parameters that aren't in the config file: `cmb_amplitude` scales the scalar CMB EE spectrum by up to 10%, and `cmb_angle` rotates the CMB polarization by up to 1 degree. Both can be changed in `max_shifts`. BB is only shifted by the parameters in the config file.
- If the config file has no EE foregrounds, only the CMB is blinded in EE, so information about the foregrounds can still be extracted from it.
- Subtracting the original file from the blinded one reveals the shifts, so nobody should do that, or look at results from the original file.
- If a parameter is shifted by the blinding but fixed in the fit, the fit can't follow its shift. Other parameters will absorb part of it, and the chi-squared of the blinded data can be poor for that reason alone.
- Keep the seeds and the config file used for blinding. Both are needed to unblind.

### Credits and questions
Get in touch with Max Abitbol (mabitbol), David Alonso (damonge) or anyone else in the SO BB AWG if you have questions or queries about the code.

