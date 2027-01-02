#!/bin/bash -l

#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH -C cpu  # for NERSC
#SBATCH -q regular  # for
#SBATCH --cpus-per-task=3
#SBATCH --time=08:00:00
#SBATCH --job-name=per-bandpower
#SBATCH --exclusive
#SBATCH --mail-user=YOUR USER EMAIL
#SBATCH --mail-type=ALL

set -e

## Software environment
module load soconda
export PYTHONPATH="${PYTHONPATH}:/global/homes/k/kwolz/bbdev/BBPower"  # YOUR LOCAL BBPower INSTALL PATH

basedir=/global/homes/k/kwolz/bbdev/  ## YOUR RUNNING DIRECTORY
bbpower_dir=/global/homes/k/kwolz/bbdev/BBPower/  ## PATH TO YOUR LOCAL BBPOWER
cd $bbpower_dir

config_perell=${bbpower_dir}/examples/config_nopipe_forecast_per_bandpower.yml
config=${bbpower_dir}/examples/config_nopipe_forecast.yml
outdir=/pscratch/sd/k/kwolz/BBPower/per_bandpower_tests/no_cv  ## YOUR OUTPUT DIRECTORY

# Generate mock power spectra as sacc file
python -u examples/generate_SO_spectra.py $outdir --so_forecast

# Run nominal likelihood
srun -n 1 -c 112 --cpu_bind=cores \
python -u ${bbpower_dir}/bbpower/compsep_nopipe.py --config $config

# Run per-bandpower likelihood
srun -n 32 -c 3 --cpu_bind=cores \
python -u ${bbpower_dir}/bbpower/compsep_nopipe.py --config $config_perell

# Plot per-bandpower results
python -u ${bbpower_dir}/bbpower/plotter_per_bandpower_model.py --config $config
