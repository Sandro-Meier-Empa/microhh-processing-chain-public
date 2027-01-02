<img src="docs/logo.png" alt="MicroHH Processing Chain logo" width="140">

# MicroHH Processing Chain

`microhh_processing_chain` contains preprocessing, postprocessing, and utility code for MicroHH simulation workflows. The model can be found [here](https://github.com/microhh/microhh) and the model documentation [here](https://microhh.readthedocs.io/en/latest/).

## Installation

Install the package itself with:

```bash
pip install -e .
```

This repository also relies on several local companion packages such as

- [`cscs`](https://gitlab.empa.ch/abt503/general-tools/cscs)
- [`ddeq`](https://gitlab.com/empa503/remote-sensing/ddeq)
- [`LS2D`](https://github.com/LS2D/LS2D), branch `develop_arco`, which adds ERA5 from Google ARCO
- [`u-cat`](https://gitlab.com/empa503/general-tools/u-cat)
- [`microhhpy`](https://github.com/microhh/microhhpy)

MicroHH itself is not installed by this package. Use any MicroHH branch to run the model. The tools for reading namelists and converting binary output to NetCDF are included in `microhh_processing_chain` (adapted from MicroHH's `python/` folder).

The repositories can be cloned with the `setup_repos.sh` script in `scripts/dev/`. This script will clone the repositories into the same parent directory as `microhh-processing-chain` and update them if they already exist. Then it installs the packages from the correct branch in editable mode. You can run the script with:
```bash
./scripts/dev/setup_repos.sh
```

**Note**: Make sure that your python environment is activated before running the script.

## Converting the output to NetCDF

`submit_output_conversion()` submits a Slurm job that converts the binary 3D fields
and cross-sections of one or more cases as soon as the simulation has succeeded:

```python
from microhh_processing_chain.postprocessing import submit_output_conversion

preprocessing.start_simulation()
submit_output_conversion(case, alps_setup=cpu_setup, after=preprocessing.slurm_job)
```

Both jobs must run on the same cluster. By default, all variables and times of the
`.ini` file are converted. After a restart, `restart=True` adds the new times to the
existing NetCDF files. The conversion of one case can also be run directly:

```bash
python -m microhh_processing_chain.convert_output --directory <case directory>
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development notes, including how to
set up and troubleshoot pre-commit hooks.
