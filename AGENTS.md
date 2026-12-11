# Repository Guidelines

## Project Overview

This repository contains `microhh_processing_chain`, a Python package for
preprocessing, running, and postprocessing MicroHH simulation workflows. The
package uses a `src/` layout and includes notebooks, utility scripts, small
sample datasets, and generated images used for workflow development and
analysis.

## Repository Layout

- `src/microhh_processing_chain/`: importable package code.
- `scripts/`: runnable workflow and postprocessing scripts.
- `scripts/dev/`: development setup helpers and companion package requirements.
- `notebooks/`: exploratory and workflow notebooks. Keep notebook outputs
  stripped unless there is a specific reason to retain them.
- `data/`: small sample NetCDF inputs used by examples and development.
- `images/`: generated or reference figures for documentation and analysis.

## Environment And Dependencies

- Python `>=3.10` is required.
- Install the package in editable mode with `pip install -e .`.
- Development extras are declared in `pyproject.toml` under `dev`.
- Some workflows depend on local companion packages listed in `README.md` and
  `scripts/dev/requirements.txt`: `cscs`, `ddeq`, `LS2D`, `u-cat`, and
  `microhhpy`.
- The MicroHH namelist, grid and binary-to-NetCDF tools (`microhh_tools.py`,
  `cross_to_nc.py`, `convert_3d_to_nc.py`) are adapted from MicroHH's `python/`
  folder and live in this package, so the chain does not depend on a specific
  MicroHH branch. Keep their GPLv3 headers.
- Use `./scripts/dev/setup_repos.sh` only when the active Python environment is
  ready and companion repositories should be cloned or updated next to this
  repository.

## Coding Conventions

- Prefer existing package patterns in `src/microhh_processing_chain/` over new
  abstractions.
- Keep scientific data handling explicit. Use `xarray`, `pandas`,
  `numpy`, and `Path` APIs rather than ad hoc parsing when possible.
- Type annotations are expected for new public functions and methods.
- Preserve the existing import style: standard library imports first, third-party
  imports next, then local package imports.
- Keep comments focused on non-obvious scientific, filesystem, or HPC behavior.
- Avoid committing generated Python caches, local environment files, large
  outputs, or bulky simulation artifacts.
- Write units in square brackets, never parentheses.
  - In rendered text (plot labels, titles, colorbar labels, legends, notebook
    markdown, README and docs), write exponents as superscripts and chemical
    subscripts with `$...$` math, e.g. `wind speed [m s$^{-1}$]`,
    `XCH$_4$ [ppb]`, `CO$_2$ flux [kg h$^{-1}$]`, `$\chi^2$`.
  - In docstrings and code comments, use plain ASCII, e.g. `wind speed [m s-1]`,
    `XCH4 [ppb]`, `chi2`.
- Never use Unicode subscripts, superscripts or symbols (CH₄, CO₂, m⁻², χ², µ, °)
  in code, docstrings, comments, docs or notebooks. Use `$...$` math in rendered
  text and ASCII elsewhere.
- NetCDF/xarray `units` attributes and `ucat` unit arguments stay plain
  CF/udunits strings (`kg m-2`, `ppb`, `m s-1`), with no brackets or `$`.
- When renaming, moving or changing an API, update every caller in the
  repository and remove the old name. Do not leave deprecated aliases,
  re-export shims or backward-compatibility wrappers unless the user asks.

## Tests And Checks

- Write pytest tests in `tests/` for every new feature and bug fix, following
  the existing test patterns. Prefer small synthetic data; anything that needs
  real or external data must skip cleanly when it is absent.
- Run `python -m pytest` before finishing and report failures honestly.
- Pre-commit is part of the tests. Every test run is `python -m pytest`
  followed by `pre-commit run --all-files`, and a change is not done until
  every hook in `.pre-commit-config.yaml` passes with no errors or warnings.
  Auto-fixing hooks modify files, so re-run until the run is clean.
- Fix every pre-commit error and warning at its root cause. Never ignore,
  skip or silence one: no `# noqa`, `# type: ignore`, `# pyright: ignore`,
  `# codespell:ignore`, new `.codespellignore` entries, new excludes, ignore
  rules or lowered severities in the config, and no `SKIP=` or `--no-verify`.
  If a finding seems wrong, ask the user instead of suppressing it.

## Notebooks And Data

- Treat notebooks as development artifacts unless the user asks for notebook
  changes explicitly.
- If editing notebooks, strip outputs before finishing. The pre-commit
  configuration runs `nbstripout`.
- Do not add large NetCDF or simulation output files without an explicit request.
  The pre-commit hook rejects added files larger than 6000 KB.

## MicroHH And HPC Workflow Notes

- Be careful with path handling for scratch directories, case directories,
  executables, and NetCDF outputs. Prefer `pathlib.Path`.
- Do not run remote jobs, submit scheduler scripts, transfer data, or invoke SSH
  commands unless the user explicitly asks for that action.
- For MicroHH configuration details, verify parameter names and expected NetCDF
  variables against the relevant MicroHH source or documentation before changing
  behavior.
