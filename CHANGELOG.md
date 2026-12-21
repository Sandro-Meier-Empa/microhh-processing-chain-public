# Changelog

## 2026-12-21

### Fixed

- `PreProcessing.validate()` checks that the `sourcelist` of 3D sources has
  no `te` or `qe`. Before, the check ran for Gaussian sources only.

### Changed

- Merged with `main`, whose 2026-12-16 change also overwrites `[master]
  wallclocklimit` with the Slurm run time. `PreProcessing.validate()` and
  `create_multi_run_script()` set it for every Slurm run time, also below
  2 h, instead of removing it. A warning is logged when it is longer than the
  Slurm run time or not longer than the 10 minute reserve of MicroHH.
  `PreProcessing.set_wallclock_limit()` and the `wallclock_limit` argument of
  `create_multi_run_script()` override the Slurm run time. The INI file is
  only rewritten when the value changes.
- The `srun` steps of `create_multi_run_script()` run with `--cpu-bind=none`,
  as those of `create_run_4x_script()` did on this branch.

## 2026-12-17

### Added

- `binary_output.convert_3d_fields()` takes `least_significant_digit`. The
  values are rounded to this number of decimals before they are compressed,
  which makes the NetCDF files of turbulent fields about 2 to 3 times smaller.
  With 3 the largest error is 4.9e-4. The default `None` keeps all digits.

### Changed

- `preprocessing.create_run_4x_script()` is renamed to
  `preprocessing.create_multi_run_script()` and runs any number of cases up to
  `nodes * gpus_per_node` of the Alps setup in a single Slurm job, one case per
  GPU, e.g. 20 cases on 5 nodes with 4 GPUs. The whole job counts as one job
  towards the Slurm job limit. Before, it ran exactly 4 cases on one node.
  - Each `srun` step is pinned to its node with `--nodelist`, so Slurm cannot
    stack steps on one node and leave others idle.
  - The phases of each case run one after another, independently of the other
    cases. A failed phase skips the remaining phases of that case only, and
    the job exits with a non-zero status if any case failed.
  - Fewer cases than allocated GPUs log a warning; more cases raise a
    `ValueError`.
- `WindProcessing.create_2d_wind()` saves only `u` and `v` in `wind_2D.nc`, as
  compressed float32, which makes the file about 5 times smaller. `speed` and
  `direction` are derived from `u` and `v` when an existing file is loaded, so
  the returned dataset is the same as before. Files that still contain `speed`
  and `direction` are read unchanged.

## 2026-12-16

### Added

- `PreProcessing.set_wallclock_limit()` overrides the `[master]
  wallclocklimit` that `validate()` writes; `create_run_4x_script()` takes
  `wallclock_limit` for the same purpose.
- With `jobreport_path`, the script of a single case (`create_run_script()`)
  prints the job report into the job output after the run.

### Changed

- `PreProcessing.validate()` and `preprocessing.create_run_4x_script()` always
  set `[master] wallclocklimit` to the Slurm run time of the Alps setup. Before,
  an existing value was kept, so the limit of a short test run stopped a longer
  run of the same case early. A value set by hand is overwritten as well. For
  Slurm run times shorter than 2 h the setting is removed and a warning is
  logged.

## 2026-12-15

### Added

- `postprocessing.submit_output_conversion()` writes and submits one Slurm job
  that converts the binary output of one or more cases to NetCDF, one process
  per case. Pass the simulation job as `after` to start it when the simulation
  has finished (`dependency_type="afterok"` by default; Slurm cancels the job
  if the simulation fails). By default, every time of every 3D dump
  (`[dump] dumplist`) and cross-section (`[cross] crosslist`) is converted;
  `vars_3d`, `vars_2d`, `start_time`, `end_time`, `sample_time_3d` and
  `sample_time_2d` select less. With `restart=True`, the new times are
  appended to the existing NetCDF files, which `existing_output` can point to
  for a restart in a new case directory. It needs the job dependencies of
  `cscs` from 2026-12-15, which also reject a simulation job on another
  cluster.
- `python -m microhh_processing_chain.convert_output` converts the output of
  one case from the command line. It exits with status 1 if a file could not
  be written.
- `convert_3d_fields()`, `convert_cross_sections()`,
  `PostProcessing.create_3d_output()` and `create_2d_output()` take
  `append`, which adds the times later than the last time of an existing
  NetCDF file to that file, and `output_directory`. An existing file whose
  variable, coordinates or cross-section indices differ is not changed and
  is reported as failed.

### Changed

- The conversion functions above return the NetCDF files that could not be
  written instead of `None`. A 3D variable without any dump file no longer
  leaves an empty NetCDF file, and is reported as failed. A cross-section mode
  without files of a variable is only reported if the variable has no
  cross-sections in any mode, since `xy` is added for vertically integrated
  variables only.
- `variables` of `PostProcessing.create_3d_output()` and `create_2d_output()`
  defaults to `[dump] dumplist` and `[cross] crosslist`.
- Without `variables`, `convert_3d_fields()` and `convert_cross_sections()`
  convert nothing if `[dump] swdump` or `[cross] swcross` is off, as MicroHH
  then writes no output. Before, they tried the lists anyway.
- Surface cross-sections are recognised from a file at any time, not only at
  the start time, so a restart in a new directory converts them as well.
- A time is written to the NetCDF file after its data (for cross-sections,
  after all its indices). A time whose read failed stays masked, and an
  append writes it again instead of skipping it.
- A cross-section file without any time in the selected window is removed
  and reported as failed, like a 3D variable without dumps.

### Fixed

- `swdump`, `swcross` and `swdoubledump` written as `true` count as on, as in
  MicroHH. Before, only `1` did.
- With `swdoubledump`, the extra dump one time step before a regular dump is
  found when its time is a whole number in units of `iotimeprec`. Before,
  `round()` rounded such a time down by one unit half of the time, and the
  dump was skipped.
- A job script for a single case on a GPU node gives MicroHH the CPU cores of
  its GPU: `srun` is called with `--cpus-per-task`. Before, Slurm bound the
  model to one core, on which the statistics took 10 to 28 s per sample instead
  of about 1 s and a time step up to 1.8 times as long (600 x 600 x 256 points).
  This affects `PreProcessing.create_run_script()` and `create_run_4x_script()`
  with one case.
  - The number of cores is `cpus_per_task` of the Slurm setup if it is set,
    otherwise `AlpsSetup.cpus_per_gpu`. The scripts for two to four cases take
    it from there as well, instead of a fixed 72. This needs the `cscs` package
    of 2026-12-15 or later.
  - A setup without GPUs and without `cpus_per_task` gets the same script as
    before.
- `PostProcessing.calculate_mass_budget()` works for restarted runs: the budget
  runs from `[time] starttime` and the prescribed mass is the mass emitted since
  then. Before, it read tracer files from time 0 and counted emissions from
  time 0, so a release leg failed. The netCDF reader selects times by value.

## 2026-12-14

### Added

- `PreProcessing.validate()` checks the `.ini` file against the MicroHH version
  of the executable. The version is the `git describe` string MicroHH compiles
  into the executable, and the supported items are read from the MicroHH
  source code at that commit, whatever branch is checked out.
  - Items and groups that version does not read, values other than `0`, `1`,
    `true` or `false` for true/false switches, and unsupported values of string
    switches such as `swsource=3d` on an older build raise a `ValueError`
    listing all of them.
  - They only log a warning when the source code cannot be matched exactly:
    for an executable built with uncommitted changes (`-dirty`), or when its
    commit is not in the repository.
  - The source tree is found from the executable path (for example
    `microhh/build/microhh`). Set the new `microhh_source_path` argument of
    `PreProcessing` for an executable stored elsewhere. Without a source tree
    the check is skipped with a warning.
  - The new `compatibility` module holds the parts:
    `read_executable_version()`, `find_source_directory()`,
    `read_ini_schema()` and `find_ini_problems()`.

## 2026-12-11

### Added

- `emissions.create_3d_emission()` and `PreProcessing.create_3d_emission()`
  write the emission input of MicroHH's `[source] swsource=3d` for point
  sources of passive tracers, as Gaussian blobs or single grid cells, built
  with `microhhpy.chem.Emission_input`. Each source emits exactly its
  strength, as the fields are normalised with the base-state density MicroHH
  computes from the case's own initial profiles (`emissions.reference_density()`).
  - Time-dependent strengths, for example from
    `sources.create_strength_profiles(..., to_unit="kg/s")`, are written at the
    multiples of `[source] loadtime` that MicroHH reads. A warning is logged
    when MicroHH's interpolation between them changes the emitted mass by
    more than 1%.
  - Load times with identical strengths are hard links to one file, so an
    on/off release needs only a few files on disk.
  - The `PreProcessing` method writes the configured binary precision and
    switches the `[source]` group of the `.ini` file to `swsource=3d`.
- Source positions, extents and strengths of a 3D source case are written to
  `{case.name}_source_3d.nc`. `sources.source_parameters()` returns them for
  both Gaussian and 3D sources, so `PostProcessing.create_sources_dataset()`,
  `calculate_mass_budget()`, `sources.get_source_strength()` and
  `export.export_plume_column()` work for 3D source cases too.

### Changed

- The package no longer depends on `microhh_py` from a MicroHH checkout, so it
  works with any MicroHH branch. The parts it used now live in two modules:
  - `namelist.Namelist` (was `microhh_tools.Read_namelist`) reads, edits and
    writes `.ini` files. A missing group raises `KeyError` instead of
    `RuntimeError`.
  - `binary_output` holds `Grid` (was `Read_grid`), `BinaryReader` (was
    `Read_binary`) and `get_cross_indices`, plus
    `convert_3d_fields()` and `convert_cross_sections()`, which replace the
    `run_conversion()` functions of `3d_to_nc.py` and `cross_to_nc.py`. They
    take `directory` and `ini_file` first, use `start_time`, `end_time` and
    `sample_time`, accept a `Precision`, never change the working directory
    of the Python process, and log progress instead of printing it.

  `scripts/dev/setup_repos.sh` no longer clones MicroHH.
- The licence changes from LGPLv3 to GPLv3, because the MicroHH code now
  included in the package is GPLv3.

- `PostProcessing.archive_case_on_store()` and `move_pattern_to_store()`
  compare every copy on store byte by byte with its original on scratch, and
  every file inside a copied folder. A copy that does not match raises
  `OSError`. Archiving now reads each file twice, so large NetCDF outputs take
  longer to archive.

### Fixed

- `PostProcessing.create_3d_output(nprocs=...)` now uses at most `nprocs`
  worker processes. Before, it started one process per variable regardless.
- `PostProcessing.calculate_mass_budget(read_method="binary")` reads the grid
  file from the case directory. Before, it only worked when the working
  directory happened to be the case directory, for example after a
  conversion had changed it.
- With `overwrite=False`, a file or folder already on store that differs from
  scratch raises `FileExistsError` naming the differing paths. Before, it was
  skipped silently, so a stale or partly copied archive was kept. A store copy
  that matches is still skipped.
- `wind.calculate_u_star()` works again with NumPy 2.4. Before, it always
  raised `TypeError`, because `fsolve` passes the friction velocity as a
  one-element array. `calculate_monin_obukhov_length()` returns infinity for
  zero heat flux (neutral conditions) instead of dividing by zero.
- `PreProcessing` checks for the emission files that MicroHH reads for
  `[source] swsource=3d`: `me` and `te` with `swheat`, `me` and `qe` with
  `swmoisture`. Before, `swheat` required `te` and `qe`.
- The tutorial's `compare_ini` example and its "Georeference output" cell run
  again. The latter defined no `lat`, `lon` or start date.

## 2026-12-03

### Added

- `PreProcessing.stage_required_files(..., link_restart_files=True)` and
  `PreProcessing.stage_restart_files(..., link=True)` symbolically link the
  restart files of the parent case instead of copying them, which saves the
  copy of the full 3D fields. The links are absolute and point at the resolved
  files. MicroHH never saves at the first iteration and creates its output
  files exclusively, so a run cannot write through a link into the parent.

### Changed

- **Breaking:** `PreProcessing.copy_required_files()` is renamed to
  `stage_required_files()` and `copy_restart_files()` to
  `stage_restart_files()`, because they can now link instead of copy.
- Restart staging takes only the restart fields `<field>.<time>` and the base
  files (`grid`, `fftwplan`, `thermo_basestate`, `rhoref`). Cross-sections at
  the restart time (`u.xy.00010.<time>`) are no longer copied.

### Fixed

- Restart staging keeps a dangling symbolic link in the case directory. Before,
  the copy followed it and wrote the file at the link's target.

## 2026-12-01

### Fixed

- `export_plume_column()` and `sources.get_source_strength()` read
  `[source] swvmr`, `swtimedep_strength` and `swtimedep_location` as booleans
  when the `.ini` file spells them as text. A plume-library `.ini` with
  `swvmr=False,False,...` stopped the export with `float('False')`, and the
  source strengths were read as kmol s-1 because a non-empty string is truthy.
  `PostProcessing` labels mixing ratios with the same parsing.
- `export_plume_column()` reads the mean wind from the statistics files of
  every leg of a restarted run. A restart rewrites `[time] starttime`, so only
  the last leg was found and earlier snapshots had no wind.

### Added

- `Case.config_bool_list()` returns a boolean `.ini` value or list as a list
  of booleans.
- `io.statistics_file_paths()` lists the statistics files of every leg, and
  `io.open_statistics_profiles()` opens one statistics group across them.

### Changed

- **Breaking:** `Case._config_bool()` is now the public `Case.config_bool()`.
  It raises `ValueError` for a text value that is no boolean spelling instead
  of reading it as `False`.

## 2026-11-23

### Added

- `preprocessing.write_zero_restart_fields()` writes zero-valued restart files
  (`<name>.<time>` and `<name>_gradbot.<time>`) for scalars that a restart lacks,
  e.g. passive tracers left out of a spin-up. MicroHH stops with "Error loading
  fields" when a scalar of `[fields] slist` has no restart file. The files are
  sparse, take the precision of the restart field `u.<time>`, and existing files
  (including symbolic links into another case) are never overwritten.

## 2026-11-17

### Changed

- TUV photolysis rates are computed by the new `case_input.calc_tuv_photolysis()`
  instead of `microhhpy.chem.calc_tuv_photolysis()`. Results are identical, but
  each call runs in its own temporary directory, so parallel runs and stale
  `microh.txt` files from earlier runs can no longer mix up results.
- `InitialBoundaryConditions.calc_photolysis_rates()` now raises `TuvError` by
  default if TUV fails or returns missing/non-finite rates (previously these
  were silently set to zero). Pass `raise_on_error=False` for the old
  behaviour, and `suppress_stdout=False` to show the TUV console output.

- `init_icbc()` `start_date`/`end_date` are UTC (model second zero, matching
  `[time] datetime_utc`); they were documented as local time. `utc_offset` is
  now the offset of local standard time (no daylight saving time) and defaults
  to `None`, which determines it from the time zone at the domain centre
  (`case_input.local_standard_utc_offset()`, requires the new dependency
  `timezonefinder`). Use `InitialBoundaryConditions.to_local_standard_time()`
  for inputs defined in local time, e.g. the CORSO emission profiles.
- `sources.create_strength_profiles()` takes `utc_offset` to give the schedule
  clock times in local standard time (default `0.0`, unchanged behaviour).

### Added

- Tests for the TUV photolysis wrapper (`tests/test_case_input_tuv.py`). Set
  `TUV_PATH` to also run them against a compiled TUV.

### Fixed

- Start/end dates that are not on a whole hour no longer produce zero or
  misaligned photolysis rates. Dates must lie on the 15 min TUV grid;
  otherwise a `ValueError` is raised.

## 2026-10-29

### Fixed

- `io.open_initial_cond()` no longer fails on cases with a land-surface model.
  The `soil` group's `z` dimension clashed with the atmospheric `z` of the root
  group; it is now renamed to `z_soil`.

### Fixed

- `utils.to_comma_separated_list()` no longer rounds small values, such as
  source strengths in kg s-1, to `0`: `ndecimals=1` turned 0.0278 kg s-1 into
  `strength=0.0`. float32 input is formatted without precision artifacts
  (`0.1` instead of `0.100000001490116`).

### Changed

- **Breaking:** `utils.to_comma_separated_list()` takes `nsignificant`
  (significant digits) instead of `ndecimals` (decimal places).

### Added

- `PreProcessing.validate()` and `preprocessing.create_run_4x_script()` set a
  missing `[master] wallclocklimit` in the `.ini` file to the Slurm run time of
  the Alps setup, so that MicroHH writes restart files and stops before the job
  is killed. An existing value is kept; a warning is logged when the Slurm run
  time is shorter. Nothing is set for Slurm run times shorter than 2 h, because
  MicroHH stops once less than 10 minutes of `wallclocklimit` remain; a warning
  is logged instead.

## 2026-11-16

### Fixed

- `export.export_plume_column()` records the emission point MicroHH actually
  uses as `source_x/y/z`. With `[source] swtimedep_location = True` the
  position comes from `/timedep source_{x,y,z}0_{n}` of the initial-condition
  file; a source that moves before the last exported snapshot raises
  `ValueError` instead of exporting the `.ini` position.
- `[source]` keys holding one value are broadcast to every source, as in
  MicroHH, instead of raising `IndexError` for `source_index > 0`.

### Changed

- Line sources (non-zero `line_x/y/z`) are rejected by the export, since a
  `PlumeColumn` file records one emission point.

## 2026-10-14

### Breaking changes

- Removed the unused `ml` module (`flip_data()`, `flip_variable()`,
  `scale_emissions()`); `flip_variable()` dropped the mirrored coordinates.
  Plume augmentation now lives in `spectra.plume.augment`.

### Added

- Added `export.export_plume_column()`, which writes the vertical columns of
  one tracer and one source as a `spectra.PlumeColumn` NetCDF file
  (`{case_id}__{tracer}.plumecolumn.nc`): UTC `time`, `simulation_time`,
  `column` in kg m-2 from `{tracer}_path.xy.nc` or the integrated 3-D field,
  `emission_rate` in kg s-1, the horizontal-mean wind at a height, and the
  source, grid and provenance attributes.

### Changed

- Declared `astropy`, which `misc` imports, as a dependency.
- `sources.get_source_strength()` accepts a float `time_s`.

## 2026-10-08

### Breaking changes

- Moved the optical-flow plume velocimetry to the stand-alone
  [`plumeflow`](https://gitlab.empa.ch/abt503/users/mesa/plumeflow) package.
  `wind.compute_optical_flow_displacement()`, `wind.compute_grid_resolution()`,
  `wind.calculate_optical_flow_effective_wind_speed()` and
  `visualisation.plot_optical_flow_wind_snapshots()` are now
  `plumeflow.compute_displacement()`, `plumeflow.compute_grid_resolution()`,
  `plumeflow.compute_effective_wind_speed()` and
  `plumeflow.plot_displacement()`. The `optical-flow` extra was removed.
- The example notebook `effective_wind_speed_from_2d_ch4.ipynb` moved from
  `microhh-notebooks` to `plumeflow/notebooks/`.

### Changed

- Corrected the license classifier in `pyproject.toml` to LGPL-3, matching the
  `LICENSE` file.

## 2026-09-22

### Breaking changes

- Renamed the `Case` attributes `name_spec`, `file_directory`, `ini_path`, and
  `ini_file` to `full_name`, `directory`, `ini_file_path`, and `config`,
  respectively.
- Replaced `PreProcessing.prepare_simulation()` and
  `PreProcessing.prepare_restart_simulation()` with the explicit
  `validate()`, `copy_required_files()`, and `create_run_script()` workflow.
- Changed `io.open_initial_cond()` and `io.open_statistics()` to return
  `xarray.DataTree` objects instead of flattened `xarray.Dataset` objects.
- Removed `microhh_processing_chain.cscs`. Cluster and Slurm utilities now come
  from the companion `cscs` package, while MicroHH progress helpers are
  available from `microhh_processing_chain.monitoring`.
- Moved `PostProcessing.convert_microhh_grid_to_coords()` and
  `PostProcessing.convert_microhh_timestep_to_date()` to module-level
  functions, removed `PostProcessing.run_postprocessing()`, and renamed
  `PostProcessing.calculate_3D_tke()` to `calculate_3d_tke()`.
- Renamed `WindProcessing.create_2D_wind()` to `create_2d_wind()` and removed
  the placeholder `EffectiveWind` class.

### Added

- Added the `case_input` module with `InitialBoundaryConditions`, `init_icbc()`,
  `nudge_factor()`, and binary-precision handling for MicroHH input creation.
- Added the `thermodynamics` module with potential, absolute, and virtual
  temperature conversions and the `PotentialTemperatureProfile` helper.
- Added optical-flow wind estimation and spatial and temporal turbulence
  spectrum functions to `wind`.
- Added simulation progress monitoring, MicroHH and GPU job-log parsers,
  restart-statistics merging, parallel 2D/3D postprocessing script generation,
  and case file summaries.
