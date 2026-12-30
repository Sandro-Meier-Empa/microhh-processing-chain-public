# Changelog

## 2026-12-30

### Added

- The NetCDF files written from the binary output describe themselves. The variable
  has `units` and `long_name`, and a tracer its `tracer`, `gas` and `molar_mass`. The
  global attributes hold the case and its grid, the MicroHH version of every run log,
  the version and commit of this package, the `.ini` file as text, checksums of the
  input files and a `history` line per write. `PostProcessing.create_2d_output()`,
  `create_3d_output()`, `convert_output` and `submit_output_conversion()` write them;
  `binary_output.convert_cross_sections()` and `convert_3d_fields()` take them as
  `describe`. The files hold no date and no host name, so the same conversion gives
  the same attributes.
- `metadata` module: `CaseMetadata.from_case()` collects the attributes of a case,
  `variable_attrs()` gives the units and names of MicroHH variables, and
  `stamp_file()` writes the attributes into a NetCDF file that exists already.
- `convert_output` writes `<name>_sources.nc` for a case with sources. An existing
  file is kept unless `--overwrite` is set.
- `sources.source_table()` returns all a case tells about its sources: tracer,
  position, extent, line lengths, `swvmr` and the emission rate [kg s-1], along
  `time_source` if the strength or the position changes in time. Also
  `sources.has_sources()`, `sources_file_path()` and `tracer_gas()`.
- `emissions.create_3d_emission()` and `PreProcessing.create_3d_emission()` take
  `cells`, the number of cells in x, y and z of each source without `sigma_*`, e.g.
  `[(1, 5, 1), (2, 2, 3)]`. Every m$^3$ of such a box emits the same. The source files
  hold the cells and the edges of the box as `cells_*` and `bounds_*` [m].
- `emissions.write_source_metadata()` writes `<name>_source_3d.nc` alone, for emission
  fields that exist already or come from other code.

### Changed

- `cells` replaces `footprint` in `create_3d_emission()`: `footprint=[2]` becomes
  `cells=[(2, 2, 1)]`.
- Variables opened with `PostProcessing.open_3d_prognostic_variable()` keep the
  attributes of their file. Files without attributes get the names of MicroHH, e.g.
  `U velocity` instead of `zonal wind component`.

### Removed

- `PostProcessing.create_sources_dataset()`. `ddeq.models.microhh.read_sources()` builds the
  sources dataset of `ddeq` from `<name>_sources.nc` and the `lat` and `lon` of the
  sources, and adds `label`, `diameter` and `strength`. Write the file with
  `convert_output` or `convert_output.write_sources_file()`; it holds
  `sources.source_table()` and the global attributes above.
- `export` module with `export_plume_column()`. The converted files are the product:
  a tracer file holds the tracer only, the sources are in `<name>_sources.nc`, and the
  wind is in its own files (`u.xy.nc`, `<tracer>_ueff.xy.nc`, the statistics). The
  files of a case are joined by `case_id` and the tracer name. Columns integrated
  from 3D fields and `column_below_altitude` are no longer written;
  `plume.compute_total_slant_column()` remains.
- `wind.get_wind_profile()` no longer takes `stability_criterion`, see below.

### Fixed

- The pressure `p` opened with `PostProcessing.open_3d_prognostic_variable()` had the
  units `Pa`. MicroHH stores the pressure divided by the density [m2 s-2].
- `wind.get_wind_profile()` left out the stability correction near neutral, so the wind
  jumped with the friction velocity. `wind.calculate_u_star()` then raised a
  `ValueError` for some ordinary wind speeds, such as 5 m s-1 at 10 m with 100 W m-2
  over a roughness length of 0.1 m. The correction now always applies and goes to
  zero at neutral. Friction velocities and wind profiles near neutral change.
- The documentation called `sigma_*` of a Gaussian source its standard deviation. As in
  MicroHH, it is $\sqrt{2}$ times the standard deviation. Results do not change.

## 2026-12-29

### Added

- `nesting` module: run a fine case with open lateral boundaries in a box of a coarser
  case. `outer_settings()` and `inner_settings()` give the `.ini` settings of both
  runs, `write_inner_state()` interpolates the state of the outer run, and
  `link_boundary_files()` links its boundary files after checking that they are
  complete. `notebooks/nested-run-example.ipynb` shows a whole nested run.
- `Case.grid_spacing()` returns the horizontal grid spacing [m] in x and y.
- `emissions.create_3d_emission()` and `PreProcessing.create_3d_emission()` take
  `footprint`, the cells per side over which a source without `sigma_*` emits.
- `monitoring.get_run_state()` returns whether a run is built, running, stopped or
  finished (`enums.RunState`), and `monitoring.get_model_time()` its model time.
  Both read only the MicroHH log, so they need no Slurm job id and also hold for
  cases that share one job.
- `PreProcessing.prepare_continuation()` sets a stopped run up to continue from its
  latest complete restart, optionally to a later end time.
- `binary_output.convert_cross_sections()` and `convert_3d_fields()` take
  `significant_bits` (relative rounding), `relative_threshold` (small values to
  zero), `max_mass_loss` and `remove_raw`. With any of them, every value is compared
  with the binary output before the NetCDF file appears. `remove_raw` removes only
  binary files that passed, and keeps the 3D fields of restart times.

### Changed

- `wind.calculate_u_star()` raises a `ValueError` if no friction velocity gives the
  wind speed, as for a weak wind with a strong downward heat flux. It returned a
  wrong value before.
- `PreProcessing.get_restart_time()` also needs the thermodynamic scalars and
  `sgstke`, and files of the size of the grid.
- `emissions.create_3d_emission()` makes the fields of one tracer at a time, only up
  to the highest level with emission, and writes sparse files. This needs much less
  memory and disk space with many sources.
- `preprocessing.get_restart_time_str()` replaces the private
  `_restart_time_str()`.
- `PostProcessing.zip_binary_files()` checks the archive before it removes files.
  `unzip_binary_files()` takes `file_pattern`.

### Fixed

- `wind.calculate_virtual_turbulent_heat_flux()` returned the flux divided by the
  temperature. The Obukhov length was about 300 times too long, so
  `calculate_u_star()` and `wind_profile_from_given_wind()` nearly ignored the heat
  flux. Friction velocities and wind profiles calculated with a heat flux change.
- `PostProcessing.unzip_binary_files()` looked for an archive name that
  `zip_binary_files()` does not write.
- `Case.modify_ini()` left an empty group behind when it removed the last item of
  the group.
- `monitoring.get_simulation_progress_from_out()` returned `nan` for a MicroHH log
  without a time step and a wrong time if the last line was only partly written. This
  also corrects `add_progress_to_df()` and `print_simulation_progress()`.
- `PreProcessing` skipped the check that the MicroHH executable fits the
  architecture of the cluster whenever the cluster is reached over SSH. An executable
  for another architecture is now logged as an error there too.
- `PreProcessing.validate()` reported `.ini` items as not read by MicroHH if the
  executable was rebuilt with `make` after new commits, because the version in the
  executable is the one of the last `cmake` run. It now uses the commit that was
  checked out when the executable was linked, and then only logs a warning. For this,
  `compatibility.read_ini_schema()` takes `executable`.

## 2026-12-22

### Added

- `PreProcessing.validate()` and `preprocessing.create_multi_run_script()` take
  `wallclock_limit` [h], the time by which MicroHH has to be finished. It sets
  `[master] wallclocklimit` instead of the Slurm run time, also for runs shorter
  than 2 h. For these, 8 minutes are added, so that MicroHH stops 2 minutes
  before the given time instead of 10: with 0.5 it stops after 28 minutes. The
  default is unchanged.
- `PreProcessing.get_restart_time()` returns the latest restart time in the case
  directory, optionally not after a target time. Incomplete restarts, as left by
  a job killed while saving, are skipped with a warning.
- `preprocessing.create_multi_run_script()` takes `job_name`.
- With `jobreport_path`, the job script of a single case prints the job report
  into the job output after the run. The job still ends with the status of the
  run.
- `PreProcessing.validate()` raises a `ValueError` if the `sourcelist` of 3D
  sources contains `me`, `te` or `qe`, which MicroHH reads with `swheat` and
  `swmoisture` instead.
- `InitialBoundaryConditions.era5` also accepts the 3D dataset of
  `ls2d.read_era5_arco()` (ERA5 from Google ARCO), and `era5` and `cams_eac4` a
  column dataset that is already on the LES grid. This needs the `develop_arco`
  branch of LS2D: rerun `scripts/dev/setup_repos.sh`.
- `InitialBoundaryConditions` and `init_icbc()` take `n_av`, the number of grid
  points (+/-) over which CAMS and ERA5 from Google ARCO are averaged.
- `InitialBoundaryConditions.dedicated_co2_tracers` lists extra CO$_2$ tracers that
  get zero nudging and inflow profiles.
- `sources.create_strength_profiles()` takes `timezone` for schedules in local
  time, e.g. `"Europe/Berlin"` (with daylight saving time) or `"+01:00"`. The
  default is UTC, as before.
- `misc.propene_equivalent_weights()` with the OH rate constants
  `K_OH_CAMS_EAC4` and `K_OH_CAMS_GLOB`, and `CamsGlobInventoryPaths.hcho()` for
  the formaldehyde files.
- `postprocessing.submit_output_conversion()` submits a Slurm job that converts the
  binary output of one or more cases to NetCDF, one process per case. With `after`,
  it starts when the simulation job has succeeded. By default, all variables and
  times of the `.ini` file are converted. It fails if a file could not be written.
  This needs the job dependencies of `cscs`: update `cscs`.
- `python -m microhh_processing_chain.convert_output` converts the output of one
  case and exits with status 1 if a file could not be written.
- `convert_3d_fields()`, `convert_cross_sections()`,
  `PostProcessing.create_3d_output()` and `create_2d_output()` take `append`, which
  adds later times to existing NetCDF files after a restart, and
  `output_directory`.

### Changed

- `binary_output.convert_3d_fields()` reads and writes a 3D field in slabs of 32
  levels instead of as a whole, so a worker needs much less memory. New files
  have chunks of at most 32 levels and 256 x 256 cells. `perslice` is removed: it
  saved memory too, but compressed every chunk many times.
- With `nprocs`, the conversion hands out one variable at a time, so no worker
  waits while another still has several variables to convert.
- VOCs are lumped into the MicroHH species `c3h6` by their OH reactivity relative
  to propene, in the CAMS EAC4 profiles and the CAMS-GLOB emissions. Before, every
  VOC counted with weight 1. The weights apply to moles, not mass.
  - `InitialBoundaryConditions.lumping_species` and the `lumping_*` attributes of
    `CamsGlobInventoryPaths` are dictionaries of species to weights. The
    `lumping_*` arguments still take lists, with weight 1 each.
- `InitialBoundaryConditions.calc_photolysis_rates()` raises a `TuvError` if TUV
  fails or rates are missing. Before, they were silently set to zero, which
  `raise_on_error=False` still does, with a warning. It uses the new
  `case_input.calc_tuv_photolysis()`, which runs TUV in a temporary directory, so
  that parallel runs do not mix up their files.
- The four conversion functions above return the NetCDF files that could not be
  written instead of `None`. A variable without any binary output counts as failed
  and no longer leaves an empty file.
- `variables` of `PostProcessing.create_3d_output()` and `create_2d_output()`
  defaults to `[dump] dumplist` and `[cross] crosslist`. Without `variables`,
  nothing is converted if `swdump` or `swcross` is off.

### Removed

- `postprocessing.create_2d_3d_output_script()`, `scripts/create_2d_3d_output.py`
  and `scripts/run_post_proc_parallel.sbash`. Use `submit_output_conversion()`,
  which converts the variables of the `.ini` file unless `vars_3d` and `vars_2d`
  are given. The old job succeeded even if a case failed.

### Fixed

- `io.open_initial_cond()` works for cases with a land surface. Before, the soil
  levels clashed with the atmospheric levels; they are now named `z_soil`.
- Photolysis rates are correct for start and end dates that are not on a full
  hour. Dates that are not on the 15 min grid of TUV raise a `ValueError`.
- `CamsGlobInventoryPaths.vocs()` no longer returns the sums `non-methane-vocs`
  and `vocs-all`, which counted the single VOCs again, nor formaldehyde, which is
  a species of its own. `chlorinated-hydrocarbons`, `other-vocs`,
  `dimethyl-sulphide` and `tribromomethane` have no weight and are left out too.
- `PreProcessing.validate()` no longer adds `me`, `te` or `qe` to the `sourcelist`
  of a 3D source case with `swheat` or `swmoisture`. Before, the next change of
  the `.ini` file wrote them to it.
- A failed conversion to NetCDF leaves no partial file, which the next conversion
  skipped as if it were complete. With `overwrite`, an existing file is only
  replaced once the new one is complete.
- A missing 3D dump no longer drops all later dumps. Times without binary output are
  left out with a warning, also for cross-sections.
- The conversion to NetCDF includes no time after `end_time` if this is not a
  multiple of the sampling interval.
- `swdoubledump` written as `true` counts as on, and the extra dump is also found if
  its time is a whole number in units of `iotimeprec`.
- Surface cross-sections are converted if there is none at the start time, as after a
  restart in a new directory.

## 2026-12-21

### Added

- `io.read_cross_section()` and `io.read_3d_field()` read one output time
  straight from the raw binary files of a case, without converting the run to
  NetCDF first: `io.read_cross_section(case, "u", 3600, mode="xy")` and
  `io.read_3d_field(case, "th", 900)`.
  - Both return an `xarray.DataArray` in the precision of the run, with the
    dimensions and coordinates of the converted NetCDF file selected at that
    time, and a scalar `time` coordinate in seconds.
  - A cross-section holds all slices found on disk from the lowest index up; a
    surface field such as `ch4_path` has the dimensions `(y, x)`.
  - A missing time raises `FileNotFoundError`, a file with fewer values than
    the grid of the case an `EOFError`.
  - The dimension names come from the new `binary_output.cross_dim_names()` and
    `binary_output.field_dim_names()`, which the converters use as well.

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

### Changed

- `PreProcessing.validate()` and `preprocessing.create_run_4x_script()` always
  set `[master] wallclocklimit` to the Slurm run time of the Alps setup. Before,
  an existing value was kept, so the limit of a short test run stopped a longer
  run of the same case early. A value set by hand is overwritten as well. For
  Slurm run times shorter than 2 h the setting is removed and a warning is
  logged.

## 2026-12-15

### Fixed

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
