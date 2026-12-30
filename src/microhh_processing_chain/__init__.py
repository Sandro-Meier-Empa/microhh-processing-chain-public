"""MicroHH Processing - A package for processing MicroHH model output."""

from importlib.metadata import version

__version__ = version("microhh-processing-chain")

__all__ = [
    "__version__",
    "binary_output",
    "case_input",
    "compatibility",
    "constants",
    "emissions",
    "enums",
    "initialisation",
    "io",
    "metadata",
    "misc",
    "monitoring",
    "namelist",
    "nesting",
    "plume",
    "postprocessing",
    "preprocessing",
    "sources",
    "spatial",
    "thermodynamics",
    "utils",
    "visualisation",
    "wind",
]

from . import (
    binary_output,
    case_input,
    compatibility,
    constants,
    emissions,
    enums,
    initialisation,
    io,
    metadata,
    misc,
    monitoring,
    namelist,
    nesting,
    plume,
    postprocessing,
    preprocessing,
    sources,
    spatial,
    thermodynamics,
    utils,
    visualisation,
    wind,
)
