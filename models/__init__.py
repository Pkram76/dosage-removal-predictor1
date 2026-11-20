"""
Models package for adsorption prediction.

Exports:
  - Isotherm models: langmuir, freundlich, sips, saturation, shared_saturation
  - Solvers: solve_batch_mass_balance_brent, solve_dose_response_mass_balance, solve_isotherm_grid
  - Metrics: calculate_regression_metrics
  - Base class: BaseAdsorptionSystem
  - System implementations: C28MethyleneBlueSystem, SilversolPbSystem
  - Registry: get_system, get_all_systems, get_system_choices, register_system
"""

from models.isotherms import (
    langmuir,
    freundlich,
    sips,
    saturation,
    shared_saturation
)

from models.solvers import (
    solve_batch_mass_balance_brent,
    solve_dose_response_mass_balance,
    solve_isotherm_grid
)

from models.metrics import calculate_regression_metrics

from models.base import BaseAdsorptionSystem
from models.c28_system import C28MethyleneBlueSystem
from models.silversol_system import SilversolPbSystem
from models.registry import (
    register_system,
    get_system,
    get_all_systems,
    get_system_choices
)

__all__ = [
    "langmuir",
    "freundlich",
    "sips",
    "saturation",
    "shared_saturation",
    "solve_batch_mass_balance_brent",
    "solve_dose_response_mass_balance",
    "solve_isotherm_grid",
    "calculate_regression_metrics",
    "BaseAdsorptionSystem",
    "C28MethyleneBlueSystem",
    "SilversolPbSystem",
    "register_system",
    "get_system",
    "get_all_systems",
    "get_system_choices",
]
