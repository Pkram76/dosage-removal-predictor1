"""
Adsorption Systems Registry.

Provides dynamic registration, discovery, and instantiation of pollutant–adsorbent
systems. Allows new systems to be registered cleanly without modifying app.py.
"""

from typing import Dict, Type, List, Tuple
from models.base import BaseAdsorptionSystem
from models.c28_system import C28MethyleneBlueSystem
from models.silversol_system import SilversolPbSystem

_REGISTRY: Dict[str, Type[BaseAdsorptionSystem]] = {}
_INSTANCES: Dict[str, BaseAdsorptionSystem] = {}


def register_system(system_id: str):
    """Class decorator to register a new adsorption system."""
    def decorator(cls: Type[BaseAdsorptionSystem]):
        _REGISTRY[system_id] = cls
        return cls
    return decorator


def get_system(system_id: str) -> BaseAdsorptionSystem:
    """Retrieve or lazily instantiate an adsorption system by its system_id."""
    if system_id not in _INSTANCES:
        if system_id not in _REGISTRY:
            raise KeyError(
                f"Unknown system_id '{system_id}'. Available systems: {list(_REGISTRY.keys())}"
            )
        _INSTANCES[system_id] = _REGISTRY[system_id]()
    return _INSTANCES[system_id]


def get_all_systems() -> Dict[str, BaseAdsorptionSystem]:
    """Retrieve instances of all registered systems."""
    for sid in _REGISTRY:
        if sid not in _INSTANCES:
            _INSTANCES[sid] = _REGISTRY[sid]()
    return dict(_INSTANCES)


def get_system_choices() -> List[Tuple[str, str]]:
    """Return list of (system_id, display_name) for all registered systems."""
    choices = []
    for sid in _REGISTRY:
        inst = get_system(sid)
        choices.append((sid, inst.display_name))
    return choices


# Register default systems
register_system("c28_mb")(C28MethyleneBlueSystem)
register_system("silversol_pb")(SilversolPbSystem)
