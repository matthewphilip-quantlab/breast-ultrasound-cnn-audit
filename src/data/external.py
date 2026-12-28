"""The only entry to the locked external datasets.

Every script that reads BrEaST or BUS-BRA must get its folder from here. It
fails until FREEZE.json exists, which happens at the start of Phase 6.
"""

from src.data.common import ROOT


class ExternalDataLocked(RuntimeError):
    """Raised when external data is requested before the freeze."""


def external_root(cfg, name, root=ROOT):
    """Return the folder of an external dataset, or fail if nothing is frozen."""
    if name not in cfg["external"]:
        raise KeyError(f"Unknown external dataset: {name}")
    if not (root / cfg["paths"]["freeze"]).is_file():
        raise ExternalDataLocked(f"{name} is locked: {cfg['paths']['freeze']} does not exist")
    return root / cfg["paths"][f"{name}_root"]
