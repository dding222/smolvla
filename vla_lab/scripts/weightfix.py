"""Load the project-owned SmolVLA implementation under LeRobot's policy names."""

import sys
from importlib.abc import MetaPathFinder
from importlib.util import spec_from_file_location
from pathlib import Path


#########################
# Policy imports
#########################


_SOURCES = {
    f"lerobot.policies.smolvla.{name}": Path(__file__).resolve().with_name("weightfix_smolvla") / f"{name}.py"
    for name in ("configuration_smolvla", "modeling_smolvla", "smolvlm_with_expert")
}


class _WeightfixFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        source = _SOURCES.get(fullname)
        if source is not None:
            return spec_from_file_location(fullname, source)


_FINDER = _WeightfixFinder()


def enable_weightfix() -> None:
    """Select the local implementation before any SmolVLA policy module loads."""
    if _FINDER in sys.meta_path:
        return
    if any(name in sys.modules for name in _SOURCES):
        raise RuntimeError("Call enable_weightfix() before importing LeRobot SmolVLA.")
    sys.meta_path.insert(0, _FINDER)
