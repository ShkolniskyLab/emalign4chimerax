"""Load bundle numerics from a source checkout, including outside ChimeraX."""
from pathlib import Path
import sys
from types import ModuleType

# The installed package lives under chimerax; its bundle initializer needs the host.
name = 'adaptive_emalign'
if name not in sys.modules:
    pkg = ModuleType(name)
    pkg.__path__ = [str(Path(__file__).resolve().parents[2] / 'src')]
    sys.modules[name] = pkg

from adaptive_emalign import v3
from adaptive_emalign.v3_solver import solve
