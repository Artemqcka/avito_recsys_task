"""Model-independent temporal validation; model-facing imports expose no labels."""
from pathlib import Path
import sys

_vendor = Path(__file__).resolve().parents[2] / '.vendor'
if _vendor.exists():
    sys.path.insert(0, str(_vendor))

from .context import FoldContext

__all__ = ['FoldContext']
