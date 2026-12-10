"""folioplots - Biblioteca editorial em alta resolucao para graficos e boards em Python."""

from .core import FolioPlots
from .theme import DEFAULT_COLORS, DEFAULT_FONTS

__version__ = "0.1.0"
__all__ = [
    "FolioPlots",
    "DEFAULT_COLORS",
    "DEFAULT_FONTS",
    "__version__",
]
