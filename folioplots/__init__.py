"""folioplots - Biblioteca em alta resolucao com presets `times`, `blue`, `ml`, `amil` e `amil-dark` e arquitetura modular (`figure`, `plots`, `elements`)."""

from .core import FolioPlots
from .elements import Elements
from .figure import FigureManager
from .plots import Plots
from .theme import DEFAULT_COLORS, DEFAULT_FONTS, DEFAULT_PRESET, PRESETS

__version__ = "0.2.3"
__all__ = [
    "FolioPlots",
    "FigureManager",
    "Plots",
    "Elements",
    "PRESETS",
    "DEFAULT_PRESET",
    "DEFAULT_COLORS",
    "DEFAULT_FONTS",
    "__version__",
]
