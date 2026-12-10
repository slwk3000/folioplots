"""Configuracao compartilhada de testes (backend Agg sem janela grafica)."""

import matplotlib
import pytest

matplotlib.use("Agg")

from folioplots import FolioPlots


@pytest.fixture(autouse=True)
def _close_all_figures():
    yield
    FolioPlots().close("all")
