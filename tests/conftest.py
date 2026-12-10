"""Configuracao compartilhada de testes (backend Agg sem janela grafica)."""

import matplotlib
import pytest

matplotlib.use("Agg")

from easy_plots import EasyPlots


@pytest.fixture(autouse=True)
def _close_all_figures():
    yield
    EasyPlots().close("all")
