"""Matriz exaustiva de cenarios: arquitetura (`figure`, `plots`, `elements`), 1D, 2D, 3D, categorico, numerico, datas, wide, long, dicts e funcoes."""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from folioplots import Elements, FigureManager, FolioPlots, Plots


@pytest.fixture
def rich_df():
    rng = np.random.default_rng(2026)
    n = 96
    cats = rng.choice(["Alpha", "Beta", "Gamma", "Delta"], size=n)
    groups = rng.choice(["G1", "G2", "G3"], size=n)
    dates = pd.date_range("2026-01-01", periods=n, freq="D")
    x_num = rng.normal(10.0, 2.5, size=n)
    y_num = 1.6 * x_num + rng.normal(0.0, 2.0, size=n)
    z_num = np.sin(x_num * 0.4) * np.cos(y_num * 0.3) + rng.normal(0.0, 0.15, size=n)
    return pd.DataFrame({
        "cat": cats,
        "grp": groups,
        "data": dates,
        "x": x_num,
        "y": y_num,
        "z": z_num,
        "size": rng.uniform(10, 90, size=n),
        "signed": y_num - np.mean(y_num),
    })


def test_modular_class_composition_and_signatures(tmp_path):
    fp = FolioPlots("ml", pt_br=True)
    assert isinstance(fp.figure, FigureManager)
    assert isinstance(fp.plots, Plots)
    assert isinstance(fp.elements, Elements)
    assert fp.figure.preset == "ml"
    assert fp.figure.config["preset"] == "ml"
    assert callable(fp.figure)

    # @wraps preserva assinatura real nos atalhos diretos de `fp`
    assert inspect.signature(fp.bar) == inspect.signature(fp.plots.bar)
    assert inspect.signature(fp.surface) == inspect.signature(fp.plots.surface)
    assert inspect.signature(fp.header) == inspect.signature(fp.elements.header)
    assert inspect.signature(fp.board) == inspect.signature(fp.figure.board)

    # Fluxo completo usando estritamente os 3 namespaces (`fp.figure`, `fp.plots`, `fp.elements`)
    fig, axes = fp.figure.board([1, 2], title="Arquitetura Modular", subtitle="figure · plots · elements", kicker="API")
    assert fp.plots.lineplot(axes[0], lambda x: np.sin(x) * np.exp(-0.15 * x**2), xlim=(-4, 4), area=True) is axes[0]
    assert fp.elements.grid(axes[0], "both") is axes[0]
    assert fp.elements.header(axes[0], "Função contínua", "Passada diretamente como callable") is axes[0]

    assert fp.plots.bar(axes[1], {"A": 12, "B": 28, "C": 19}, main="B") is axes[1]
    assert fp.elements.legend(axes[1], decimals=0) is axes[1]
    assert fp.elements.header(axes[1], "Dicionário direto", "Entrada `{cat: val}`") is axes[1]

    assert fp.plots.treemap(axes[2], {"Núcleo": 52, "Expansão": 31, "Base": 17}, main="Núcleo") is axes[2]
    assert fp.elements.header(axes[2], "Proporção", "Treemap via dict") is axes[2]

    assert fp.elements.footer(fig, source="Teste Modular", right="FolioPlots") is None
    out = fp.figure.save(fig, tmp_path / "modular.png", close=True)
    assert out.exists()


def test_univariate_and_dict_scenarios(rich_df):
    fp = FolioPlots("times", pt_br=True)
    rng = np.random.default_rng(7)
    nums = rng.normal(50, 12, 60)
    cats_1d = ["A", "B", "A", "C", "B", "A"]
    dict_scalar = {"Norte": 40, "Sul": 85, "Leste": 55}
    dict_dist = {"G1": rng.normal(10, 2, 40), "G2": rng.normal(14, 2.5, 40), "G3": rng.normal(18, 2, 40)}

    fig, axes = fp.figure.board((4, 4))
    axf = axes.ravel()

    # 1D categorico, 1D numerico, Series e dicts
    assert fp.plots.bar(axf[0], cats_1d, main="A") is axf[0]
    assert fp.plots.bar(axf[1], dict_scalar, main="Sul") is axf[1]
    assert fp.plots.lollipop(axf[2], dict_scalar, main="Sul") is axf[2]
    assert fp.plots.donut(axf[3], dict_scalar, main="Sul") is axf[3]
    assert fp.plots.treemap(axf[4], dict_scalar, main="Sul") is axf[4]
    assert fp.plots.hist(axf[5], dict_dist, main="G2") is axf[5]
    assert fp.plots.hist(axf[6], rich_df, y="x", main="max") is axf[6]          # hist horizontal
    assert fp.plots.kdeplot(axf[7], rich_df, y="x", main=True) is axf[7]       # kde horizontal
    assert fp.plots.kdeplot(axf[8], dict_dist, main="G2") is axf[8]
    assert fp.plots.boxplot(axf[9], dict_dist, main="G2") is axf[9]
    assert fp.plots.violinplot(axf[10], dict_dist, main="G2") is axf[10]
    assert fp.plots.ridgeline(axf[11], nums) is axf[11]                        # ridgeline 1D
    assert fp.plots.swarmplot(axf[12], nums, threshold="mean") is axf[12]      # swarmplot 1D
    assert fp.plots.swarmplot(axf[13], dict_dist, main="G2") is axf[13]
    assert fp.plots.lineplot(axf[14], {"S1": [1, 3, 2, 5], "S2": [2, 2, 4, 3]}) is axf[14]
    assert fp.plots.area(axf[15], {"Pos": [2, 4, 3, 5], "Neg": [-1, -2, -1, -3]}) is axf[15]

    fig.canvas.draw()
    fp.figure.close(fig)


def test_bivariate_multivariate_wide_and_long_scenarios(rich_df):
    fp = FolioPlots("times", pt_br=True)
    wide_df = pd.DataFrame({
        "mes": ["Jan", "Fev", "Mar", "Abr"],
        "A": [10, 15, 13, 20],
        "B": [8, 11, 14, 16],
        "C": [5, 7, 6, 9],
    })
    df_dumb_long = pd.DataFrame({
        "pais": ["BR", "AR", "CL", "BR", "AR", "CL", "BR", "AR", "CL"],
        "ano": [2015, 2015, 2015, 2020, 2020, 2020, 2025, 2025, 2025],
        "val": [20, 25, 30, 38, 35, 45, 62, 50, 68],
    })
    df_radar_wide = pd.DataFrame({
        "modelo": ["M1", "M2"],
        "Acc": [92, 81],
        "Rec": [88, 79],
        "F1": [90, 80],
        "Vel": [84, 91],
    })

    fig, axes = fp.figure.board((4, 4))
    axf = axes.ravel()

    # Wide DataFrame em bar, lollipop, lineplot, area, boxplot, violinplot, ridgeline, swarmplot, radar
    assert fp.plots.bar(axf[0], wide_df, x="mes", y=["A", "B", "C"], main="A") is axf[0]
    assert fp.plots.lollipop(axf[1], wide_df, x="mes", y=["A", "B"], main="A") is axf[1]
    assert fp.plots.lineplot(axf[2], wide_df, x="mes", y=["A", "B", "C"], main="A", direct_values=True) is axf[2]
    assert fp.plots.area(axf[3], wide_df, x="mes", y=["A", "B", "C"], stacked=False, gradient=True) is axf[3]
    assert fp.plots.boxplot(axf[4], rich_df[["x", "y", "z"]]) is axf[4]
    assert fp.plots.violinplot(axf[5], rich_df[["x", "y", "z"]]) is axf[5]
    assert fp.plots.ridgeline(axf[6], rich_df[["x", "y"]]) is axf[6]
    assert fp.plots.ridgeline(axf[7], rich_df, x="cat", y="x") is axf[7]       # auto-swap cat/num
    assert fp.plots.swarmplot(axf[8], rich_df[["x", "y"]]) is axf[8]
    assert fp.plots.radar(axf[9], df_radar_wide, x="modelo", y=["Acc", "Rec", "F1", "Vel"], main="M1") is axf[9]
    assert fp.plots.dumbbell(axf[10], df_dumb_long, x="val", y="pais", hue="ano", main="BR") is axf[10]
    assert fp.plots.dumbbell(axf[11], {"BR": (20, 62), "CL": (30, 68)}, main="BR") is axf[11]
    assert fp.plots.gantt(axf[12], {"Fase A": (1, 4), "Fase B": (3, 7), "Fase C": (6, 10)}, main="Fase B") is axf[12]
    assert fp.plots.scatterplot(axf[13], rich_df, x="cat", y="x", hue="grp", main="G1") is axf[13]  # cat + num scatter
    assert fp.plots.scatterplot(axf[14], rich_df, x="data", y="y", main=True) is axf[14]            # datetime scatter
    assert fp.plots.heatmap(axf[15], rich_df, x="cat", y="grp", z="x") is axf[15]                   # alias `z=`

    fig.canvas.draw()
    fp.figure.close(fig)


def test_2d_and_3d_scenarios_across_all_presets(rich_df):
    for preset_name in ("times", "blue", "ml"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fp = FolioPlots(preset_name, pt_br=True)
            fig, axes = fp.figure.board((2, 4))
            axf = axes.ravel()

            # 2D KDE via kdeplot(x, y) e contour(df, x, y)
            assert fp.plots.kdeplot(axf[0], rich_df, x="x", y="y") is axf[0]
            assert fp.plots.contour(axf[1], rich_df, x="x", y="y", colorbar=True) is axf[1]

            # 3D scattered interpolation em contour(x, y, z) e surface(x, y, z)
            assert fp.plots.contour(axf[2], rich_df, x="x", y="y", z="z", resolution=36) is axf[2]
            assert fp.plots.surface(axf[3], rich_df, x="x", y="y", z="z", resolution=26) is axf[3]

            # 3D KDE surface a partir de apenas 2 variaveis (x, y)
            assert fp.plots.surface(axf[4], rich_df, x="x", y="y", resolution=24) is axf[4]

            # 3D Scatter com hue categorico, hue continuo e arrays puros
            assert fp.plots.scatterplot(axf[5], rich_df, x="x", y="y", z="z", hue="grp", size="size", main="G1") is axf[5]
            assert fp.plots.scatterplot(axf[6], rich_df, x="x", y="y", z="z", hue="signed") is axf[6]

            # Callable direto em data= para contour e surface
            assert fp.plots.surface(
                axf[7],
                lambda X, Y: np.cos(X) * np.sin(Y),
                resolution=24,
                wireframe_shadow=(preset_name == "ml"),
            ) is axf[7]

            fig.canvas.draw()
            fp.figure.close(fig)

        bad = [w for w in caught if issubclass(w.category, (UserWarning, FutureWarning, DeprecationWarning))]
        assert len(bad) == 0, (preset_name, [str(w.message) for w in bad])


def test_edge_cases_nans_negatives_unsorted_and_constants():
    fp = FolioPlots("times")
    fig, axes = fp.figure.board((2, 3))
    axf = axes.ravel()

    # NaNs + valores negativos + X fora de ordem
    x_unsorted = [4, 1, 3, 2, 5]
    y_neg = [-5.0, 12.0, -2.0, 8.0, 15.0]
    assert fp.plots.lineplot(axf[0], x_unsorted, y_neg, area=True) is axf[0]
    assert fp.plots.bar(axf[1], ["A", "B", "C"], [-10.0, 25.0, -4.0], main="B") is axf[1]
    assert fp.elements.legend(axf[1], decimals=0) is axf[1]

    # Distribuicao constante (variancia zero) em ridgeline
    assert fp.plots.ridgeline(axf[2], {"Const": [5.0, 5.0, 5.0, 5.0], "Var": [1.0, 4.0, 6.0, 9.0]}) is axf[2]

    # DataFrame com NaNs misturados
    df_nan = pd.DataFrame({
        "cat": ["A", "B", None, "A", "B", "C"],
        "val": [10.0, np.nan, 5.0, 20.0, 15.0, 8.0],
        "val2": [1.0, 2.0, 3.0, np.nan, 5.0, 6.0],
    })
    assert fp.plots.scatterplot(axf[3], df_nan, x="val", y="val2", main=True) is axf[3]
    assert fp.plots.treemap(axf[4], df_nan, x="cat", y="val", main="A") is axf[4]
    assert fp.plots.donut(axf[5], df_nan, x="cat", y="val", main="A") is axf[5]

    fig.canvas.draw()
    fp.figure.close(fig)
