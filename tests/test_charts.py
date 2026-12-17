"""Testes completos de todos os graficos, cards, bordas arredondadas, hierarquia UI/UX e API."""

import warnings

import numpy as np
import pandas as pd
import pytest

from folioplots import FolioPlots
from folioplots.core import _RoundedBar


@pytest.fixture
def sample_df():
    rng = np.random.default_rng(7)
    n = 120
    regioes = rng.choice(["Norte", "Sul", "Sudeste", "Nordeste"], size=n, p=[0.15, 0.25, 0.40, 0.20])
    segmentos = rng.choice(["Enterprise", "SMB", "Startups"], size=n, p=[0.35, 0.45, 0.20])
    meses = np.tile(["Jan", "Fev", "Mar", "Abr", "Mai", "Jun"], n // 6)
    receita = rng.normal(120, 28, size=n) + np.where(regioes == "Sudeste", 40, 0) + np.where(segmentos == "Enterprise", 35, 0)
    custo = receita * rng.uniform(0.45, 0.72, size=n) + rng.normal(0, 8, size=n)
    margem = (receita - custo) / receita
    return pd.DataFrame({
        "mes": meses,
        "regiao": regioes,
        "segmento": segmentos,
        "receita": receita,
        "custo": custo,
        "margem": margem,
        "volume": rng.integers(10, 100, size=n),
        "ano": rng.choice([2024, 2025, 2026], size=n),
        "outlier": receita > np.percentile(receita, 90),
    })


def test_bar_all_modes_rounded_and_return_contract(sample_df):
    ep = FolioPlots(pt_br=True)

    for mode in ["arrays", "arrays_rounded", "kw_arrays", "series", "df_count", "df_count_hue", "df_bi_v", "df_bi_h", "df_hue", "stacked", "stacked_norm_rounded"]:
        fig, ax = ep.figure()
        if mode == "arrays":
            res = ep.bar(ax, ["A", "B", "C"], [10, 25, 18], main="B", second="C")
            assert ep.legend(ax, kind="num", decimals=1) is ax
        elif mode == "arrays_rounded":
            res = ep.bar(ax, ["A", "B", "C"], [10, 25, 18], main="B", second="C", rounded=True)
            assert any(isinstance(p, _RoundedBar) for p in ax.patches)
            assert ep.legend(ax, kind="num", decimals=0) is ax
        elif mode == "kw_arrays":
            res = ep.bar(ax, x=["A", "B", "C"], y=[10, -5, 18], orient="horizontal", main="C", rounded=True)
            assert ep.legend(ax, kind="moeda", decimals=0) is ax
        elif mode == "series":
            res = ep.bar(ax, sample_df["regiao"], main="Sudeste")
        elif mode == "df_count":
            res = ep.bar(ax, sample_df, x="regiao", main="Sudeste")
        elif mode == "df_count_hue":
            res = ep.bar(ax, sample_df, x="regiao", hue="segmento", main="Enterprise", rounded=True)
        elif mode == "df_bi_v":
            res = ep.bar(ax, sample_df, x="regiao", y="receita", main="Sudeste", agg="mean")
            ep.legend(ax, kind="compacto", decimals=1)
        elif mode == "df_bi_h":
            res = ep.bar(ax, sample_df, x="receita", y="regiao", main="Sudeste")
            ep.legend(ax, kind="num", decimals=0)
        elif mode == "df_hue":
            res = ep.bar(ax, sample_df, x="regiao", y="receita", hue="ano", main=2026)
        elif mode == "stacked":
            res = ep.bar(ax, sample_df, x="regiao", y="receita", hue="segmento", stacked=True, main="Enterprise")
            ep.legend(ax, kind="num", decimals=0)
        elif mode == "stacked_norm_rounded":
            res = ep.bar(ax, sample_df, x="regiao", hue="segmento", stacked=True, normalize=True, orient="h", main="Enterprise", rounded=True)
            assert any(isinstance(p, _RoundedBar) for p in ax.patches)
            ep.legend(ax, kind="pct", decimals=0)
        assert res is ax
        fig.canvas.draw()
        ep.close(fig)


def test_lollipop_all_modes_and_direct_legend(sample_df):
    ep = FolioPlots(pt_br=True)

    fig, axes = ep.board(3, orient="h")
    assert ep.lollipop(axes[0], ["A", "B", "C"], [12, 34, 22], main="B", orient="h") is axes[0]
    assert ep.legend(axes[0], kind="pct", decimals=1) is axes[0]
    assert ep.lollipop(axes[1], sample_df, x="regiao", y="receita", main="Sudeste", orient="v") is axes[1]
    assert ep.legend(axes[1], kind="moeda", decimals=0) is axes[1]
    assert ep.lollipop(axes[2], sample_df["segmento"], main="Enterprise") is axes[2]
    fig.canvas.draw()


def test_lineplot_hierarchy_categorical_numeric_datetime_and_hue(sample_df):
    ep = FolioPlots()

    fig, axes = ep.board((2, 2))
    assert ep.lineplot(axes[0, 0], [10, 12, 18, 15, 24], area=True, label="Serie 1D") is axes[0, 0]
    assert ep.lineplot(axes[0, 1], x=[1, 2, 3, 4, 5], y=[5, 8, 7, 12, 15], main=False, label="Base") is axes[0, 1]
    assert ep.lineplot(axes[1, 0], sample_df, x="mes", y="receita", hue="segmento", main="Enterprise", second="SMB", area=True) is axes[1, 0]
    # Verifica hierarquia UI/UX de espessura de linha (main > second > base)
    lws = sorted(ln.get_linewidth() for ln in axes[1, 0].lines)
    assert lws[0] < lws[1] < lws[-1]

    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    vals = np.linspace(100, 160, 30) + np.sin(np.arange(30) / 2.5) * 12
    df_dt = pd.DataFrame({"data": dates, "valor": vals})
    assert ep.lineplot(axes[1, 1], df_dt, x="data", y="valor", main=True, area=True) is axes[1, 1]
    assert ep.interval(axes[1, 1], df_dt, x="data", y="valor", mode="rolling", center="median", label="Faixa movel") is axes[1, 1]
    fig.canvas.draw()


def test_scatterplot_all_modes(sample_df):
    ep = FolioPlots()

    fig, axes = ep.board((2, 2))
    assert ep.scatterplot(axes[0, 0], [1, 2, 3, 4, 5], [2, 4, 3, 7, 9], main=True, trend=True) is axes[0, 0]
    assert ep.scatterplot(axes[0, 1], sample_df, x="custo", y="receita", highlight="outlier", trend=True) is axes[0, 1]
    assert ep.scatterplot(axes[1, 0], sample_df, x="custo", y="receita", hue="segmento", size="volume", main="Enterprise") is axes[1, 0]
    assert ep.scatterplot(axes[1, 1], sample_df, x="custo", y="receita", hue="margem", size="volume", trend=True) is axes[1, 1]
    fig.canvas.draw()


def test_hist_kde_boxplot_violinplot(sample_df):
    ep = FolioPlots(rounded=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, axes = ep.board((2, 4))
        assert ep.hist(axes[0, 0], sample_df, x="receita", main="max") is axes[0, 0]
        assert ep.hist(axes[0, 1], sample_df, x="receita", hue="ano", main=2026) is axes[0, 1]
        assert ep.kdeplot(axes[0, 2], sample_df, x="receita", main=True) is axes[0, 2]
        assert ep.kdeplot(axes[0, 3], sample_df, x="receita", hue="segmento", main="Enterprise") is axes[0, 3]
        assert ep.boxplot(axes[1, 0], sample_df, x="receita", hue="segmento", main="Enterprise") is axes[1, 0]
        assert ep.boxplot(axes[1, 1], sample_df, x="regiao", y="receita", hue="segmento", main="Enterprise") is axes[1, 1]
        assert ep.violinplot(axes[1, 2], sample_df, x="receita", hue="segmento", main="Enterprise") is axes[1, 2]
        assert ep.violinplot(axes[1, 3], sample_df, x="regiao", y="receita", hue="outlier", main=True) is axes[1, 3]
        fig.canvas.draw()

    bad_warns = [w for w in caught if issubclass(w.category, (FutureWarning, DeprecationWarning))]
    assert len(bad_warns) == 0, [str(w.message) for w in bad_warns]


def test_heatmap_donut_and_card(sample_df):
    ep = FolioPlots(pt_br=True)
    corr = sample_df[["receita", "custo", "margem", "volume"]].corr()

    fig, axes = ep.board([3, 2], height_ratios=[0.42, 1.1], rounded=True)
    assert ep.card(axes[0], 4250000, label="Receita Total", delta="+18,4%", subtitle="vs ano anterior", kind="compacto", decimals=1) is axes[0]
    assert ep.card(axes[1], "34,2%", label="Margem Bruta", delta="+2,1 pp", color="second") is axes[1]
    assert ep.card(axes[2], 1240, label="Clientes Ativos", delta="-1,8%", subtitle="churn mensal", kind="num", decimals=0) is axes[2]
    assert ep.heatmap(axes[3], corr) is axes[3]
    assert ep.donut(axes[4], sample_df, x="segmento", y="receita", main="Enterprise", center_text="R$ 4,2M", center_sub="Total") is axes[4]
    fig.canvas.draw()

    # Heatmap crosstab, pivot e numpy 2D array
    fig2, axes2 = ep.board(3, orient="h")
    assert ep.heatmap(axes2[0], sample_df, x="segmento", y="regiao") is axes2[0]
    assert ep.heatmap(axes2[1], sample_df, x="segmento", y="regiao", values="receita", kind="moeda", decimals=0) is axes2[1]
    assert ep.heatmap(axes2[2], np.array([[1.0, 0.5], [0.5, 1.0]])) is axes2[2]
    fig2.canvas.draw()


def test_interval_all_modes_and_return_stats():
    ep = FolioPlots()
    xs = np.arange(1, 21, dtype=float)
    ys = np.array([10, 11, 12, 11, 13, 14, 29, 15, 16, 15, 17, 18, 4, 19, 20, 21, 20, 22, 23, 24], dtype=float)
    df = pd.DataFrame({"t": xs, "y": ys, "lo": ys - 4, "hi": ys + 4})

    for mode, extra in [
        ("mean", {"spread": 1.5}),
        ("median", {"spread": "mad"}),
        ("median", {"spread": 1.2}),
        ("quantile", {"spread": (0.15, 0.85)}),
        ("trend", {"spread": 1.8, "highlight": "both"}),
        ("rolling", {"window": 5, "center": "median", "highlight": "span"}),
        ("manual", {"low": "lo", "high": "hi"}),
    ]:
        fig, ax = ep.figure()
        ep.lineplot(ax, df, x="t", y="y")
        if mode == "manual":
            ax_ret, stats = ep.interval(ax, df, x="t", y="y", low="lo", high="hi", return_stats=True)
        else:
            ax_ret, stats = ep.interval(ax, df, x="t", y="y", mode=mode, label="Faixa", return_stats=True, **extra)
        assert ax_ret is ax
        assert set(stats.keys()) == {"above", "below", "outside", "low", "high", "center"}
        assert len(stats["outside"]) == len(df)
        assert ax._ep_interval_stats is stats
        fig.canvas.draw()
        ep.close(fig)


def test_helpers_grid_format_labels_limits_ticks_scale_invert_line_emphasis():
    ep = FolioPlots(pt_br=True)
    assert ep.format(1234.5, "moeda", 2) == "R$ 1.234,5"
    assert ep.format(0.256, "pct_prop", 1) == "25,6%"
    assert ep.format(1500000, "compacto", 1) == "1,5M"
    assert ep.format(2400000000, "compact", 1) == "2,4B"

    fig, ax = ep.figure()
    ep.grid(ax, "both")
    ep.lineplot(ax, ["Jan", "Fev", "Mar", "Abr", "Mai"], [100, 140, 130, 210, 195], area=True)
    assert ep.format(ax, "y", "moeda", 0) is ax
    assert ep.labels(ax, x="Mês", y="Receita") is ax
    assert ep.limits(ax, y=(0, 260)) is ax
    assert ep.ticks(ax, x_rotation=25) is ax
    assert ep.line(ax, 155, label="Meta", axis="y", align="right") is ax
    assert ep.line(ax, "Abr", label="Lançamento", axis="x", color="second") is ax
    assert ep.emphasis(ax, x=("Mar", "Mai"), label="Campanha") is ax
    assert ep.emphasis(ax, y=(180, 220), label="Faixa alvo", color="second") is ax
    assert ep.emphasis(ax, x="Abr", y=210, label="Pico", arrow=True) is ax
    assert ep.emphasis(ax, x=("Jan", "Fev"), y=(90, 150), label="Início") is ax
    assert ep.scale(ax, y="linear") is ax
    assert ep.invert(ax, "x") is ax
    assert ep.invert(ax, "x") is ax
    fig.canvas.draw()


def test_new_charts_and_upgraded_options_across_all_presets(sample_df):
    rng = np.random.default_rng(99)
    for preset_name in ("times", "blue", "ml"):
        fp = FolioPlots(preset_name, pt_br=True)

        # Ridgeline (dict e DataFrame)
        fig, axes = fp.board((3, 3))
        ridge_dict = {"A": rng.normal(0, 1, 80), "B": rng.normal(1.2, 0.8, 90), "C": rng.normal(2.1, 0.9, 70)}
        assert fp.ridgeline(axes[0, 0], ridge_dict, main="B", show_counts=True, sort_by="median") is axes[0, 0]

        # Swarmplot com threshold e size
        df_sw = pd.DataFrame({
            "mes": np.repeat(["Jan", "Fev", "Mar", "Abr"], 18),
            "val": rng.normal(1.0, 0.25, 72),
            "vol": rng.uniform(10, 80, 72),
        })
        assert fp.swarmplot(axes[0, 1], df_sw, x="mes", y="val", size="vol", threshold="mean") is axes[0, 1]

        # Dumbbell 3 marcos
        df_db = pd.DataFrame({"pais": ["A", "B", "C"], "2015": [10, 20, 35], "2020": [22, 30, 50], "2025": [45, 48, 62]})
        assert fp.dumbbell(axes[0, 2], df_db, y="pais", start="2015", mid="2020", end="2025", main="A") is axes[0, 2]

        # Gantt com datas
        df_gt = pd.DataFrame({
            "fase": ["F1", "F2", "F3"],
            "ini": pd.to_datetime(["2026-01-01", "2026-01-20", "2026-02-15"]),
            "fim": pd.to_datetime(["2026-02-05", "2026-03-01", "2026-03-25"]),
            "grp": ["P", "D", "P"],
        })
        assert fp.gantt(axes[1, 0], df_gt, task="fase", start="ini", end="fim", group="grp", main="P") is axes[1, 0]

        # Radar em eixo 2D padrao
        assert fp.radar(
            axes[1, 1],
            {"Modelo A": [90, 85, 88, 92, 80], "Modelo B": [75, 82, 74, 70, 85]},
            categories=["Acc", "Rec", "F1", "Vel", "Mem"],
            main="Modelo A", second="Modelo B", rmax=100,
        ) is axes[1, 1]

        # Area divergente com valores positivos e negativos
        x_t = np.linspace(0, 12, 13)
        df_ar = pd.DataFrame({"t": x_t, "Pos": np.maximum(0, np.sin(x_t / 2) * 5 + 2), "Neg": -np.maximum(0, np.cos(x_t / 3) * 3 + 1)})
        assert fp.area(axes[1, 2], df_ar, x="t", y=["Pos", "Neg"], main="Pos", stacked=True, hatch_negative=True) is axes[1, 2]

        # Treemap proporcional
        assert fp.treemap(axes[2, 0], ["Sim", "Não", "N/A"], [45, 35, 20], main="Sim", second="Não") is axes[2, 0]

        # Contour 2D com funcao e trajetoria
        path_pts = np.column_stack([np.linspace(-2, 0, 10), np.linspace(2, 0, 10)])
        assert fp.contour(axes[2, 1], func=lambda X, Y: X**2 + Y**2, path=path_pts, path_label="Min") is axes[2, 1]

        # Surface 3D ortografica com sombra wireframe e trajetoria
        assert fp.surface(
            axes[2, 2], func=lambda X, Y: np.sin(X) * np.cos(Y) + 0.2 * (X**2 + Y**2),
            resolution=24, wireframe_shadow=(preset_name == "ml"), path=path_pts,
        ) is axes[2, 2]

        fig.canvas.draw()
        fp.close(fig)

    # Opcoes novas em bar, lineplot e scatterplot
    fp_t = FolioPlots("times", pt_br=True)
    fig2, axes2 = fp_t.board(3, orient="h")
    assert fp_t.bar(axes2[0], ["A", "B", "C"], [55, 42, 30], orient="h", main="A", gradient=True) is axes2[0]
    assert fp_t.lineplot(axes2[1], sample_df, x="mes", y="receita", hue="segmento", direct_values=True) is axes2[1]
    assert fp_t.scatterplot(
        axes2[2], sample_df, x="custo", y="receita", highlight="outlier",
        ellipse=0.95, frontier="top-left", diagonal=[1.0, 1.5], show_r=True, labels="regiao",
    ) is axes2[2]
    fig2.canvas.draw()
    fp_t.close(fig2)


def test_scatterplot_ellipse_by_group(sample_df: pd.DataFrame) -> None:
    """Elipses suaves (dashed padrao e soft) por categoria de hue, coluna dedicada, filtro seletivo e global."""
    from matplotlib.patches import Ellipse

    # 1. Automatico por `hue` categorico (4 regioes -> 4 imagens radiais + 4 contornos tracejados)
    fp = FolioPlots("amil", pt_br=True)
    fig, ax = fp.figure()
    fp.plots.scatterplot(
        ax, sample_df, x="custo", y="receita", hue="regiao",
        main="Sudeste", second="Sul", ellipse=0.90,
    )
    assert len(ax.images) == 4
    assert len([p for p in ax.patches if isinstance(p, Ellipse)]) == 4
    fig.canvas.draw()
    fp.figure.close(fig)

    # 2. Forcar elipse global mesmo com `hue` via `ellipse="all"` (1 imagem + 1 contorno)
    fig, ax = fp.figure()
    fp.plots.scatterplot(ax, sample_df, x="custo", y="receita", hue="regiao", ellipse="all")
    assert len(ax.images) == 1
    assert len([p for p in ax.patches if isinstance(p, Ellipse)]) == 1
    fig.canvas.draw()
    fp.figure.close(fig)

    # 3. Sem `hue`, passando coluna diretamente em `ellipse="segmento"` (3 grupos -> 3 imagens + legenda)
    fig, ax = fp.figure()
    fp.plots.scatterplot(ax, sample_df, x="custo", y="receita", ellipse="segmento", main="Enterprise")
    assert len(ax.images) == 3
    assert len([p for p in ax.patches if isinstance(p, Ellipse)]) == 3
    leg = ax.get_legend()
    assert leg is not None
    assert len(leg.get_texts()) == 3
    fig.canvas.draw()
    fp.figure.close(fig)

    # 4. `ellipse_by` diferente de `hue` + nivel de confianca customizado + estilo `soft`
    fig, ax = fp.figure()
    fp.plots.scatterplot(
        ax, sample_df, x="custo", y="receita", hue="regiao",
        ellipse=0.85, ellipse_by="segmento", ellipse_style="soft",
    )
    assert len(ax.images) == 3
    # No estilo soft cada elipse tem halo sutil + contorno fino continuo (2 patches por grupo)
    assert len([p for p in ax.patches if isinstance(p, Ellipse)]) == 6
    fig.canvas.draw()
    fp.figure.close(fig)

    # 5. `pos` / `neg` + arrays diretos + grupo pequeno (< 3 pontos ignorado sem erro)
    rng = np.random.default_rng(7)
    xs = np.concatenate([rng.normal(0, 1, 20), rng.normal(5, 1, 20), np.array([10.0, 10.5])])
    ys = np.concatenate([rng.normal(0, 1, 20), rng.normal(4, 1, 20), np.array([8.0, 8.2])])
    grps = ["Subida"] * 20 + ["Queda"] * 20 + ["Mini"] * 2

    fp_dark = FolioPlots("amil-dark", pt_br=True)
    fig, ax = fp_dark.figure()
    fp_dark.plots.scatterplot(ax, xs, ys, hue=grps, pos="Subida", neg="Queda", ellipse=True)
    # Apenas Subida e Queda tem >= 3 pontos
    assert len(ax.images) == 2
    assert len([p for p in ax.patches if isinstance(p, Ellipse)]) == 2
    fig.canvas.draw()
    fp_dark.figure.close(fig)

    # 6. Filtrar elipse para apenas 1 grupo ou subconjunto de grupos
    # 6a) Atalho `ellipse="Sudeste"` com `hue="regiao"`
    fig, ax = fp.figure()
    fp.plots.scatterplot(ax, sample_df, x="custo", y="receita", hue="regiao", main="Sudeste", ellipse="Sudeste")
    assert len(ax.images) == 1
    assert len([p for p in ax.patches if isinstance(p, Ellipse)]) == 1
    fig.canvas.draw()
    fp.figure.close(fig)

    # 6b) Atalho `ellipse=["Sudeste", "Norte"]` com `hue="regiao"` e `ellipse_style="soft"`
    fig, ax = fp.figure()
    fp.plots.scatterplot(
        ax, sample_df, x="custo", y="receita", hue="regiao",
        pos="Sudeste", neg="Norte", ellipse=["Sudeste", "Norte"], ellipse_style="soft",
    )
    assert len(ax.images) == 2
    assert len([p for p in ax.patches if isinstance(p, Ellipse)]) == 4
    fig.canvas.draw()
    fp.figure.close(fig)

    # 6c) `ellipse=0.90, ellipse_groups="Sudeste"` com `hue`
    fig, ax = fp.figure()
    fp.plots.scatterplot(
        ax, sample_df, x="custo", y="receita", hue="regiao",
        ellipse=0.90, ellipse_groups="Sudeste",
    )
    assert len(ax.images) == 1
    assert len([p for p in ax.patches if isinstance(p, Ellipse)]) == 1
    fig.canvas.draw()
    fp.figure.close(fig)

    # 6d) Sem `hue`: `ellipse_by="regiao", ellipse_groups="Sudeste"` -> 1 elipse + legenda com 1 item
    fig, ax = fp.figure()
    fp.plots.scatterplot(
        ax, sample_df, x="custo", y="receita",
        ellipse_by="regiao", ellipse_groups="Sudeste", ellipse_style="soft",
    )
    assert len(ax.images) == 1
    leg = ax.get_legend()
    assert leg is not None and [t.get_text() for t in leg.get_texts()] == ["Sudeste"]
    fig.canvas.draw()
    fp.figure.close(fig)

    # 7. Coluna, categoria ou estilo invalidos geram ValueError claro
    fig, ax = fp.figure()
    with pytest.raises(ValueError, match="nao encontrada"):
        fp.plots.scatterplot(ax, sample_df, x="custo", y="receita", ellipse="coluna_inexistente")
    with pytest.raises(ValueError, match="Nenhum grupo"):
        fp.plots.scatterplot(ax, sample_df, x="custo", y="receita", hue="regiao", ellipse_groups="Inexistente")
    with pytest.raises(ValueError, match="ellipse_style"):
        fp.plots.scatterplot(ax, sample_df, x="custo", y="receita", ellipse=True, ellipse_style="desconhecido")
    fp.figure.close(fig)
