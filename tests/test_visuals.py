"""Testes end-to-end de alinhamento editorial, cards arredondados e exportacao sem warnings."""

import warnings

import numpy as np
import pandas as pd
from PIL import Image

from folioplots import FolioPlots


def test_vertical_board_aligns_headers_in_same_column(tmp_path):
    ep = FolioPlots(
        main="#0F766E",
        second="#D97706",
        line="#CBD5E1",
        back="#FFFFFF",
        card="#F8FAFC",
        text="#111827",
        label="#4B5563",
        pt_br=True,
    )
    fig, axes = ep.board(3, orient="v", title="Board Vertical", subtitle="Alinhamento de coluna", kicker="TESTE")

    ep.lineplot(axes[0], ["Jan", "Fev", "Mar", "Abr"], [1000, 1400, 1250, 1800], area=True)
    ep.header(axes[0], "Painel 1", "Com ticks no eixo Y")

    ep.hist(axes[1], np.random.default_rng(1).normal(50, 10, 200), main="max")
    ep.header(axes[1], "Painel 2", "Sem ticks no eixo Y")

    ep.lollipop(axes[2], ["/checkout", "/pricing", "/home"], [11.8, 8.9, 4.2], orient="h", main="/checkout")
    ep.header(axes[2], "Painel 3", "Com rotulos longos no eixo Y")

    ep.footer(fig, source="Teste Automatizado")
    out = ep.save(fig, tmp_path / "vertical.png")
    assert out.exists()

    x_positions = [ax._ep_header_texts[0].get_position()[0] for ax in axes]
    assert np.allclose(x_positions, x_positions[0], atol=1e-4)

    with Image.open(out) as img:
        assert round(img.info["dpi"][0]) == 300


def test_normalized_stacked_bar_caps_ticks_and_orders_legend():
    ep = FolioPlots()
    df = pd.DataFrame({
        "trim": ["T1", "T1", "T1", "T2", "T2", "T2"],
        "canal": ["Parceiros", "Pago", "Organico", "Parceiros", "Pago", "Organico"],
        "val": [20, 30, 50, 10, 40, 50],
    })
    fig, ax = ep.figure()
    ep.bar(ax, df, x="trim", y="val", hue="canal", stacked=True, normalize=True, main="Organico", second="Pago")
    ep.legend(ax, kind="pct", decimals=0)
    fig.canvas.draw()

    assert max(ax.get_yticks()) <= 100
    leg_labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert leg_labels == ["Organico", "Pago", "Parceiros"]


def test_executive_rounded_board_end_to_end_zero_warnings(tmp_path):
    rng = np.random.default_rng(123)
    df = pd.DataFrame({
        "mes": np.tile(["Jan", "Fev", "Mar", "Abr", "Mai", "Jun"], 3),
        "grupo": np.repeat(["Pro", "Core", "Base"], 6),
        "valor": rng.uniform(50, 200, 18),
    })

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ep = FolioPlots(rounded=True, pt_br=True)
        fig, axes = ep.board(
            [3, 1, 2],
            height_ratios=[0.42, 1.1, 1.0],
            title="Board Executivo",
            subtitle="Teste completo com cards e cantos arredondados",
            kicker="E2E",
        )
        ep.card(axes[0], 1_500_000, label="Receita", delta="+15%", subtitle="YoY", kind="compacto", decimals=1)
        ep.card(axes[1], "32,5%", label="Margem", delta="+1,2 pp", color="second")
        ep.card(axes[2], 980, label="Clientes", delta="+42", kind="num", decimals=0)
        ep.grid(axes[3], "y")
        ep.lineplot(axes[3], df, x="mes", y="valor", hue="grupo", main="Pro", second="Core", area=True)
        ep.header(axes[3], "Serie", "Multiplas linhas")
        ep.bar(axes[4], ["A", "B", "C"], [40, 85, 60], main="B")
        ep.legend(axes[4], kind="moeda", decimals=0)
        ep.header(axes[4], "Barras", "Destaque em B")
        ep.donut(axes[5], ["Pro", "Core", "Base"], [55, 30, 15], main="Pro", center_text="100%")
        ep.header(axes[5], "Rosca", "Participacao")
        ep.footer(fig, source="Suite de Testes")
        out = ep.save(fig, tmp_path / "exec.png", close=True)

    assert out.exists()
    # 3 paineis de grafico recebem card arredondado; os 3 ep.card() nao recebem borda duplicada
    assert len(fig._ep_panel_card_artists) == 3
    bad = [w for w in caught if issubclass(w.category, (UserWarning, FutureWarning, DeprecationWarning))]
    assert len(bad) == 0, [str(w.message) for w in bad]


def test_all_presets_save_png_and_svg_zero_warnings(tmp_path):
    rng = np.random.default_rng(321)
    for preset_name in ("times", "blue", "ml", "amil", "amil-dark"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fp = FolioPlots(preset_name, pt_br=True)
            fig, axes = fp.board(
                [2, 2],
                height_ratios=[0.42, 1.0],
                title=f"Preset {preset_name}",
                subtitle="Validação visual automatizada",
                kicker=preset_name,
            )
            fp.card(axes[0], "94,8%", label="Score", delta="+4,2 pp")
            fp.card(axes[1], 1280, label="Amostras", delta="+120", kind="num", decimals=0, color="second")
            fp.grid(axes[2], "both")
            fp.bar(axes[2], ["A", "B", "C", "D"], [18, 42, 29, 15], main="B", second="C")
            fp.legend(axes[2], decimals=0)
            fp.header(axes[2], "Comparativo", "Destaque principal e secundário", kicker="BARRAS")
            fp.contour(
                axes[3],
                func=lambda X, Y: 0.3 * (X**2 + Y**2) + 0.4 * np.sin(X) * np.cos(Y),
                path=(np.linspace(-2, 0, 8), np.linspace(1.8, 0, 8)),
                resolution=40,
            )
            fp.header(axes[3], "Paisagem 2D", "Contorno com trajetória", kicker="CONTORNO")
            fp.footer(fig, source="Suite Automatizada", right=f"Preset {preset_name}")
            out_png = fp.save(fig, tmp_path / f"{preset_name}.png")
            out_svg = fp.save(fig, tmp_path / f"{preset_name}.svg", close=True)

        assert out_png.exists() and out_png.stat().st_size > 10_000
        assert out_svg.exists() and out_svg.stat().st_size > 5_000
        bad = [w for w in caught if issubclass(w.category, (UserWarning, FutureWarning, DeprecationWarning))]
        assert len(bad) == 0, (preset_name, [str(w.message) for w in bad])


def test_pos_neg_semantic_highlighting_across_charts(tmp_path):
    import matplotlib.colors as mcolors

    fp = FolioPlots("amil", pt_br=True)
    fig, axes = fp.figure.board((2, 2), title="Teste pos/neg", kicker="SEMÂNTICA")

    # 1) Bar com valores positivos e negativos usando pos=True, neg=True
    fp.plots.bar(axes[0, 0], ["A", "B", "C"], [15.0, -8.0, 22.0], pos=True, neg=True)
    fp.elements.legend(axes[0, 0], decimals=0)
    bar_hexes = [mcolors.to_hex(p.get_facecolor()[:3]).upper() for p in axes[0, 0].patches]
    assert bar_hexes == [fp.POS, fp.NEG, fp.POS]

    # 2) Dumbbell com subida (pos) e queda (neg) automaticos
    fp.plots.dumbbell(
        axes[0, 1],
        {"Subiu": (40, 68), "Caiu": (72, 35), "Estável": (50, 50)},
        pos=True,
        neg=True,
        style="dot",
    )

    # 3) Lineplot multi-serie com subida/queda automaticos
    df_ln = pd.DataFrame({
        "mes": ["Jan", "Fev", "Mar", "Jan", "Fev", "Mar"],
        "serie": ["Alta", "Alta", "Alta", "Queda", "Queda", "Queda"],
        "val": [10, 18, 28, 30, 22, 12],
    })
    fp.plots.lineplot(axes[1, 0], df_ln, x="mes", y="val", hue="serie", pos=True, neg=True, direct_values=True)

    # 4) Lollipop com selecao por nome (pos="B", neg="C")
    fp.plots.lollipop(axes[1, 1], {"A": 10, "B": 25, "C": 6}, pos="B", neg="C", orient="h")
    fp.elements.legend(axes[1, 1], decimals=0)

    out = fp.figure.save(fig, tmp_path / "pos_neg.png", close=True)
    assert out.exists() and out.stat().st_size > 10_000


def test_unified_outer_rails_and_row_header_alignment(tmp_path):
    """Board header, divisoria, linha de KPI cards, cabecalhos e rodape compartilham exatamente os mesmos trilhos."""
    fp = FolioPlots("amil", pt_br=True)
    fig, axes = fp.figure.board(
        [3, 2],
        height_ratios=[0.38, 1.0],
        figsize=(14.0, 8.2),
        title="Alinhamento Unificado",
        subtitle="Todos os elementos nos mesmos trilhos",
        kicker="GRADE",
    )
    fp.plots.card(axes[0], "1,09 mi", label="Volume", delta="+8,4%", subtitle="mensal")
    fp.plots.card(axes[1], "R$ 68 mi", label="Valor", delta="-3,1%", subtitle="risco", color="second")
    fp.plots.card(axes[2], "63,4%", label="Taxa", delta="+4,2 pp", subtitle="media", pos=True)

    corr = pd.DataFrame([[1.0, 0.6], [0.6, 1.0]], index=["A", "B"], columns=["A", "B"])
    fp.plots.heatmap(axes[3], corr, triangular=True)
    fp.elements.header(axes[3], "Heatmap", "Subtitulo esquerdo", kicker="ESQ")

    gantt_df = pd.DataFrame({"tarefa": ["Fase 1", "Fase 2"], "inicio": [0, 3], "fim": [4, 8]})
    fp.plots.gantt(axes[4], gantt_df, task="tarefa", start="inicio", end="fim", top_axis=True)
    fp.elements.header(axes[4], "Gantt", "Subtitulo direito", kicker="DIR")

    fp.elements.footer(fig, source="Teste", right="Amil")
    out = fp.figure.save(fig, tmp_path / "aligned_rails.png")
    assert out.exists()

    # 1. Cabecalhos da mesma linha (heatmap + gantt com top_axis) na mesma baseline Y
    assert np.isclose(
        axes[3]._ep_header_texts[0].get_position()[1],
        axes[4]._ep_header_texts[0].get_position()[1],
        atol=1e-4,
    )

    # 2. Linha divisoria do topo e linha do rodape com exatamente o mesmo [x0, x1]
    bh_rule = fig._ep_board_header_artists[0]
    ft_rule = fig._ep_footer_artists[0]
    assert np.allclose(bh_rule.get_xdata(), ft_rule.get_xdata(), atol=1e-4)

    # 3. KPI cards da linha inteira alinhados exatamente ao trilho esquerdo e direito do board
    dpi = float(fig.dpi)
    left_card_x0 = axes[0]._ep_metric_card_box_px[0]
    right_card_x1 = axes[2]._ep_metric_card_box_px[2]
    rail_x0 = float(fig.transFigure.transform((bh_rule.get_xdata()[0], 0.0))[0])
    rail_x1 = float(fig.transFigure.transform((bh_rule.get_xdata()[1], 0.0))[0])
    assert abs(left_card_x0 - rail_x0) < dpi * 0.02
    assert abs(right_card_x1 - rail_x1) < dpi * 0.02
    fp.figure.close(fig)


def test_apple_continuous_squircle_geometry_and_proportions():
    """Cantos continuos estilo Apple (G2 squircle) geram curvas cubicas suaves e raios proporcionais."""
    from matplotlib.path import Path as MplPath
    from folioplots.shapes import APPLE_SMOOTHING, build_continuous_rounded_path, proportional_radius

    assert proportional_radius(10.0, 20.0, 120.0, role="bar") <= 20.0 * 0.34 + 1e-9
    assert proportional_radius(14.0, 200.0, 100.0, role="panel") <= 100.0 * 0.16 + 1e-9
    assert np.isclose(proportional_radius(99.0, 60.0, 6.0, role="pill"), 3.0)

    path = build_continuous_rounded_path(0.0, 0.0, 120.0, 60.0, 12.0, smoothing=APPLE_SMOOTHING)
    # 4 cantos x 3 segmentos cubicos (9 pontos CURVE4 cada) = 36 codigos CURVE4
    assert int(np.sum(path.codes == MplPath.CURVE4)) == 36
    assert path.vertices[:, 0].min() >= -1e-9 and path.vertices[:, 0].max() <= 120.0 + 1e-9
    assert path.vertices[:, 1].min() >= -1e-9 and path.vertices[:, 1].max() <= 60.0 + 1e-9


def test_deferred_chrome_avoids_redundant_canvas_draws(tmp_path, monkeypatch):
    """Board de 6 paineis deve evitar redesenhos redundantes (<= 2 draws completos ate salvar)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    calls = 0
    orig_draw = FigureCanvasAgg.draw

    def _counted_draw(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_draw(self, *args, **kwargs)

    monkeypatch.setattr(FigureCanvasAgg, "draw", _counted_draw)

    rng = np.random.default_rng(11)
    df = pd.DataFrame({
        "mes": np.tile(["Jan", "Fev", "Mar", "Abr"], 10),
        "reg": rng.choice(["A", "B", "C"], size=40),
        "x": rng.normal(50, 10, size=40),
        "y": rng.normal(80, 15, size=40),
    })
    fp = FolioPlots("amil", pt_br=True, rounded=True)
    fig, axes = fp.figure.board([3, 3], height_ratios=[0.38, 1.0], title="Fast", subtitle="Zero redraws", kicker="PERF")
    fp.plots.card(axes[0], "1,2 mi", label="K1", delta="+5%")
    fp.plots.card(axes[1], "R$ 40 mi", label="K2", delta="-2%")
    fp.plots.card(axes[2], "71%", label="K3", delta="+3 pp")
    fp.plots.bar(axes[3], df, "reg", "y", main="A", rounded=True)
    fp.plots.scatterplot(axes[4], df, "x", "y", hue="reg", main="A", ellipse=0.90)
    fp.plots.lineplot(axes[5], df, "mes", "y", hue="reg", main="A", direct_values=True)
    fp.elements.header(axes[3], "H1", "S1", kicker="K1")
    fp.elements.header(axes[4], "H2", "S2", kicker="K2")
    fp.elements.header(axes[5], "H3", "S3", kicker="K3")
    fp.elements.footer(fig, source="Bench", right="Amil")
    # Antes de salvar/exibir, zero rasterizacoes completas devem ter ocorrido
    assert calls == 0
    out = fp.figure.save(fig, tmp_path / "fast_board.png", close=True)
    assert out.exists()
    assert calls <= 2
