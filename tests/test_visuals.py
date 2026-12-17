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
