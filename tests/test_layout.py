"""Testes de figura unica (`figure`), boards (`board`), espacamento padrao e paineis arredondados."""

from PIL import Image
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from folioplots import FolioPlots


def test_figure_is_single_chart_only():
    ep = FolioPlots()

    fig, ax = ep.figure()
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert len(fig.axes) == 1
    assert fig.dpi == 300

    # Modo arredondado na figura unica
    fig_r, ax_r = ep.figure(rounded=True, radius=12.0)
    assert fig_r._ep_panel_cards is True
    assert ax_r._ep_panel_rounded is True
    assert ax_r._ep_panel_radius == 12.0


def test_board_all_layout_modes_and_generous_spacing():
    ep = FolioPlots()

    # Horizontal e vertical com espacamento amplo padrao
    fig_h, ax_bh = ep.board(3, orient="h", title="Horizontal")
    assert ax_bh.shape == (3,)
    gap_h = ax_bh[1].get_position().x0 - ax_bh[0].get_position().x1
    assert gap_h * fig_h.get_figwidth() >= 1.1  # Espacamento fisico real entre subplots

    fig_v, ax_bv = ep.board(3, orient="v", title="Vertical")
    assert ax_bv.shape == (3,)
    gap_v = ax_bv[0].get_position().y0 - ax_bv[1].get_position().y1
    assert gap_v * fig_v.get_figheight() >= 1.3

    # Grade 2D por tupla
    _, ax_grid = ep.board((2, 3), title="Grade 2x3")
    assert ax_grid.shape == (2, 3)

    # Bento assimetrico vertical: 1 largo em cima, 2 embaixo
    _, ax_bento_v = ep.board([1, 2], title="Bento Vertical", subtitle="Subtitulo", kicker="RESUMO")
    assert ax_bento_v.shape == (3,)
    pos_top = ax_bento_v[0].get_position()
    pos_bl = ax_bento_v[1].get_position()
    pos_br = ax_bento_v[2].get_position()
    assert pos_top.width > pos_bl.width * 1.5
    assert pos_top.y0 > pos_bl.y1
    assert pos_bl.x1 < pos_br.x0

    # Bento assimetrico horizontal: 1 alto na esquerda, 2 empilhados na direita
    _, ax_bento_h = ep.board([1, 2], orient="h", title="Bento Horizontal")
    assert ax_bento_h.shape == (3,)
    pos_l = ax_bento_h[0].get_position()
    pos_tr = ax_bento_h[1].get_position()
    pos_br2 = ax_bento_h[2].get_position()
    assert pos_l.height > pos_tr.height * 1.5
    assert pos_l.x1 < pos_tr.x0
    assert pos_tr.y0 > pos_br2.y1

    # Bento executivo [3, 1, 2] com bordas arredondadas
    fig_exec, ax_exec = ep.board([3, 1, 2], height_ratios=[0.42, 1.1, 1.0], rounded=True)
    assert ax_exec.shape == (6,)
    assert fig_exec._ep_panel_cards is True

    # Mosaico nomeado (lista 2D e ASCII)
    _, ax_mos = ep.board([["hero", "hero"], ["esq", "dir"]], title="Mosaico")
    assert set(ax_mos.keys()) == {"hero", "esq", "dir"}
    assert ax_mos["hero"].get_position().width > ax_mos["esq"].get_position().width * 1.5

    _, ax_ascii = ep.board("AA\nBC")
    assert set(ax_ascii.keys()) == {"A", "B", "C"}


def test_board_rounded_cards_header_footer_save_max_dpi(tmp_path):
    ep = FolioPlots(pt_br=True, rounded=True)
    fig, axes = ep.board([1, 2], title="Relatorio Editorial", subtitle="Visao do trimestre", kicker="EXECUTIVO")
    ep.lineplot(axes[0], ["Jan", "Fev", "Mar", "Abr"], [10, 14, 13, 19], area=True)
    assert ep.header(axes[0], "Tendencia", "Evolucao mensal", kicker="SERIE") is axes[0]
    ep.bar(axes[1], ["N", "S", "L"], [40, 80, 55], main="S")
    ep.legend(axes[1], kind="moeda", decimals=0)
    ep.header(axes[1], "Regioes", "Sul lidera")
    ep.donut(axes[2], ["A", "B", "C"], [50, 30, 20], main="A", center_text="100%")
    ep.header(axes[2], "Composicao", "Participacao")

    ret_footer = ep.footer(fig, source="Base Interna", note="Valores em mil")
    assert ret_footer is None
    # Tambem aceita `ax` diretamente sem duplicar retorno de Figure em notebooks
    assert ep.footer(axes[0], source="Base Interna", note="Valores em mil") is None
    assert ep.board_header(axes[0], "Relatorio Editorial", "Visao do trimestre", kicker="EXECUTIVO") is None

    out_png = ep.save(axes[0], tmp_path / "subdir" / "board.png")
    assert out_png.exists()
    assert len(fig._ep_panel_card_artists) == 3

    with Image.open(out_png) as img:
        w, h = img.size
        dpi_meta = img.info.get("dpi", (0, 0))
        assert w > 2500
        assert h > 2000
        assert round(dpi_meta[0]) == 300
        assert round(dpi_meta[1]) == 300

    out_svg = ep.save(fig, tmp_path / "board.svg", close=True)
    assert out_svg.exists()
    assert out_svg.stat().st_size > 1000


def test_invalid_layout_arguments():
    ep = FolioPlots()
    with pytest.raises(ValueError):
        ep.board(0)
    with pytest.raises(ValueError):
        ep.board((2, 2), orient="h")
    with pytest.raises(ValueError):
        ep.board(2, orient="diagonal")
    with pytest.raises(ValueError):
        ep.board([1, 0])
    with pytest.raises(ValueError):
        ep.board({"bad": 1})  # type: ignore[arg-type]
