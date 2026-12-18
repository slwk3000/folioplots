"""elements.py - Classe `Elements` (`fp.elements`): cabecalhos, rodape, grades, eixos, legendas, anotacoes e faixas."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import AutoMinorLocator, FuncFormatter
from scipy.interpolate import PchipInterpolator

from .layout import normalize_orient
from .shapes import APPLE_SMOOTHING, ContinuousRoundedRect, make_inch_squircle_patch
from .theme import blend_colors, contrast_text_color

if TYPE_CHECKING:
    from .core import FolioPlots


class Elements:
    """Elementos de acabamento, leitura guiada, eixos e anotacoes para graficos e boards.

    Padrao consistente de construcao:
    - Elementos de eixo (`header`, `grid`, `labels`, `limits`, `ticks`, `scale`, `invert`,
      `format`, `legend`, `line`, `emphasis`, `interval`) recebem `ax` e retornam `ax`.
    - Elementos de figura (`board_header`, `footer`) aceitam `fig` ou `ax` e retornam `None`.
    """

    def __init__(self, ctx: FolioPlots) -> None:
        self._ctx = ctx

    def __repr__(self) -> str:
        return f"Elements(preset={self._ctx.preset!r})"

    # ------------------------------------------------------------------
    # Chrome interno (motor unificado de alinhamento, cards, rodape e textura)
    # ------------------------------------------------------------------

    def _get_renderer(self, fig: Figure, renderer: Any = None) -> Any:
        """Obtem o renderer do canvas sem disparar rasterizacao completa desnecessaria."""
        if renderer is not None:
            return renderer
        canvas = fig.canvas
        if hasattr(canvas, "get_renderer"):
            try:
                return canvas.get_renderer()
            except Exception:
                pass
        canvas.draw()
        return canvas.get_renderer()

    def _mark_chrome_dirty(self, fig: Figure) -> None:
        """Agenda realinhamento automatico unico antes do proximo draw / tightbbox / save."""
        fig._ep_chrome_dirty = True
        self._ensure_chrome_hooks(fig)

    def _ensure_chrome_hooks(self, fig: Figure) -> None:
        """Instala hooks leves em `fig.get_tightbbox` e `fig.draw` uma unica vez por figura."""
        if getattr(fig, "_ep_chrome_hooks_installed", False):
            return
        fig._ep_chrome_hooks_installed = True
        elements_ref = self
        orig_get_tightbbox = fig.get_tightbbox
        orig_draw = fig.draw

        def _hooked_get_tightbbox(renderer: Any = None, *args: Any, **kwargs: Any) -> Any:
            if getattr(fig, "_ep_chrome_dirty", False) and not getattr(fig, "_ep_in_chrome_refresh", False):
                elements_ref._refresh_board_chrome(fig, renderer=renderer)
            return orig_get_tightbbox(renderer, *args, **kwargs)

        def _hooked_draw(renderer: Any, *args: Any, **kwargs: Any) -> Any:
            if getattr(fig, "_ep_chrome_dirty", False) and not getattr(fig, "_ep_in_chrome_refresh", False):
                elements_ref._refresh_board_chrome(fig, renderer=renderer)
            return orig_draw(renderer, *args, **kwargs)

        fig.get_tightbbox = _hooked_get_tightbbox  # type: ignore[method-assign]
        fig.draw = _hooked_draw  # type: ignore[method-assign]

    @staticmethod
    def _is_colorbar_axis(ax: Axes) -> bool:
        return (ax.get_label() == "<colorbar>") or (getattr(ax, "_colorbar", None) is not None)

    @staticmethod
    def _axis_slot_pos(fig: Figure, ax: Axes):
        if hasattr(ax, "get_subplotspec") and ax.get_subplotspec() is not None:
            return ax.get_subplotspec().get_position(fig)
        return ax.get_position()

    def _refresh_board_chrome(self, fig: Figure, *, renderer: Any = None) -> None:
        """Alinha em passagem unica cabecalhos, cards KPI, paineis arredondados, divisoria, rodape e textura."""
        if getattr(fig, "_ep_in_chrome_refresh", False):
            return
        fig._ep_in_chrome_refresh = True
        try:
            rend = self._get_renderer(fig, renderer)
            dpi = float(fig.dpi)
            vis_axes = [ax for ax in fig.axes if ax.get_visible()]
            if not vis_axes:
                return

            cbar_axes = [ax for ax in vis_axes if self._is_colorbar_axis(ax)]
            card_axes = [
                ax for ax in vis_axes
                if getattr(ax, "_ep_is_card_panel", False) and ax not in cbar_axes
            ]
            plot_axes = [ax for ax in vis_axes if ax not in card_axes and ax not in cbar_axes]

            # Fase 1: Mede cada eixo UMA unica vez sem rasterizar pixels
            slot_pos_map: dict[Axes, Any] = {}
            slot_px_map: dict[Axes, tuple[float, float, float, float]] = {}
            ab_map: dict[Axes, Any] = {}
            tb_map: dict[Axes, Any] = {}

            for ax in vis_axes:
                if hasattr(ax, "apply_aspect"):
                    try:
                        ax.apply_aspect()
                    except Exception:
                        pass
                s_pos = self._axis_slot_pos(fig, ax)
                slot_pos_map[ax] = s_pos
                p0 = fig.transFigure.transform((s_pos.x0, s_pos.y0))
                p1 = fig.transFigure.transform((s_pos.x1, s_pos.y1))
                slot_px_map[ax] = (float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))
                ab = ax.get_window_extent(rend)
                tb = ax.get_tightbbox(rend)
                ab_map[ax] = ab
                tb_map[ax] = tb if tb is not None else ab

            # Associa cada colorbar ao eixo de grafico mais proximo a esquerda
            cbar_owner: dict[Axes, list[Axes]] = {ax: [] for ax in plot_axes}
            for cb_ax in cbar_axes:
                cb_ab = ab_map[cb_ax]
                cb_ymid = 0.5 * (cb_ab.y0 + cb_ab.y1)
                best_owner: Axes | None = None
                best_dist = float("inf")
                for p_ax in plot_axes:
                    p_ab = ab_map[p_ax]
                    if p_ab.y0 - 40.0 <= cb_ymid <= p_ab.y1 + 40.0 and cb_ab.x0 >= p_ab.x0:
                        dist = abs(cb_ab.x0 - p_ab.x1)
                        if dist < best_dist:
                            best_dist = dist
                            best_owner = p_ax
                if best_owner is not None:
                    cbar_owner[best_owner].append(cb_ax)

            # Fase 2: Cabecalhos de painel alinhados por coluna (mesmo x0) e por linha (mesmo y1)
            for ax in plot_axes:
                h_spec = getattr(ax, "_ep_header_spec", None)
                if h_spec is None:
                    continue
                s_pos = slot_pos_map[ax]
                same_col = [o for o in plot_axes if abs(slot_pos_map[o].x0 - s_pos.x0) < 0.02] or [ax]
                col_x0_px = min(
                    min(tb_map[o].x0, ab_map[o].x0, slot_px_map[o][0])
                    for o in same_col
                )

                same_row = [o for o in plot_axes if abs(slot_pos_map[o].y1 - s_pos.y1) < 0.02] or [ax]
                row_y1_candidates: list[float] = []
                for o in same_row:
                    y_top = max(ab_map[o].y1, slot_px_map[o][3])
                    if o.xaxis.get_ticks_position() == "top":
                        y_top = max(y_top, tb_map[o].y1)
                    row_y1_candidates.append(y_top)
                row_y1_px = max(row_y1_candidates)

                self._draw_axis_header(
                    ax,
                    **h_spec,
                    renderer=rend,
                    x0_px_override=col_x0_px,
                    y1_px_override=row_y1_px,
                )

            # Mede bboxes dos textos de cabecalho recem-posicionados
            header_ext_map: dict[Axes, list[Any]] = {}
            for ax in plot_axes:
                header_ext_map[ax] = [
                    t.get_window_extent(rend)
                    for t in getattr(ax, "_ep_header_texts", [])
                ]

            # Fase 3: Paineis arredondados (`rounded=True`) com grade Apple Bento (alinhados por linha e coluna)
            fig._ep_panel_card_boxes_px = {}
            if getattr(fig, "_ep_panel_cards", False):
                self._draw_panel_cards(
                    fig,
                    renderer=rend,
                    plot_axes=plot_axes,
                    slot_pos_map=slot_pos_map,
                    slot_px_map=slot_px_map,
                    ab_map=ab_map,
                    tb_map=tb_map,
                    header_ext_map=header_ext_map,
                    cbar_owner=cbar_owner,
                )
            else:
                old_pc = getattr(fig, "_ep_panel_card_artists", [])
                if old_pc:
                    self._ctx._remove_artists(old_pc)
                    fig._ep_panel_card_artists = []

            # Fase 4: Cards KPI alinhados aos trilhos reais [plot_rail_x0, plot_rail_x1] do board
            panel_boxes = list(getattr(fig, "_ep_panel_card_boxes_px", {}).values())
            plot_x0_cands: list[float] = [cb[0] for cb in panel_boxes]
            plot_x1_cands: list[float] = [cb[2] for cb in panel_boxes]
            for ax in plot_axes:
                plot_x0_cands.extend([tb_map[ax].x0, ab_map[ax].x0, slot_px_map[ax][0]])
                plot_x1_cands.extend([tb_map[ax].x1, ab_map[ax].x1, slot_px_map[ax][2]])
                for hb in header_ext_map.get(ax, []):
                    plot_x0_cands.append(hb.x0)
                    plot_x1_cands.append(hb.x1)
            for cb_ax in cbar_axes:
                plot_x1_cands.append(tb_map[cb_ax].x1)

            has_plot_rails = bool(plot_x0_cands and plot_x1_cands)
            plot_rail_x0 = min(plot_x0_cands) if has_plot_rails else 0.0
            plot_rail_x1 = max(plot_x1_cands) if has_plot_rails else 0.0

            board_slot_x0 = min(slot_pos_map[ax].x0 for ax in (plot_axes or card_axes))
            board_slot_x1 = max(slot_pos_map[ax].x1 for ax in (plot_axes or card_axes))

            # Agrupa cards KPI em linhas horizontais
            card_rows: list[list[Axes]] = []
            for c_ax in card_axes:
                c_pos = slot_pos_map[c_ax]
                placed = False
                for grp in card_rows:
                    g0 = slot_pos_map[grp[0]]
                    if abs(c_pos.y0 - g0.y0) < 0.025 and abs(c_pos.y1 - g0.y1) < 0.025:
                        grp.append(c_ax)
                        placed = True
                        break
                if not placed:
                    card_rows.append([c_ax])

            metric_card_boxes: list[tuple[float, float, float, float]] = []
            for grp in card_rows:
                grp.sort(key=lambda a: slot_pos_map[a].x0)
                row_slot_x0 = slot_pos_map[grp[0]].x0
                row_slot_x1 = slot_pos_map[grp[-1]].x1
                spans_full_board = (
                    has_plot_rails
                    and abs(row_slot_x0 - board_slot_x0) < 0.03
                    and abs(row_slot_x1 - board_slot_x1) < 0.03
                )
                row_y0_px = min(slot_px_map[a][1] for a in grp)
                row_y1_px = max(slot_px_map[a][3] for a in grp)
                row_h_in = max((row_y1_px - row_y0_px) / dpi, 1.24)
                # Garante respiro vertical minimo acima de cards de painel logo abaixo
                min_gap_px = 18.0 * (dpi / 72.0)
                below_y1s = [cb[3] for cb in panel_boxes if cb[3] <= row_y0_px + min_gap_px * 2.0]
                if below_y1s:
                    row_y0_px = max(row_y0_px, max(below_y1s) + min_gap_px)
                row_y0_in = row_y0_px / dpi

                if spans_full_board and plot_rail_x1 > plot_rail_x0 + 20.0:
                    gap_px = 18.0 * (dpi / 72.0) if len(grp) > 1 else 0.0
                    avail_w_px = max((plot_rail_x1 - plot_rail_x0) - gap_px * (len(grp) - 1), 40.0)
                    w_weights = [max(slot_pos_map[a].width, 0.05) for a in grp]
                    w_sum = sum(w_weights)
                    cur_x_px = plot_rail_x0
                    for a, wt in zip(grp, w_weights):
                        w_card_px = avail_w_px * (wt / w_sum)
                        c_spec = getattr(a, "_ep_card_spec", None)
                        if c_spec is not None:
                            box = self._ctx.plots._draw_metric_card(
                                a,
                                **c_spec,
                                renderer=rend,
                                box_in=(cur_x_px / dpi, row_y0_in, w_card_px / dpi, row_h_in),
                            )
                            metric_card_boxes.append(box)
                        cur_x_px += w_card_px + gap_px
                else:
                    for a in grp:
                        c_spec = getattr(a, "_ep_card_spec", None)
                        if c_spec is not None:
                            sx0, sy0, sx1, sy1 = slot_px_map[a]
                            box = self._ctx.plots._draw_metric_card(
                                a,
                                **c_spec,
                                renderer=rend,
                                box_in=(sx0 / dpi, row_y0_in, max((sx1 - sx0) / dpi, 0.4), row_h_in),
                            )
                            metric_card_boxes.append(box)

            # Fase 5: Trilhos externos canonicos [outer_x0, outer_x1, outer_y0, outer_y1] compartilhados
            # por board_header, linha divisoria, rodape e moldura da folha
            all_x0: list[float] = list(plot_x0_cands) + [b[0] for b in metric_card_boxes]
            all_x1: list[float] = list(plot_x1_cands) + [b[2] for b in metric_card_boxes]
            all_y0: list[float] = (
                [tb_map[ax].y0 for ax in plot_axes]
                + [tb_map[ax].y0 for ax in cbar_axes]
                + [cb[1] for cb in panel_boxes]
                + [b[1] for b in metric_card_boxes]
            )
            all_y1: list[float] = (
                [ab_map[ax].y1 for ax in plot_axes]
                + [slot_px_map[ax][3] for ax in plot_axes]
                + [hb.y1 for ax in plot_axes for hb in header_ext_map.get(ax, [])]
                + [cb[3] for cb in panel_boxes]
                + [b[3] for b in metric_card_boxes]
            )
            if not all_x0:
                all_x0 = [slot_px_map[ax][0] for ax in vis_axes]
            if not all_x1:
                all_x1 = [slot_px_map[ax][2] for ax in vis_axes]
            if not all_y0:
                all_y0 = [slot_px_map[ax][1] for ax in vis_axes]
            if not all_y1:
                all_y1 = [slot_px_map[ax][3] for ax in vis_axes]

            outer_x0 = min(all_x0)
            outer_x1 = max(all_x1)
            outer_y0 = min(all_y0)
            outer_y1 = max(all_y1)

            bh_spec = getattr(fig, "_ep_board_header_spec", None)
            if bh_spec is not None:
                outer_x1 = self._draw_board_header(
                    fig,
                    **bh_spec,
                    renderer=rend,
                    rails_px=(outer_x0, outer_x1, outer_y1),
                )

            ft_spec = getattr(fig, "_ep_footer_spec", None)
            if ft_spec is not None:
                self._draw_footer(
                    fig,
                    **ft_spec,
                    renderer=rend,
                    rails_px=(outer_x0, outer_x1, outer_y0),
                )

            self._draw_sheet_backdrop(fig, renderer=rend, tb_map=tb_map, header_ext_map=header_ext_map)
        finally:
            fig._ep_in_chrome_refresh = False
            fig._ep_chrome_dirty = False

    def _draw_panel_cards(
        self,
        fig: Figure,
        *,
        renderer: Any = None,
        plot_axes: list[Axes] | None = None,
        slot_pos_map: dict[Axes, Any] | None = None,
        slot_px_map: dict[Axes, tuple[float, float, float, float]] | None = None,
        ab_map: dict[Axes, Any] | None = None,
        tb_map: dict[Axes, Any] | None = None,
        header_ext_map: dict[Axes, list[Any]] | None = None,
        cbar_owner: dict[Axes, list[Axes]] | None = None,
    ) -> None:
        """Envolve cada painel grafico em um card Apple squircle alinhado em grade (linhas e colunas)."""
        c = self._ctx
        old = getattr(fig, "_ep_panel_card_artists", [])
        c._remove_artists(old)
        fig._ep_panel_card_artists = []
        fig._ep_panel_card_boxes_px = {}

        if plot_axes is None:
            plot_axes = [
                ax
                for ax in fig.axes
                if ax.get_visible()
                and not getattr(ax, "_ep_is_card_panel", False)
                and not self._is_colorbar_axis(ax)
            ]
        target_axes = [ax for ax in plot_axes if getattr(ax, "_ep_panel_rounded", False)]
        if not target_axes:
            return

        rend = self._get_renderer(fig, renderer)
        dpi = float(fig.dpi)
        pad_x = 18.0 * (dpi / 72.0)
        pad_top = 16.0 * (dpi / 72.0)
        pad_bot = 18.0 * (dpi / 72.0)

        s_pos_map = slot_pos_map or {ax: self._axis_slot_pos(fig, ax) for ax in target_axes}
        raw_boxes: dict[Axes, list[float]] = {}
        for ax in target_axes:
            tb = tb_map[ax] if (tb_map and ax in tb_map) else ax.get_tightbbox(rend)
            ab = ab_map[ax] if (ab_map and ax in ab_map) else ax.get_window_extent(rend)
            if slot_px_map and ax in slot_px_map:
                slot_x0, _, slot_x1, _ = slot_px_map[ax]
            else:
                s_pos = s_pos_map[ax]
                s_p0 = fig.transFigure.transform((s_pos.x0, s_pos.y0))
                s_p1 = fig.transFigure.transform((s_pos.x1, s_pos.y1))
                slot_x0, slot_x1 = float(s_p0[0]), float(s_p1[0])
            x0 = min(tb.x0, ab.x0, slot_x0)
            x1 = max(tb.x1, ab.x1, slot_x1)
            y0 = min(tb.y0, ab.y0)
            y1 = max(tb.y1, ab.y1)
            h_boxes = (
                header_ext_map[ax]
                if (header_ext_map and ax in header_ext_map)
                else [t.get_window_extent(rend) for t in getattr(ax, "_ep_header_texts", [])]
            )
            for hb in h_boxes:
                x0 = min(x0, hb.x0)
                x1 = max(x1, hb.x1)
                y1 = max(y1, hb.y1)
            for cb_ax in (cbar_owner.get(ax, []) if cbar_owner else []):
                cb_tb = tb_map[cb_ax] if (tb_map and cb_ax in tb_map) else cb_ax.get_tightbbox(rend)
                x1 = max(x1, cb_tb.x1)
                y0 = min(y0, cb_tb.y0)
                y1 = max(y1, cb_tb.y1)
            raw_boxes[ax] = [x0 - pad_x, y0 - pad_bot, x1 + pad_x, y1 + pad_top]

        # Alinhamento vertical por linha (mesmo topo e mesma base)
        rows: list[list[Axes]] = []
        for ax in target_axes:
            pos = s_pos_map[ax]
            placed = False
            for grp in rows:
                p0 = s_pos_map[grp[0]]
                if abs(pos.y0 - p0.y0) < 0.02 and abs(pos.y1 - p0.y1) < 0.02:
                    grp.append(ax)
                    placed = True
                    break
            if not placed:
                rows.append([ax])

        # Alinhamento horizontal por bordas de coluna (mesma borda esquerda / direita)
        left_groups: list[list[Axes]] = []
        right_groups: list[list[Axes]] = []
        for ax in target_axes:
            pos = s_pos_map[ax]
            placed_l = False
            for grp in left_groups:
                if abs(pos.x0 - s_pos_map[grp[0]].x0) < 0.02:
                    grp.append(ax)
                    placed_l = True
                    break
            if not placed_l:
                left_groups.append([ax])
            placed_r = False
            for grp in right_groups:
                if abs(pos.x1 - s_pos_map[grp[0]].x1) < 0.02:
                    grp.append(ax)
                    placed_r = True
                    break
            if not placed_r:
                right_groups.append([ax])

        for grp in left_groups:
            col_x0 = min(raw_boxes[a][0] for a in grp)
            for a in grp:
                raw_boxes[a][0] = col_x0
        for grp in right_groups:
            col_x1 = max(raw_boxes[a][2] for a in grp)
            for a in grp:
                raw_boxes[a][2] = col_x1

        min_gutter = 18.0 * (dpi / 72.0)
        for grp in rows:
            grp.sort(key=lambda a: s_pos_map[a].x0)
            row_y0 = min(raw_boxes[a][1] for a in grp)
            row_y1 = max(raw_boxes[a][3] for a in grp)
            for a in grp:
                raw_boxes[a][1] = row_y0
                raw_boxes[a][3] = row_y1
            for left_ax, right_ax in zip(grp[:-1], grp[1:]):
                b_l = raw_boxes[left_ax]
                b_r = raw_boxes[right_ax]
                overlap = (b_l[2] + min_gutter) - b_r[0]
                if overlap > 0:
                    b_l[2] -= overlap * 0.5
                    b_r[0] += overlap * 0.5

        # Garante respiro vertical minimo entre linhas de cards
        rows.sort(key=lambda grp: s_pos_map[grp[0]].y0, reverse=True)
        for top_grp, bot_grp in zip(rows[:-1], rows[1:]):
            top_y0 = min(raw_boxes[a][1] for a in top_grp)
            bot_y1 = max(raw_boxes[a][3] for a in bot_grp)
            v_overlap = (bot_y1 + min_gutter) - top_y0
            if v_overlap > 0:
                for a in top_grp:
                    raw_boxes[a][1] += v_overlap * 0.5
                for a in bot_grp:
                    raw_boxes[a][3] -= v_overlap * 0.5

        artists: list[Any] = []
        radius_pt = float(getattr(fig, "_ep_panel_radius", c.radius))
        eff_r_pt = 0.0 if c.preset == "blue" else max(radius_pt, 10.0)
        inch_trans = c._inch_trans(fig)
        for ax in target_axes:
            x0_px, y0_px, x1_px, y1_px = raw_boxes[ax]
            x0_in = x0_px / dpi
            y0_in = y0_px / dpi
            w_in = max((x1_px - x0_px) / dpi, 0.2)
            h_in = max((y1_px - y0_px) / dpi, 0.2)
            edge_c = "#FFFFFF" if c.preset == "blue" else c.LINE
            edge_lw = 1.15 if c.preset == "blue" else 1.0
            patch = make_inch_squircle_patch(
                x0_in,
                y0_in,
                w_in,
                h_in,
                eff_r_pt,
                role="panel",
                smoothing=APPLE_SMOOTHING,
                transform=inch_trans,
                facecolor=c.CARD,
                edgecolor=edge_c,
                linewidth=edge_lw,
                zorder=0,
                clip_on=False,
            )
            fig.add_artist(patch)
            artists.append(patch)

        fig._ep_panel_card_artists = artists
        fig._ep_panel_card_boxes_px = raw_boxes

    def _draw_axis_header(
        self,
        ax: Axes,
        *,
        title: str,
        subtitle: str = "",
        kicker: str = "",
        pad: float = 16.0,
        titlesize: float | None = None,
        renderer: Any = None,
        x0_px_override: float | None = None,
        y1_px_override: float | None = None,
    ) -> None:
        c = self._ctx
        fig = ax.figure
        old = getattr(ax, "_ep_header_texts", [])
        c._remove_artists(old)
        ax._ep_header_texts = []

        rend = self._get_renderer(fig, renderer)
        ax_box = ax.get_window_extent(rend)
        ax_pos = self._axis_slot_pos(fig, ax)

        if x0_px_override is not None:
            x0_px = float(x0_px_override)
        else:
            same_col_axes = [
                other
                for other in fig.axes
                if other.get_visible()
                and not getattr(other, "_ep_is_card_panel", False)
                and not self._is_colorbar_axis(other)
                and abs(self._axis_slot_pos(fig, other).x0 - ax_pos.x0) < 0.02
            ]
            x0_candidates: list[float] = []
            for other in (same_col_axes or [ax]):
                tb_o = other.get_tightbbox(rend)
                ab_o = other.get_window_extent(rend)
                s_o = self._axis_slot_pos(fig, other)
                slot_x0_o = float(fig.transFigure.transform((s_o.x0, s_o.y0))[0])
                x0_candidates.extend([tb_o.x0 if tb_o is not None else ab_o.x0, ab_o.x0, slot_x0_o])
            x0_px = min(x0_candidates)

        if y1_px_override is not None:
            y_top_anchor = float(y1_px_override)
        else:
            s_p1 = fig.transFigure.transform((ax_pos.x1, ax_pos.y1))
            y_top_anchor = max(ax_box.y1, float(s_p1[1]))
            if ax.xaxis.get_ticks_position() == "top":
                tb_a = ax.get_tightbbox(rend)
                if tb_a is not None:
                    y_top_anchor = max(y_top_anchor, tb_a.y1)

        fig_w_px = fig.get_window_extent(rend).width or 1.0
        x_fig, y_fig = fig.transFigure.inverted().transform((x0_px, y_top_anchor))

        if titlesize is None:
            slot_p0 = fig.transFigure.transform((ax_pos.x0, ax_pos.y0))
            slot_p1 = fig.transFigure.transform((ax_pos.x1, ax_pos.y1))
            rel_w = max(ax_box.width, float(slot_p1[0] - slot_p0[0])) / fig_w_px
            tsize = 13.0 if rel_w < 0.42 else (13.8 if rel_w < 0.62 else 15.8)
        else:
            tsize = float(titlesize)

        y_tit = pad + (17.5 if subtitle else 2.0)
        created: list[Any] = []
        sub_italic = "italic" if c.style.get("subtitle_italic", False) else "normal"
        is_blue = c.preset == "blue"

        if kicker:
            kick_txt = f"[{kicker.upper()}]" if is_blue else kicker.upper()
            kick_col = c.SECOND if is_blue else c.MAIN
            created.append(
                fig.text(
                    x_fig,
                    y_fig,
                    kick_txt,
                    transform=fig.transFigure + c._pt(fig, 0, y_tit + tsize * 1.42),
                    fontfamily=c.FONT_SUBTITLE,
                    fontsize=7.9 if tsize < 14.5 else 8.2,
                    fontweight="bold",
                    color=kick_col,
                    va="bottom",
                    ha="left",
                    parse_math=False,
                )
            )
        created.append(
            fig.text(
                x_fig,
                y_fig,
                title.upper() if is_blue else title,
                transform=fig.transFigure + c._pt(fig, 0, y_tit),
                fontfamily=c.FONT_TITLE,
                fontsize=tsize,
                fontweight="bold",
                color=c.TEXT,
                va="bottom",
                ha="left",
                parse_math=False,
            )
        )
        if subtitle:
            created.append(
                fig.text(
                    x_fig,
                    y_fig,
                    subtitle,
                    transform=fig.transFigure + c._pt(fig, 0, pad),
                    fontfamily=c.FONT_SUBTITLE,
                    fontstyle=sub_italic,
                    fontsize=9.0 if tsize < 14.5 else 9.6,
                    color=c.LABEL,
                    va="bottom",
                    ha="left",
                    parse_math=False,
                )
            )

        ax._ep_header_texts = created

    def _draw_board_header(
        self,
        fig: Figure,
        *,
        title: str,
        subtitle: str = "",
        kicker: str = "",
        divider: bool = True,
        pad: float = 18.0,
        titlesize: float = 20.5,
        renderer: Any = None,
        rails_px: tuple[float, float, float] | None = None,
    ) -> float:
        c = self._ctx
        old = getattr(fig, "_ep_board_header_artists", [])
        c._remove_artists(old)
        fig._ep_board_header_artists = []

        if not (title or subtitle or kicker):
            return rails_px[1] if rails_px is not None else 0.0

        rend = self._get_renderer(fig, renderer)
        if rails_px is not None:
            x0_px, x1_px, y_top_px = rails_px
        else:
            vis_axes = [ax for ax in fig.axes if ax.get_visible()]
            if not vis_axes:
                return 0.0
            tight_boxes = [ax.get_tightbbox(rend) for ax in vis_axes]
            ax_boxes = [ax.get_window_extent(rend) for ax in vis_axes]
            header_boxes = [
                t.get_window_extent(rend)
                for ax in vis_axes
                for t in getattr(ax, "_ep_header_texts", [])
            ]
            card_boxes = list(getattr(fig, "_ep_panel_card_boxes_px", {}).values())
            x0_px = min([b.x0 for b in tight_boxes] + [cb[0] for cb in card_boxes])
            x1_px = max([b.x1 for b in tight_boxes] + [b.x1 for b in ax_boxes] + [cb[2] for cb in card_boxes])
            y_top_px = max([b.y1 for b in ax_boxes] + [b.y1 for b in header_boxes] + [cb[3] for cb in card_boxes])

        x0_fig, y_fig = fig.transFigure.inverted().transform((x0_px, y_top_px))
        x1_fig, _ = fig.transFigure.inverted().transform((x1_px, y_top_px))

        artists: list[Any] = []
        base_pt = pad
        is_blue = c.preset == "blue"
        is_ml = c.preset == "ml"
        is_amil = c.preset in ("amil", "amil-dark")
        sub_italic = "italic" if c.style.get("subtitle_italic", False) else "normal"

        div_rules_to_sync: list[Line2D] = []
        if divider:
            rule_col = "#FFFFFF" if is_blue else c.LINE
            rule_al = 0.72 if is_blue else 1.0
            rule = Line2D(
                [x0_fig, x1_fig],
                [y_fig, y_fig],
                transform=fig.transFigure + c._pt(fig, 0, base_pt),
                color=rule_col,
                linewidth=1.2 if is_blue else 1.0,
                alpha=rule_al,
                clip_on=False,
            )
            fig.add_artist(rule)
            artists.append(rule)
            div_rules_to_sync.append(rule)
            if is_blue:
                rule2 = Line2D(
                    [x0_fig, x1_fig],
                    [y_fig, y_fig],
                    transform=fig.transFigure + c._pt(fig, 0, base_pt - 3.0),
                    color="#FFFFFF",
                    linewidth=0.5,
                    alpha=0.45,
                    clip_on=False,
                )
                fig.add_artist(rule2)
                artists.append(rule2)
                div_rules_to_sync.append(rule2)
            else:
                accent_w = min(0.09, max(0.038, (x1_fig - x0_fig) * 0.085))
                if is_ml:
                    glow_acc = Line2D(
                        [x0_fig, x0_fig + accent_w],
                        [y_fig, y_fig],
                        transform=fig.transFigure + c._pt(fig, 0, base_pt),
                        color=c.MAIN,
                        linewidth=6.5,
                        alpha=0.22,
                        solid_capstyle="butt",
                        clip_on=False,
                    )
                    fig.add_artist(glow_acc)
                    artists.append(glow_acc)
                accent = Line2D(
                    [x0_fig, x0_fig + accent_w],
                    [y_fig, y_fig],
                    transform=fig.transFigure + c._pt(fig, 0, base_pt),
                    color="#461BFF" if c.preset == "amil" else ("#7A5CFF" if c.preset == "amil-dark" else c.MAIN),
                    linewidth=3.0,
                    solid_capstyle="butt",
                    clip_on=False,
                )
                fig.add_artist(accent)
                artists.append(accent)
                if is_amil:
                    accent2 = Line2D(
                        [x0_fig + accent_w, x0_fig + accent_w * 1.50],
                        [y_fig, y_fig],
                        transform=fig.transFigure + c._pt(fig, 0, base_pt),
                        color="#00ADFF",
                        linewidth=3.0,
                        solid_capstyle="butt",
                        clip_on=False,
                    )
                    fig.add_artist(accent2)
                    artists.append(accent2)
            base_pt += 13.0

        y_tit = base_pt + (19.5 if subtitle else 2.0)

        text_artists: list[Any] = []
        if subtitle:
            t_sub = fig.text(
                x0_fig,
                y_fig,
                subtitle,
                transform=fig.transFigure + c._pt(fig, 0, base_pt),
                fontfamily=c.FONT_SUBTITLE,
                fontstyle=sub_italic,
                fontsize=10.4,
                color=c.LABEL,
                va="bottom",
                ha="left",
                parse_math=False,
            )
            artists.append(t_sub)
            text_artists.append(t_sub)

        if title:
            t_tit = fig.text(
                x0_fig,
                y_fig,
                title.upper() if is_blue else title,
                transform=fig.transFigure + c._pt(fig, 0, y_tit),
                fontfamily=c.FONT_TITLE,
                fontsize=float(titlesize),
                fontweight="bold",
                color=c.TEXT,
                va="bottom",
                ha="left",
                parse_math=False,
            )
            artists.append(t_tit)
            text_artists.append(t_tit)

        if kicker:
            y_kick = y_tit + float(titlesize) * 1.38 if title else base_pt + 16.0
            kick_txt = f"DWG // {kicker.upper()}" if is_blue else kicker.upper()
            kick_col = c.SECOND if is_blue else c.MAIN
            t_kick = fig.text(
                x0_fig,
                y_fig,
                kick_txt,
                transform=fig.transFigure + c._pt(fig, 0, y_kick),
                fontfamily=c.FONT_SUBTITLE,
                fontsize=8.6,
                fontweight="bold",
                color=kick_col,
                va="bottom",
                ha="left",
                parse_math=False,
            )
            artists.append(t_kick)
            text_artists.append(t_kick)

        # Se o titulo do board for mais largo que a area de graficos, acompanha com a linha divisoria
        max_txt_x1 = max((t.get_window_extent(rend).x1 for t in text_artists), default=x1_px)
        if max_txt_x1 > x1_px:
            x1_px = float(max_txt_x1)
            x1_fig, _ = fig.transFigure.inverted().transform((x1_px, y_top_px))
            for r_ln in div_rules_to_sync:
                r_ln.set_xdata([x0_fig, x1_fig])

        if c.preset == "times":
            y_top_rule = (y_tit + float(titlesize) * 1.38 + 15.0) if kicker else (y_tit + float(titlesize) * 1.35 + 4.0)
            top_rule = Line2D(
                [x0_fig, x1_fig],
                [y_fig, y_fig],
                transform=fig.transFigure + c._pt(fig, 0, y_top_rule),
                color=c.TEXT,
                linewidth=1.1,
                alpha=0.72,
                clip_on=False,
            )
            fig.add_artist(top_rule)
            artists.append(top_rule)

        fig._ep_board_header_artists = artists
        return x1_px

    def _draw_footer(
        self,
        fig: Figure,
        *,
        source: str = "",
        note: str = "",
        right: str = "",
        pad: float = 18.0,
        renderer: Any = None,
        rails_px: tuple[float, float, float] | None = None,
    ) -> None:
        c = self._ctx
        old = getattr(fig, "_ep_footer_artists", [])
        c._remove_artists(old)
        fig._ep_footer_artists = []

        if not source and not note and not right:
            return

        rend = self._get_renderer(fig, renderer)
        if rails_px is not None:
            x0_px, x1_px, y0_px = rails_px
        else:
            vis_axes = [ax for ax in fig.axes if ax.get_visible()]
            if not vis_axes:
                return
            boxes = [ax.get_tightbbox(rend) for ax in vis_axes]
            ax_boxes = [ax.get_window_extent(rend) for ax in vis_axes]
            card_boxes = list(getattr(fig, "_ep_panel_card_boxes_px", {}).values())
            x0_px = min([b.x0 for b in boxes] + [cb[0] for cb in card_boxes])
            x1_px = max([b.x1 for b in boxes] + [b.x1 for b in ax_boxes] + [cb[2] for cb in card_boxes])
            y0_px = min([b.y0 for b in boxes] + [cb[1] for cb in card_boxes])

        x_fig, y_fig = fig.transFigure.inverted().transform((x0_px, y0_px))
        x1_fig, _ = fig.transFigure.inverted().transform((x1_px, y0_px))

        parts = []
        if note:
            parts.append(str(note))
        if source:
            src_str = str(source)
            parts.append(src_str if src_str.lower().startswith("fonte:") else f"Fonte: {src_str}")
        text_full = "  ·  ".join(parts)

        created: list[Any] = []
        if c.style.get("footer_rule", True):
            rule_col = "#FFFFFF" if c.preset == "blue" else c.LINE
            rule_al = 0.40 if c.preset == "blue" else 0.90
            f_rule = Line2D(
                [x_fig, x1_fig],
                [y_fig, y_fig],
                transform=fig.transFigure + c._pt(fig, 0, -(pad - 6.0)),
                color=rule_col,
                linewidth=0.7,
                alpha=rule_al,
                clip_on=False,
            )
            fig.add_artist(f_rule)
            created.append(f_rule)

        if text_full:
            txt = fig.text(
                x_fig,
                y_fig,
                text_full,
                transform=fig.transFigure + c._pt(fig, 0, -pad),
                fontfamily=c.FONT_SUBTITLE,
                fontsize=8.0,
                color=c.LABEL,
                alpha=0.86,
                ha="left",
                va="top",
                parse_math=False,
            )
            created.append(txt)

        if right:
            txt_r = fig.text(
                x1_fig,
                y_fig,
                str(right),
                transform=fig.transFigure + c._pt(fig, 0, -pad),
                fontfamily=c.FONT_SUBTITLE,
                fontsize=8.0,
                color=c.LABEL,
                alpha=0.78,
                ha="right",
                va="top",
                parse_math=False,
            )
            created.append(txt_r)

        fig._ep_footer_artists = created

    def _draw_sheet_backdrop(
        self,
        fig: Figure,
        *,
        renderer: Any = None,
        tb_map: dict[Axes, Any] | None = None,
        header_ext_map: dict[Axes, list[Any]] | None = None,
    ) -> None:
        """Desenha textura de folha do preset (blueprint cianotipo, grade matematica ML ou papel jornal)."""
        c = self._ctx
        old = getattr(fig, "_ep_sheet_artists", [])
        c._remove_artists(old)
        fig._ep_sheet_artists = []

        if not getattr(fig, "_ep_texture_enabled", True):
            return
        tex = c.style.get("paper_texture", None)
        if not tex:
            return

        rend = self._get_renderer(fig, renderer)
        dpi = float(fig.dpi)
        fw, fh = fig.get_figwidth(), fig.get_figheight()

        x0_in, y0_in, x1_in, y1_in = 0.0, 0.0, fw, fh
        content_x0, content_y0, content_x1, content_y1 = fw, fh, 0.0, 0.0
        has_content = False

        def _include_bbox(bb: Any) -> None:
            nonlocal content_x0, content_y0, content_x1, content_y1, has_content
            if bb is None:
                return
            if not (np.isfinite(bb.x0) and np.isfinite(bb.y0) and np.isfinite(bb.x1) and np.isfinite(bb.y1)):
                return
            content_x0 = min(content_x0, bb.x0 / dpi)
            content_y0 = min(content_y0, bb.y0 / dpi)
            content_x1 = max(content_x1, bb.x1 / dpi)
            content_y1 = max(content_y1, bb.y1 / dpi)
            has_content = True

        for ax in fig.axes:
            if not ax.get_visible():
                continue
            tb = tb_map[ax] if (tb_map and ax in tb_map) else ax.get_tightbbox(rend)
            _include_bbox(tb)
            if header_ext_map and ax in header_ext_map:
                for hb in header_ext_map[ax]:
                    _include_bbox(hb)
            else:
                for t in getattr(ax, "_ep_header_texts", []):
                    _include_bbox(t.get_window_extent(rend))
            mc_box = getattr(ax, "_ep_metric_card_box_px", None)
            if mc_box is not None:
                content_x0 = min(content_x0, mc_box[0] / dpi)
                content_y0 = min(content_y0, mc_box[1] / dpi)
                content_x1 = max(content_x1, mc_box[2] / dpi)
                content_y1 = max(content_y1, mc_box[3] / dpi)
                has_content = True

        for cb in getattr(fig, "_ep_panel_card_boxes_px", {}).values():
            content_x0 = min(content_x0, cb[0] / dpi)
            content_y0 = min(content_y0, cb[1] / dpi)
            content_x1 = max(content_x1, cb[2] / dpi)
            content_y1 = max(content_y1, cb[3] / dpi)
            has_content = True

        for art in list(getattr(fig, "_ep_board_header_artists", [])) + list(getattr(fig, "_ep_footer_artists", [])):
            if hasattr(art, "get_window_extent"):
                _include_bbox(art.get_window_extent(rend))

        if has_content:
            pad_outer = 0.36 if tex == "blueprint_grid" else 0.28
            x0_in = min(0.0, content_x0 - pad_outer)
            y0_in = min(0.0, content_y0 - pad_outer)
            x1_in = max(fw, content_x1 + pad_outer)
            y1_in = max(fh, content_y1 + pad_outer)

        inch_trans = c._inch_trans(fig)
        artists: list[Any] = []

        if tex == "blueprint_grid":
            minor_step, major_step = 0.125, 0.50
            xs_min = np.arange(np.floor(x0_in / minor_step) * minor_step, x1_in + minor_step, minor_step)
            ys_min = np.arange(np.floor(y0_in / minor_step) * minor_step, y1_in + minor_step, minor_step)
            xs_maj = np.arange(np.floor(x0_in / major_step) * major_step, x1_in + major_step, major_step)
            ys_maj = np.arange(np.floor(y0_in / major_step) * major_step, y1_in + major_step, major_step)

            segs_minor = [[(xv, y0_in), (xv, y1_in)] for xv in xs_min] + [[(x0_in, yv), (x1_in, yv)] for yv in ys_min]
            segs_major = [[(xv, y0_in), (xv, y1_in)] for xv in xs_maj] + [[(x0_in, yv), (x1_in, yv)] for yv in ys_maj]

            lc_minor = LineCollection(
                segs_minor, transform=inch_trans, colors="#FFFFFF",
                linewidths=0.35, alpha=0.065, zorder=-10, clip_on=False,
            )
            lc_major = LineCollection(
                segs_major, transform=inch_trans, colors="#FFFFFF",
                linewidths=0.62, alpha=0.145, zorder=-9.5, clip_on=False,
            )
            fig.add_artist(lc_minor)
            fig.add_artist(lc_major)
            artists.extend([lc_minor, lc_major])

            if c.style.get("sheet_frame", False) and has_content:
                pad_f = 0.24
                fx0 = content_x0 - pad_f
                fy0 = content_y0 - pad_f
                fw_f = (content_x1 - content_x0) + 2.0 * pad_f
                fh_f = (content_y1 - content_y0) + 2.0 * pad_f
                frame = Rectangle(
                    (fx0, fy0), fw_f, fh_f,
                    transform=inch_trans, facecolor="none", edgecolor="#FFFFFF",
                    linewidth=1.35, alpha=0.78, zorder=-8, clip_on=False,
                )
                inner_frame = Rectangle(
                    (fx0 + 0.045, fy0 + 0.045), max(fw_f - 0.09, 0.1), max(fh_f - 0.09, 0.1),
                    transform=inch_trans, facecolor="none", edgecolor="#FFFFFF",
                    linewidth=0.45, alpha=0.32, zorder=-8, clip_on=False,
                )
                fig.add_artist(frame)
                fig.add_artist(inner_frame)
                artists.extend([frame, inner_frame])

        elif tex == "math_grid":
            step = 0.42
            xs_g = np.arange(np.floor(x0_in / step) * step, x1_in + step, step)
            ys_g = np.arange(np.floor(y0_in / step) * step, y1_in + step, step)
            segs = [[(xv, y0_in), (xv, y1_in)] for xv in xs_g] + [[(x0_in, yv), (x1_in, yv)] for yv in ys_g]
            lc = LineCollection(
                segs, transform=inch_trans, colors=c.LINE,
                linewidths=0.55, alpha=0.38, zorder=-10, clip_on=False,
            )
            fig.add_artist(lc)
            artists.append(lc)

        elif tex == "newsprint":
            rng = np.random.default_rng(2026)
            span_w = max(x1_in - x0_in, 1.0)
            span_h = max(y1_in - y0_in, 1.0)
            n_fibers = int(min(260, max(80, span_w * span_h * 1.4)))
            segs_warm: list[list[tuple[float, float]]] = []
            for _ in range(n_fibers):
                px = float(rng.uniform(x0_in, x1_in))
                py = float(rng.uniform(y0_in, y1_in))
                flen = float(rng.uniform(0.08, 0.34))
                ang = float(rng.uniform(-0.18, 0.18))
                segs_warm.append([(px, py), (px + flen * np.cos(ang), py + flen * np.sin(ang))])
            fiber_col = blend_colors(c.LINE, c.BASE, 0.6)
            lc_f = LineCollection(
                segs_warm, transform=inch_trans, colors=fiber_col,
                linewidths=0.45, alpha=0.14, zorder=-10, clip_on=False,
            )
            fig.add_artist(lc_f)
            artists.append(lc_f)

        fig._ep_sheet_artists = artists

    # ------------------------------------------------------------------
    # API publica de elementos (padrao consistente de retorno)
    # ------------------------------------------------------------------

    def board_header(
        self,
        fig: Figure | Axes,
        title: str,
        subtitle: str = "",
        kicker: str = "",
        *,
        divider: bool = True,
        pad: float = 18.0,
        titlesize: float = 20.5,
    ) -> None:
        """Adiciona cabecalho geral para um board multi-painel (aceita `fig` ou `ax`)."""
        target_fig = self._ctx._resolve_figure(fig)
        spec = dict(
            title=title,
            subtitle=subtitle,
            kicker=kicker,
            divider=divider,
            pad=pad,
            titlesize=titlesize,
        )
        target_fig._ep_board_header_spec = spec
        self._mark_chrome_dirty(target_fig)

    def header(
        self,
        ax: Axes,
        title: str,
        subtitle: str = "",
        kicker: str = "",
        *,
        pad: float = 16.0,
        titlesize: float | None = None,
    ) -> Axes:
        """Cabecalho alinhado a borda esquerda real do grafico (inclui eixo Y) e nivelado na linha."""
        spec = dict(title=title, subtitle=subtitle, kicker=kicker, pad=pad, titlesize=titlesize)
        ax._ep_header_spec = spec
        self._mark_chrome_dirty(ax.figure)
        return ax

    def footer(
        self,
        fig: Figure | Axes,
        source: str = "",
        *,
        note: str = "",
        right: str = "",
        pad: float = 18.0,
    ) -> None:
        """Rodape alinhado aos trilhos externos reais dos graficos/cards (aceita `fig` ou `ax`)."""
        target_fig = self._ctx._resolve_figure(fig)
        spec = dict(source=source, note=note, right=right, pad=pad)
        target_fig._ep_footer_spec = spec
        self._mark_chrome_dirty(target_fig)

    def grid(self, ax: Axes, axis: str | bool | None = "y") -> Axes:
        """Adiciona (ou remove com False/None) grade calibrada para o preset ('y', 'x', 'both')."""
        c = self._ctx
        ax.grid(False, which="both")
        ax._ep_grid_axes = set()
        if not axis:
            return ax
        ax.set_axisbelow(True)
        ls = str(c.style.get("grid_linestyle", "-"))
        lw = float(c.style.get("grid_linewidth", 0.62))
        al = float(c.style.get("grid_alpha", 0.78))
        use_minor = bool(c.style.get("minor_grid", False))
        g_col = "#FFFFFF" if c.preset == "blue" else c.LINE
        g_al = 0.24 if c.preset == "blue" else al

        if axis in ("y", "both"):
            ax.yaxis.grid(True, which="major", linestyle=ls, linewidth=lw, color=g_col, alpha=g_al, zorder=0)
            ax._ep_grid_axes.add("y")
            if use_minor:
                ax.yaxis.set_minor_locator(AutoMinorLocator(4))
                ax.yaxis.grid(True, which="minor", linestyle="-", linewidth=0.35, color=g_col, alpha=0.09, zorder=0)
        if axis in ("x", "both"):
            ax.xaxis.grid(True, which="major", linestyle=ls, linewidth=lw, color=g_col, alpha=g_al, zorder=0)
            ax._ep_grid_axes.add("x")
            if use_minor:
                ax.xaxis.set_minor_locator(AutoMinorLocator(4))
                ax.xaxis.grid(True, which="minor", linestyle="-", linewidth=0.35, color=g_col, alpha=0.09, zorder=0)
        if use_minor:
            ax.tick_params(which="minor", length=0)
        return ax

    def format(
        self,
        target: Axes | float | int,
        axis: str = "y",
        kind: str = "num",
        decimals: int = 2,
    ) -> Axes | str:
        """Formata numeros do eixo (`fp.elements.format(ax, 'y', 'moeda', 0)`) ou um numero isolado."""
        c = self._ctx
        if isinstance(target, Axes):
            f = FuncFormatter(lambda v, _: c._fmt_num(v, kind=kind, decimals=decimals))
            if axis in ("y", "both"):
                target.yaxis.set_major_formatter(f)
            if axis in ("x", "both"):
                target.xaxis.set_major_formatter(f)
            if getattr(target.figure, "_ep_chrome_hooks_installed", False):
                target.figure._ep_chrome_dirty = True
            return target
        if axis in ("num", "pct", "pct_prop", "moeda", "currency", "compacto", "compact"):
            if isinstance(kind, (int, np.integer)):
                decimals = int(kind)
            kind = axis
        return c._fmt_num(float(target), kind=kind, decimals=decimals)

    def labels(self, ax: Axes, x: str | None = None, y: str | None = None) -> Axes:
        """Define os rotulos dos eixos X e/ou Y no padrao do preset."""
        c = self._ctx
        if x is not None:
            ax.set_xlabel(x, fontfamily=c.FONT_AXIS, fontsize=9.2, color=c.LABEL, labelpad=11)
        if y is not None:
            ax.set_ylabel(y, fontfamily=c.FONT_AXIS, fontsize=9.2, color=c.LABEL, labelpad=11)
        if getattr(ax.figure, "_ep_chrome_hooks_installed", False):
            ax.figure._ep_chrome_dirty = True
        return ax

    def limits(
        self,
        ax: Axes,
        x: tuple[float | None, float | None] | None = None,
        y: tuple[float | None, float | None] | None = None,
    ) -> Axes:
        """Define limites dos eixos X e/ou Y (`x=(min, max)`, `y=(min, max)`)."""
        if x is not None:
            ax.set_xlim(left=x[0], right=x[1])
        if y is not None:
            ax.set_ylim(bottom=y[0], top=y[1])
        if getattr(ax.figure, "_ep_chrome_hooks_installed", False):
            ax.figure._ep_chrome_dirty = True
        return ax

    def ticks(
        self,
        ax: Axes,
        *,
        x: Sequence[Any] | None = None,
        y: Sequence[Any] | None = None,
        x_labels: Sequence[str] | None = None,
        y_labels: Sequence[str] | None = None,
        x_rotation: float | None = None,
        y_rotation: float | None = None,
        hide_x: bool = False,
        hide_y: bool = False,
    ) -> Axes:
        """Ajusta ticks, rotulos e rotacao dos eixos sem precisar chamar matplotlib."""
        c = self._ctx
        if hide_x:
            ax.set_xticks([])
        else:
            if x is not None:
                ax.set_xticks(list(x))
            if x_labels is not None:
                if x is None:
                    ax.set_xticks(np.arange(len(x_labels)))
                ax.set_xticklabels([str(lbl) for lbl in x_labels], fontfamily=c.FONT_AXIS, fontsize=8.8, color=c.LABEL)
            if x_rotation is not None:
                ha = "right" if x_rotation and (x_rotation % 360) not in (0, 90, 270) else "center"
                for tick in ax.get_xticklabels():
                    tick.set_rotation(x_rotation)
                    tick.set_ha(ha)
                    tick.set_fontfamily(c.FONT_AXIS)

        if hide_y:
            ax.set_yticks([])
        else:
            if y is not None:
                ax.set_yticks(list(y))
            if y_labels is not None:
                if y is None:
                    ax.set_yticks(np.arange(len(y_labels)))
                ax.set_yticklabels([str(lbl) for lbl in y_labels], fontfamily=c.FONT_AXIS, fontsize=8.8, color=c.LABEL)
            if y_rotation is not None:
                for tick in ax.get_yticklabels():
                    tick.set_rotation(y_rotation)
                    tick.set_fontfamily(c.FONT_AXIS)

        if getattr(ax.figure, "_ep_chrome_hooks_installed", False):
            ax.figure._ep_chrome_dirty = True
        return ax

    def scale(self, ax: Axes, x: str | None = None, y: str | None = None) -> Axes:
        """Altera a escala dos eixos (ex.: `'linear'`, `'log'`, `'symlog'`)."""
        if x is not None:
            ax.set_xscale(x)
        if y is not None:
            ax.set_yscale(y)
        if getattr(ax.figure, "_ep_chrome_hooks_installed", False):
            ax.figure._ep_chrome_dirty = True
        return ax

    def invert(self, ax: Axes, axis: str = "y") -> Axes:
        """Inverte o eixo ('y', 'x' ou 'both') — util para rankings horizontais."""
        if axis in ("y", "both"):
            ax.invert_yaxis()
        if axis in ("x", "both"):
            ax.invert_xaxis()
        return ax

    def legend(
        self,
        ax: Axes,
        orient: str | None = None,
        kind: str = "num",
        decimals: int = 2,
        *,
        loc: str | None = None,
        title: str | None = None,
        ncol: int | None = None,
    ) -> Axes:
        """Escreve valores diretamente em barras/lollipops ou estiliza/reposiciona a legenda."""
        c = self._ctx
        if loc is not None or title is not None or ncol is not None:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                c._style_hue_legend(
                    ax,
                    handles=handles,
                    labels=labels,
                    title=title or "",
                    loc=loc or "upper right",
                    ncol=ncol,
                )
                return ax

        lolli_pts = getattr(ax, "_ep_lollipop_points", None)
        if lolli_pts:
            x_lo, x_hi = ax.get_xlim()
            y_lo, y_hi = ax.get_ylim()
            x_span = (x_hi - x_lo) or 1.0
            y_span = (y_hi - y_lo) or 1.0
            max_pos, min_neg = 0.0, 0.0
            ori_l = lolli_pts[0][5]
            for px, py, val, col, is_base, ori in lolli_pts:
                if not np.isfinite(val):
                    continue
                col_t = c.LABEL if is_base else col
                wt = "normal" if is_base else "bold"
                fs = 8.2 if is_base else 9.1
                alpha_t = 0.85 if is_base else 1.0
                if ori == "h":
                    dx, dy, ha, va = (9, 0, "left", "center") if val >= 0 else (-9, 0, "right", "center")
                    max_pos, min_neg = max(max_pos, px), min(min_neg, px)
                else:
                    dx, dy, ha, va = (0, 9, "center", "bottom") if val >= 0 else (0, -9, "center", "top")
                    max_pos, min_neg = max(max_pos, py), min(min_neg, py)
                ax.text(
                    px, py, c._fmt_num(val, kind, decimals),
                    transform=ax.transData + c._pt(ax.figure, dx, dy),
                    ha=ha, va=va, fontfamily=c.FONT_LEGEND,
                    fontsize=fs, fontweight=wt, color=col_t, alpha=alpha_t, zorder=7,
                )
            if ori_l == "h":
                ax.set_xlim(
                    min(x_lo, min_neg - x_span * 0.14) if min_neg < 0 else x_lo,
                    max(x_hi, max_pos + x_span * 0.16) if max_pos > 0 else x_hi,
                )
            else:
                ax.set_ylim(
                    min(y_lo, min_neg - y_span * 0.14) if min_neg < 0 else y_lo,
                    max(y_hi, max_pos + y_span * 0.14) if max_pos > 0 else y_hi,
                )
            return ax

        bars = [p for p in ax.patches if isinstance(p, Rectangle)]
        if not bars:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                c._style_hue_legend(ax, handles=handles, labels=labels)
            return ax

        if orient is not None:
            ori = normalize_orient(orient, allow_xy=True)
        else:
            ori = getattr(ax, "_ep_bar_orient", None)
            if ori is None:
                ori = (
                    "h"
                    if all(abs(b.get_x()) < 1e-9 or abs(b.get_x() + b.get_width()) < 1e-9 for b in bars)
                    else "v"
                )

        is_stacked = bool(getattr(ax, "_ep_bar_stacked", False))
        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()
        x_span = (x_hi - x_lo) or 1.0
        y_span = (y_hi - y_lo) or 1.0

        max_pos_v = 0.0
        min_neg_v = 0.0
        for p in bars:
            x, y, w, h = *p.get_xy(), p.get_width(), p.get_height()
            val = h if ori == "v" else w
            if val == 0 or not np.isfinite(val):
                continue
            fc = p.get_facecolor()
            is_base = np.allclose(fc[:3], to_rgb(c.BASE), atol=0.06)

            if is_stacked:
                frac = abs(h) / y_span if ori == "v" else abs(w) / x_span
                if frac < 0.065:
                    continue
                bg_rgb = to_rgb(c._surface_bg(ax))
                a_fc = float(fc[3]) if len(fc) == 4 else 1.0
                eff_rgb = tuple(fc[i] * a_fc + bg_rgb[i] * (1.0 - a_fc) for i in range(3))
                dark_ink = c.BACK if c.style.get("is_dark", False) else c.TEXT
                col_t = contrast_text_color(eff_rgb, light="#FFFFFF", dark=dark_ink)
                ax.text(
                    x + w / 2.0,
                    y + h / 2.0,
                    c._fmt_num(val, kind, decimals),
                    ha="center",
                    va="center",
                    fontfamily=c.FONT_LEGEND,
                    fontsize=8.3 if is_base else 8.8,
                    fontweight="normal" if is_base else "bold",
                    color=col_t,
                    zorder=6,
                )
            else:
                col_t = c.LABEL if is_base else fc[:3]
                wt = "normal" if is_base else "bold"
                fs = 8.2 if is_base else 9.1
                alpha_t = 0.85 if is_base else 1.0
                if ori == "v":
                    tx, ty = x + w / 2.0, y + h
                    dx, dy, ha, va = (0, 6, "center", "bottom") if h > 0 else (0, -6, "center", "top")
                    max_pos_v = max(max_pos_v, ty)
                    min_neg_v = min(min_neg_v, ty)
                else:
                    tx, ty = x + w, y + h / 2.0
                    dx, dy, ha, va = (7, 0, "left", "center") if w > 0 else (-7, 0, "right", "center")
                    max_pos_v = max(max_pos_v, tx)
                    min_neg_v = min(min_neg_v, tx)

                ax.text(
                    tx,
                    ty,
                    c._fmt_num(val, kind, decimals),
                    transform=ax.transData + c._pt(ax.figure, dx, dy),
                    ha=ha,
                    va=va,
                    fontfamily=c.FONT_LEGEND,
                    fontsize=fs,
                    fontweight=wt,
                    color=col_t,
                    alpha=alpha_t,
                    zorder=6,
                )

        if not is_stacked:
            if ori == "v":
                new_hi = max(y_hi, max_pos_v + y_span * 0.13) if max_pos_v > 0 else y_hi
                new_lo = min(y_lo, min_neg_v - y_span * 0.13) if min_neg_v < 0 else y_lo
                ax.set_ylim(new_lo, new_hi)
            else:
                new_hi = max(x_hi, max_pos_v + x_span * 0.16) if max_pos_v > 0 else x_hi
                new_lo = min(x_lo, min_neg_v - x_span * 0.16) if min_neg_v < 0 else x_lo
                ax.set_xlim(new_lo, new_hi)

        return ax

    def line(
        self,
        ax: Axes,
        value: Any,
        label: str = "",
        axis: str = "y",
        color: str | None = None,
        align: str = "left",
    ) -> Axes:
        """Adiciona linha pontilhada de referencia (media, mediana, meta) com rotulo direto."""
        c = self._ctx
        col = c._resolve_color(color, c._default_ref_line_color())
        val = c._resolve_coord(ax, value, axis=axis)
        pill = dict(facecolor=c._surface_bg(ax), edgecolor="none", pad=1.8, alpha=0.92)
        if axis == "y":
            ax.axhline(val, color=col, linestyle=":", linewidth=1.6, zorder=4)
            if label:
                x_axes, dx, ha = (1.0, -4, "right") if align == "right" else (0.0, 4, "left")
                ax.text(
                    x_axes,
                    val,
                    label,
                    transform=ax.get_yaxis_transform() + c._pt(ax.figure, dx, 5),
                    va="bottom",
                    ha=ha,
                    fontfamily=c.FONT_LEGEND,
                    fontsize=8.6,
                    fontweight="bold",
                    color=col,
                    bbox=pill,
                    zorder=7,
                )
        else:
            ax.axvline(val, color=col, linestyle=":", linewidth=1.6, zorder=4)
            if label:
                ha, dx = ("right", -6) if align == "left" else ("left", 6)
                ax.text(
                    val,
                    1.0,
                    label,
                    transform=ax.get_xaxis_transform() + c._pt(ax.figure, dx, -4),
                    va="top",
                    ha=ha,
                    fontfamily=c.FONT_LEGEND,
                    fontsize=8.6,
                    fontweight="bold",
                    color=col,
                    bbox=pill,
                    zorder=7,
                )
        return ax

    def emphasis(
        self,
        ax: Axes,
        x: Any = None,
        y: Any = None,
        label: str = "",
        arrow: bool | tuple[Any, Any] | None = None,
        color: str = "main",
        *,
        text: str | None = None,
    ) -> Axes:
        """Destaca ponto, faixa vertical/horizontal ou regiao de forma direta."""
        c = self._ctx
        lbl = text if (text is not None and not label) else label
        col = c._resolve_color(color, c.MAIN)
        x_is_range = isinstance(x, (tuple, list)) and len(x) == 2
        y_is_range = isinstance(y, (tuple, list)) and len(y) == 2
        bg = c._surface_bg(ax)

        if x_is_range and y_is_range:
            x0, x1 = c._resolve_coord(ax, x[0], "x"), c._resolve_coord(ax, x[1], "x")
            y0, y1 = c._resolve_coord(ax, y[0], "y"), c._resolve_coord(ax, y[1], "y")
            box = ContinuousRoundedRect(
                (min(x0, x1), min(y0, y1)),
                abs(x1 - x0),
                abs(y1 - y0),
                round_all=True,
                radius_pt=0.0 if c.preset == "blue" else 6.0,
                role="box",
                facecolor=col,
                alpha=0.10,
                edgecolor=col,
                linestyle="--",
                linewidth=1.2,
                zorder=1,
            )
            ax.add_patch(box)
            if lbl:
                ax.text(
                    (x0 + x1) / 2.0,
                    max(y0, y1),
                    lbl,
                    transform=ax.transData + c._pt(ax.figure, 0, 5),
                    ha="center",
                    va="bottom",
                    fontfamily=c.FONT_LEGEND,
                    fontsize=8.8,
                    fontweight="bold",
                    color=col,
                    zorder=7,
                )
            return ax

        if x_is_range:
            x0, x1 = c._resolve_coord(ax, x[0], "x"), c._resolve_coord(ax, x[1], "x")
            ax.axvspan(x0, x1, color=col, alpha=0.11, zorder=1)
            if lbl:
                ax.text(
                    (x0 + x1) / 2.0,
                    1.0,
                    lbl,
                    transform=ax.get_xaxis_transform() + c._pt(ax.figure, 0, -5),
                    ha="center",
                    va="top",
                    fontfamily=c.FONT_LEGEND,
                    fontsize=8.8,
                    fontweight="bold",
                    color=col,
                    zorder=7,
                )
            return ax

        if y_is_range:
            y0, y1 = c._resolve_coord(ax, y[0], "y"), c._resolve_coord(ax, y[1], "y")
            ax.axhspan(y0, y1, color=col, alpha=0.11, zorder=1)
            if lbl:
                ax.text(
                    1.0,
                    (y0 + y1) / 2.0,
                    lbl,
                    transform=ax.get_yaxis_transform() + c._pt(ax.figure, -6, 0),
                    ha="right",
                    va="center",
                    fontfamily=c.FONT_LEGEND,
                    fontsize=8.8,
                    fontweight="bold",
                    color=col,
                    zorder=7,
                )
            return ax

        if x is not None and y is not None:
            px, py = c._resolve_coord(ax, x, "x"), c._resolve_coord(ax, y, "y")
            c._draw_styled_marker(ax, [px], [py], color=col, size=86, bg=bg, role="main", zorder=8)
            if lbl:
                is_blue = c.preset == "blue"
                is_times = c.preset == "times"
                pill = (
                    dict(facecolor=bg, edgecolor=col, linewidth=0.85, pad=2.4, alpha=0.95)
                    if is_blue
                    else dict(facecolor=bg, edgecolor="none", pad=1.8, alpha=0.90)
                )
                txt_style = "italic" if is_times else "normal"
                if arrow is True:
                    x_lo, x_hi = ax.get_xlim()
                    y_lo, y_hi = ax.get_ylim()
                    near_right = (px - x_lo) / max(x_hi - x_lo, 1e-9) > 0.72
                    near_top = (py - y_lo) / max(y_hi - y_lo, 1e-9) > 0.78
                    dx = -34 if near_right else 30
                    dy = 6 if (near_right and near_top) else (-24 if near_top else 24)
                    ha = "right" if near_right else "left"
                    rad = 0.0 if is_blue else (-0.14 if (near_right and near_top) else (0.15 if near_right else -0.15))
                    ax.annotate(
                        lbl,
                        xy=(px, py),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        fontfamily=c.FONT_LEGEND,
                        fontstyle=txt_style,
                        fontsize=9.0,
                        fontweight="bold",
                        color=col,
                        va="center",
                        ha=ha,
                        bbox=pill,
                        arrowprops=dict(
                            arrowstyle="-|>" if is_blue else "->",
                            color=col,
                            lw=1.3 if is_blue else 1.4,
                            connectionstyle=f"arc3,rad={rad}",
                        ),
                        zorder=9,
                    )
                elif isinstance(arrow, (tuple, list)) and len(arrow) == 2:
                    ax_t = c._resolve_coord(ax, arrow[0], "x")
                    ay_t = c._resolve_coord(ax, arrow[1], "y")
                    ax.annotate(
                        lbl,
                        xy=(px, py),
                        xytext=(ax_t, ay_t),
                        fontfamily=c.FONT_LEGEND,
                        fontstyle=txt_style,
                        fontsize=9.0,
                        fontweight="bold",
                        color=col,
                        va="center",
                        bbox=pill,
                        arrowprops=dict(
                            arrowstyle="-|>" if is_blue else "->",
                            color=col,
                            lw=1.3 if is_blue else 1.4,
                            connectionstyle="arc3,rad=0.0" if is_blue else "arc3,rad=-0.15",
                        ),
                        zorder=9,
                    )
                else:
                    ax.text(
                        px,
                        py,
                        lbl,
                        transform=ax.transData + c._pt(ax.figure, 0, 10),
                        ha="center",
                        va="bottom",
                        fontfamily=c.FONT_LEGEND,
                        fontstyle=txt_style,
                        fontsize=9.0,
                        fontweight="bold",
                        color=col,
                        bbox=pill if is_blue else None,
                        zorder=9,
                    )
        return ax

    def interval(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        *,
        low: Any = None,
        high: Any = None,
        center: Any = None,
        mode: str = "mean",
        spread: float | str | tuple[float, float] = 1.96,
        window: int | None = None,
        smooth: bool = True,
        show_center: bool = True,
        highlight: str | bool | None = "points",
        label: str = "",
        label_align: str = "auto",
        color: str = "base",
        return_stats: bool = False,
    ) -> Axes | tuple[Axes, dict[str, np.ndarray]]:
        """Desenha faixa de intervalo (media, mediana, tendencia, rolling, quantil ou limites manuais)."""
        c = self._ctx
        col_band = c._resolve_color(color, c.BASE)
        rolling_center_mode = (
            center if (mode == "rolling" and isinstance(center, str) and center in ("mean", "median")) else None
        )
        center_arg = None if rolling_center_mode is not None else center

        y_arr: np.ndarray | None = None
        if isinstance(data, pd.DataFrame):
            if x is None or y is None:
                raise ValueError("Quando `data` e um DataFrame, informe `x` e `y`.")
            cols = [col for col in [x, y, low, high, center_arg] if isinstance(col, str)]
            df_i = data[cols].dropna(subset=[x, y]).copy()
            x_arr = c._resolve_x_array(ax, df_i[x])
            y_arr = df_i[y].to_numpy(dtype=float)
            low_arr = (
                df_i[low].to_numpy(dtype=float)
                if isinstance(low, str)
                else (np.asarray(low, float) if low is not None else None)
            )
            high_arr = (
                df_i[high].to_numpy(dtype=float)
                if isinstance(high, str)
                else (np.asarray(high, float) if high is not None else None)
            )
            ctr_arr = (
                df_i[center_arg].to_numpy(dtype=float)
                if isinstance(center_arg, str)
                else (np.asarray(center_arg, float) if center_arg is not None else None)
            )
        else:
            if data is None and x is not None and y is not None:
                x_arr = c._resolve_x_array(ax, x)
                y_arr = np.asarray(y, dtype=float)
            elif data is not None and x is not None and y is None:
                x_arr = c._resolve_x_array(ax, data)
                y_arr = np.asarray(x, dtype=float)
            elif data is not None and y is not None:
                x_arr = c._resolve_x_array(ax, data)
                y_arr = np.asarray(y, dtype=float)
            elif data is not None and x is None and y is None:
                if low is not None and high is not None:
                    x_arr = c._resolve_x_array(ax, data)
                else:
                    y_arr = np.asarray(data, dtype=float)
                    x_arr = np.arange(len(y_arr), dtype=float)
            else:
                last_xy = getattr(ax, "_ep_last_xy", None)
                if last_xy is not None and low is None and high is None:
                    x_arr = c._resolve_x_array(ax, last_xy[0])
                    y_arr = np.asarray(last_xy[1], dtype=float)
                elif low is None and high is None and ax.lines:
                    x_arr = np.asarray(ax.lines[-1].get_xdata(), dtype=float)
                    y_arr = np.asarray(ax.lines[-1].get_ydata(), dtype=float)
                elif low is None and high is None and ax.collections:
                    offsets = np.asarray(ax.collections[-1].get_offsets(), dtype=float)
                    if offsets.ndim == 2 and len(offsets) >= 2:
                        x_arr, y_arr = offsets[:, 0], offsets[:, 1]
                    else:
                        x0, x1 = ax.get_xlim()
                        x_arr = np.array([x0, x1], dtype=float)
                else:
                    x0, x1 = ax.get_xlim()
                    x_arr = np.array([x0, x1], dtype=float)

            low_arr = np.asarray(low, dtype=float) if low is not None else None
            high_arr = np.asarray(high, dtype=float) if high is not None else None
            ctr_arr = np.asarray(center_arg, dtype=float) if center_arg is not None else None

        ord_idx = np.argsort(x_arr)
        x_ord = x_arr[ord_idx]
        y_ord = y_arr[ord_idx] if y_arr is not None else None
        if low_arr is not None and low_arr.ndim > 0:
            low_arr = low_arr[ord_idx]
        if high_arr is not None and high_arr.ndim > 0:
            high_arr = high_arr[ord_idx]
        if ctr_arr is not None and ctr_arr.ndim > 0:
            ctr_arr = ctr_arr[ord_idx]

        if low_arr is not None and high_arr is not None:
            lo = np.broadcast_to(low_arr, x_ord.shape).astype(float)
            hi = np.broadcast_to(high_arr, x_ord.shape).astype(float)
            ct = np.broadcast_to(ctr_arr, x_ord.shape).astype(float) if ctr_arr is not None else (lo + hi) / 2.0
        else:
            if y_ord is None or len(y_ord) < 2:
                raise ValueError("Informe `y` (ou `low` e `high`) para calcular o intervalo.")

            if mode == "mean":
                m = float(np.mean(y_ord))
                sd = float(np.std(y_ord, ddof=1))
                ct = np.full_like(x_ord, m)
                lo = np.full_like(x_ord, m - float(spread) * sd)
                hi = np.full_like(x_ord, m + float(spread) * sd)
            elif mode == "median":
                med = float(np.median(y_ord))
                ct = np.full_like(x_ord, med)
                if isinstance(spread, str) and spread.lower() == "mad":
                    mad = float(np.median(np.abs(y_ord - med)))
                    mad_sigma = 1.4826 * mad
                    lo = np.full_like(x_ord, med - 1.96 * mad_sigma)
                    hi = np.full_like(x_ord, med + 1.96 * mad_sigma)
                else:
                    q1, q3 = np.percentile(y_ord, [25, 75])
                    iqr = float(q3 - q1)
                    lo = np.full_like(x_ord, med - float(spread) * iqr)
                    hi = np.full_like(x_ord, med + float(spread) * iqr)
            elif mode == "quantile":
                q_lo, q_hi = spread if isinstance(spread, (tuple, list)) else (0.10, 0.90)
                med = float(np.median(y_ord))
                ct = np.full_like(x_ord, med)
                lo = np.full_like(x_ord, float(np.quantile(y_ord, q_lo)))
                hi = np.full_like(x_ord, float(np.quantile(y_ord, q_hi)))
            elif mode == "trend":
                slope, intercept = np.polyfit(x_ord, y_ord, deg=1)
                ct = slope * x_ord + intercept
                resid = y_ord - ct
                n_pts = len(x_ord)
                s_res = float(np.sqrt(np.sum(resid**2) / max(n_pts - 2, 1)))
                x_mean = float(np.mean(x_ord))
                sxx = float(np.sum((x_ord - x_mean) ** 2)) or 1.0
                se_pred = s_res * np.sqrt(1.0 + 1.0 / n_pts + ((x_ord - x_mean) ** 2) / sxx)
                lo = ct - float(spread) * se_pred
                hi = ct + float(spread) * se_pred
            elif mode == "rolling":
                win = int(window) if window is not None else max(3, min(7, len(y_ord) // 3))
                s_y = pd.Series(y_ord)
                roll = s_y.rolling(window=win, center=True, min_periods=1)
                ct = (roll.median() if rolling_center_mode == "median" else roll.mean()).to_numpy(dtype=float)
                sd = roll.std(ddof=0).fillna(0.0).to_numpy(dtype=float)
                sd = np.where(sd == 0, np.median(sd[sd > 0]) if np.any(sd > 0) else 0.0, sd)
                lo = ct - float(spread) * sd
                hi = ct + float(spread) * sd
            else:
                raise ValueError("`mode` deve ser 'mean', 'median', 'trend', 'rolling' ou 'quantile'.")

        x_uniq = np.unique(x_ord)
        can_smooth = smooth and len(x_uniq) >= 3
        if can_smooth:
            df_u = pd.DataFrame({"x": x_ord, "lo": lo, "hi": hi, "ct": ct}).groupby("x", as_index=False).mean()
            xu = df_u["x"].to_numpy(dtype=float)
            x_s = np.linspace(xu.min(), xu.max(), 300)
            lo_s = PchipInterpolator(xu, df_u["lo"].to_numpy())(x_s)
            hi_s = PchipInterpolator(xu, df_u["hi"].to_numpy())(x_s)
            ct_s = PchipInterpolator(xu, df_u["ct"].to_numpy())(x_s)
        else:
            x_s, lo_s, hi_s, ct_s = x_ord, lo, hi, ct

        bg = c._surface_bg(ax)
        ax.fill_between(x_s, lo_s, hi_s, color=col_band, alpha=0.20, edgecolor="none", zorder=1.5)
        ax.plot(x_s, lo_s, color=col_band, linewidth=0.95, alpha=0.52, linestyle="--", zorder=2.0)
        ax.plot(x_s, hi_s, color=col_band, linewidth=0.95, alpha=0.52, linestyle="--", zorder=2.0)

        if show_center:
            ax.plot(x_s, ct_s, color=c.LABEL, linewidth=1.4, linestyle=":", alpha=0.85, zorder=2.5)

        if label:
            pill = dict(facecolor=bg, edgecolor="none", pad=1.6, alpha=0.90)
            lado = label_align
            if lado == "auto":
                dir_ocupada = y_ord is not None and len(y_ord) > 0 and y_ord[-1] >= hi[-1] * 0.96
                lado = "left" if dir_ocupada else "right"
            if lado == "left":
                ax.text(
                    x_s[0], hi_s[0], label,
                    transform=ax.transData + c._pt(ax.figure, 4, 5),
                    ha="left", va="bottom", fontfamily=c.FONT_LEGEND,
                    fontsize=8.3, fontweight="bold", color=c.LABEL, bbox=pill, zorder=6,
                )
            else:
                ax.text(
                    x_s[-1], hi_s[-1], label,
                    transform=ax.transData + c._pt(ax.figure, -4, 5),
                    ha="right", va="bottom", fontfamily=c.FONT_LEGEND,
                    fontsize=8.3, fontweight="bold", color=c.LABEL, bbox=pill, zorder=6,
                )

        above_ord = (y_ord > hi) if y_ord is not None else np.zeros(len(x_ord), dtype=bool)
        below_ord = (y_ord < lo) if y_ord is not None else np.zeros(len(x_ord), dtype=bool)
        outside_ord = above_ord | below_ord

        hl_mode = "points" if highlight is True else (highlight or "")
        if y_ord is not None and hl_mode:
            if hl_mode in ("span", "both") and len(x_uniq) == len(x_ord) and len(x_ord) >= 2:
                y_s = PchipInterpolator(x_ord, y_ord)(x_s) if can_smooth else y_ord
                if np.any(y_s > hi_s):
                    ax.fill_between(
                        x_s, hi_s, y_s, where=(y_s > hi_s), interpolate=True, color=c.MAIN, alpha=0.24, zorder=3.5
                    )
                if np.any(y_s < lo_s):
                    ax.fill_between(
                        x_s, y_s, lo_s, where=(y_s < lo_s), interpolate=True, color=c.SECOND, alpha=0.24, zorder=3.5
                    )

            if hl_mode in ("points", "both"):
                if np.any(above_ord):
                    ax.scatter(
                        x_ord[above_ord], y_ord[above_ord], color=c.MAIN, s=82,
                        edgecolors=bg, linewidths=1.8, zorder=7,
                    )
                if np.any(below_ord):
                    ax.scatter(
                        x_ord[below_ord], y_ord[below_ord], color=c.SECOND, s=82,
                        edgecolors=bg, linewidths=1.8, zorder=7,
                    )

        inv = np.argsort(ord_idx)
        stats = {
            "above": above_ord[inv],
            "below": below_ord[inv],
            "outside": outside_ord[inv],
            "low": lo[inv],
            "high": hi[inv],
            "center": ct[inv],
        }
        ax._ep_interval_stats = stats
        if return_stats:
            return ax, stats
        return ax
