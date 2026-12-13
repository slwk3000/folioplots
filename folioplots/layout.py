"""layout.py - Motor de figura unica (`figure`) e boards multi-painel (`board`) com espacamento editorial."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec


def normalize_orient(orient: str | None, default: str = "h", *, allow_xy: bool = False) -> str:
    """Normaliza orientacao para 'h' (horizontal) ou 'v' (vertical)."""
    if orient is None:
        return default
    key = str(orient).strip().lower()
    h_keys = {"h", "horizontal", "horiz", "row", "rows"}
    v_keys = {"v", "vertical", "vert", "col", "cols", "column", "columns"}
    if allow_xy:
        h_keys.add("x")
        v_keys.add("y")
    if key in h_keys:
        return "h"
    if key in v_keys:
        return "v"
    raise ValueError(f"Orientacao invalida: {orient!r}. Use 'h'/'horizontal' ou 'v'/'vertical'.")


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _style_axis(
    ax: Axes,
    colors: Mapping[str, str],
    *,
    style: Mapping[str, Any] | None = None,
    rounded: bool = False,
    radius: float = 8.0,
    texture: bool = True,
) -> Axes:
    """Aplica o estilo base do preset em um eixo (spines, ticks e transparencia de textura)."""
    st = style or {}
    # Em modo `rounded=True` ou com textura de folha ativa, o fundo do patch fica transparente
    # preservando os canais RGB de `colors["back"]` para compatibilidade e sem costuras visuais.
    if rounded:
        ax.set_facecolor("none")
    elif texture and st.get("paper_texture"):
        r, g, b = to_rgb(colors["back"])
        ax.set_facecolor((r, g, b, 0.0))
    else:
        ax.set_facecolor(colors["back"])

    visible_spines = set(st.get("spines", ()))
    spine_col = colors.get(str(st.get("spine_color_key", "label")), colors["label"])
    spine_alpha = float(st.get("spine_alpha", 0.55))
    spine_lw = float(st.get("spine_linewidth", 0.85))
    for name, spine in ax.spines.items():
        if name in visible_spines:
            spine.set_visible(True)
            spine.set_color(spine_col)
            spine.set_alpha(spine_alpha)
            spine.set_linewidth(spine_lw)
        else:
            spine.set_visible(False)

    tick_len = float(st.get("tick_length", 0.0))
    tick_w = float(st.get("tick_width", 0.75))
    ax.tick_params(
        axis="x",
        which="major",
        length=tick_len if "bottom" in visible_spines else 0.0,
        width=tick_w,
        pad=7.5,
        colors=colors["label"],
        labelsize=8.6,
    )
    ax.tick_params(
        axis="y",
        which="major",
        length=tick_len if "left" in visible_spines else 0.0,
        width=tick_w,
        pad=7.5,
        colors=colors["label"],
        labelsize=8.6,
    )
    ax.xaxis.label.set_color(colors["label"])
    ax.yaxis.label.set_color(colors["label"])
    ax._ep_panel_rounded = bool(rounded)
    ax._ep_panel_radius = float(radius)
    ax._ep_default_spines = tuple(visible_spines)
    return ax


def compute_layout_geometry(
    *,
    grid_nrows: int,
    grid_ncols: int,
    eff_nrows: int,
    eff_ncols: int,
    figsize: tuple[float, float] | None,
    width_ratios: Sequence[float] | None,
    height_ratios: Sequence[float] | None,
    wspace: float | None,
    hspace: float | None,
    has_board_header: bool,
    has_board_subtitle: bool,
    rounded: bool = False,
) -> tuple[tuple[float, float], dict[str, float]]:
    """Calcula figsize e margens em polegadas fisicas com espacamento amplo entre subplots."""
    extra_card = 0.24 if rounded else 0.0
    top_in = ((2.35 if has_board_subtitle else 1.95) if has_board_header else 1.25) + extra_card
    bottom_in = 1.05 + extra_card
    gap_y_in = (1.85 + extra_card) if eff_nrows > 1 else 0.0
    gap_x_in = ((1.55 if eff_ncols <= 3 else 1.30) + extra_card) if eff_ncols > 1 else 0.0

    if figsize is None:
        if eff_ncols == 1:
            fig_w = 9.0
        elif width_ratios is not None and len(width_ratios) == eff_ncols:
            base_col_w = 5.4 if eff_ncols <= 3 else 4.5
            ratios_w = [max(float(r), 0.25) for r in width_ratios]
            mean_r = sum(ratios_w) / len(ratios_w)
            fig_w = sum((r / mean_r) * base_col_w for r in ratios_w) + gap_x_in * (eff_ncols - 1) + 1.50
        else:
            col_w = 6.5 if eff_ncols == 2 else (5.15 if eff_ncols == 3 else 4.4)
            fig_w = col_w * eff_ncols + gap_x_in * (eff_ncols - 1) + 1.50

        if eff_nrows == 1:
            plot_h = 4.6
        elif height_ratios is not None and len(height_ratios) == eff_nrows:
            ratios_h = [max(float(r), 0.22) for r in height_ratios]
            plot_h = sum(r * 3.95 for r in ratios_h)
        else:
            row_h = 4.10 if eff_nrows <= 3 else 3.70
            plot_h = row_h * eff_nrows

        fig_h = plot_h + top_in + bottom_in + gap_y_in * max(eff_nrows - 1, 0)
        resolved_size = (round(fig_w, 2), round(fig_h, 2))
    else:
        resolved_size = (float(figsize[0]), float(figsize[1]))

    fig_w, fig_h = resolved_size
    left = _clamp((0.88 + extra_card * 0.6) / fig_w, 0.045, 0.14)
    right = _clamp(1.0 - (0.58 + extra_card * 0.6) / fig_w, 0.90, 0.97)
    top = _clamp(1.0 - top_in / fig_h, 0.54, 0.92)
    bottom = _clamp(bottom_in / fig_h, 0.045, 0.22)

    if top <= bottom + 0.15:
        top = 0.80
        bottom = 0.12

    total_axes_w = (right - left) * fig_w
    total_axes_h = (top - bottom) * fig_h

    if wspace is None:
        if grid_ncols > 1:
            eff_gap_x = min(gap_x_in, total_axes_w / (grid_ncols * 1.65))
            denom_w = max(total_axes_w - eff_gap_x * (grid_ncols - 1), 0.8)
            calc_wspace = _clamp((eff_gap_x * grid_ncols) / denom_w, 0.24, 1.30)
        else:
            calc_wspace = 0.0
    else:
        calc_wspace = float(wspace)

    if hspace is None:
        if grid_nrows > 1:
            eff_gap_y = min(gap_y_in, total_axes_h / (grid_nrows * 1.65))
            denom_h = max(total_axes_h - eff_gap_y * (grid_nrows - 1), 0.8)
            calc_hspace = _clamp((eff_gap_y * grid_nrows) / denom_h, 0.36, 1.50)
        else:
            calc_hspace = 0.0
    else:
        calc_hspace = float(hspace)

    margins = {
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "wspace": calc_wspace,
        "hspace": calc_hspace,
    }
    return resolved_size, margins


def _is_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _is_mosaic_spec(layout: Any) -> bool:
    if isinstance(layout, str):
        return True
    if isinstance(layout, Sequence) and len(layout) > 0:
        first = layout[0]
        if isinstance(first, str):
            return True
        if isinstance(first, Sequence) and len(first) > 0 and isinstance(first[0], str):
            return True
    return False


def create_single_figure(
    *,
    figsize: tuple[float, float] | None = None,
    rounded: bool = False,
    radius: float = 8.0,
    dpi: int = 300,
    colors: Mapping[str, str],
    rc_params: Mapping[str, Any],
    style: Mapping[str, Any] | None = None,
    texture: bool = True,
) -> tuple[Figure, Axes]:
    """Cria uma figura unica estilizada conforme o preset."""
    resolved_size, margins = compute_layout_geometry(
        grid_nrows=1,
        grid_ncols=1,
        eff_nrows=1,
        eff_ncols=1,
        figsize=figsize,
        width_ratios=None,
        height_ratios=None,
        wspace=0.0,
        hspace=0.0,
        has_board_header=False,
        has_board_subtitle=False,
        rounded=rounded,
    )

    with plt.rc_context(rc_params):
        fig, ax = plt.subplots(1, 1, figsize=resolved_size, dpi=dpi)

    fig.patch.set_facecolor(colors["back"])
    fig.subplots_adjust(**margins)
    fig._ep_panel_cards = bool(rounded)
    fig._ep_panel_radius = float(radius)
    fig._ep_texture_enabled = bool(texture)
    _style_axis(ax, colors, style=style, rounded=rounded, radius=radius, texture=texture)
    return fig, ax


def create_board(
    layout: int | tuple[int, int] | Sequence[int] | Sequence[Sequence[str]] | str = 2,
    *,
    orient: str | None = None,
    figsize: tuple[float, float] | None = None,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    wspace: float | None = None,
    hspace: float | None = None,
    has_board_header: bool = False,
    has_board_subtitle: bool = False,
    rounded: bool = False,
    radius: float = 8.0,
    sharex: bool | str = False,
    sharey: bool | str = False,
    dpi: int = 300,
    colors: Mapping[str, str],
    rc_params: Mapping[str, Any],
    style: Mapping[str, Any] | None = None,
    texture: bool = True,
) -> tuple[Figure, Axes | np.ndarray | dict[str, Axes]]:
    """Cria boards multi-painel com espacamento amplo e bordas arredondadas opcionais."""
    if _is_int(layout):
        n_int = int(layout)
        if n_int < 1:
            raise ValueError("`layout` deve ser um inteiro maior ou igual a 1.")
        ori = normalize_orient(orient, default="h")
        r, c = (1, n_int) if ori == "h" else (n_int, 1)
        return _create_grid_board(
            r, c,
            figsize=figsize,
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            wspace=wspace,
            hspace=hspace,
            has_board_header=has_board_header,
            has_board_subtitle=has_board_subtitle,
            rounded=rounded,
            radius=radius,
            sharex=sharex,
            sharey=sharey,
            dpi=dpi,
            colors=colors,
            rc_params=rc_params,
            style=style,
            texture=texture,
        )

    if isinstance(layout, tuple) and len(layout) == 2 and all(_is_int(v) for v in layout):
        r, c = int(layout[0]), int(layout[1])
        if r < 1 or c < 1:
            raise ValueError("`nrows` e `ncols` devem ser inteiros maiores ou iguais a 1.")
        if orient is not None:
            ori = normalize_orient(orient)
            if r > 1 and c > 1:
                raise ValueError(
                    "Nao combine `orient` com grade 2D (`nrows > 1` e `ncols > 1`). "
                    "Use `board(3, orient='h')` ou `board((2, 2))`."
                )
            total = max(r, c)
            r, c = (1, total) if ori == "h" else (total, 1)
        return _create_grid_board(
            r, c,
            figsize=figsize,
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            wspace=wspace,
            hspace=hspace,
            has_board_header=has_board_header,
            has_board_subtitle=has_board_subtitle,
            rounded=rounded,
            radius=radius,
            sharex=sharex,
            sharey=sharey,
            dpi=dpi,
            colors=colors,
            rc_params=rc_params,
            style=style,
            texture=texture,
        )

    if _is_mosaic_spec(layout):
        if isinstance(layout, str):
            rows_str = [line.strip() for line in layout.strip().splitlines() if line.strip()]
            eff_nrows = len(rows_str)
            eff_ncols = max((len(row) for row in rows_str), default=1)
        else:
            seq = list(layout)  # type: ignore[arg-type]
            eff_nrows = len(seq)
            eff_ncols = max((len(row) for row in seq), default=1)

        resolved_size, margins = compute_layout_geometry(
            grid_nrows=eff_nrows,
            grid_ncols=eff_ncols,
            eff_nrows=eff_nrows,
            eff_ncols=eff_ncols,
            figsize=figsize,
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            wspace=wspace,
            hspace=hspace,
            has_board_header=has_board_header,
            has_board_subtitle=has_board_subtitle,
            rounded=rounded,
        )

        gkw: dict[str, Any] = {}
        if width_ratios is not None:
            gkw["width_ratios"] = list(width_ratios)
        if height_ratios is not None:
            gkw["height_ratios"] = list(height_ratios)

        with plt.rc_context(rc_params):
            fig = plt.figure(figsize=resolved_size, dpi=dpi)
            axes_dict = fig.subplot_mosaic(
                layout,  # type: ignore[arg-type]
                gridspec_kw=gkw or None,
                sharex=bool(sharex),
                sharey=bool(sharey),
            )

        fig.patch.set_facecolor(colors["back"])
        fig.subplots_adjust(**margins)
        fig._ep_panel_cards = bool(rounded)
        fig._ep_panel_radius = float(radius)
        fig._ep_texture_enabled = bool(texture)
        for ax in axes_dict.values():
            _style_axis(ax, colors, style=style, rounded=rounded, radius=radius, texture=texture)
        return fig, axes_dict

    if isinstance(layout, Sequence) and len(layout) > 0 and all(_is_int(v) for v in layout):
        counts = [int(v) for v in layout]
        if any(c < 1 for c in counts):
            raise ValueError("Todos os valores em `layout` devem ser inteiros positivos.")

        ori = normalize_orient(orient, default="v")
        if ori == "v":
            eff_nrows = len(counts)
            eff_ncols = max(counts)
            grid_nrows = eff_nrows
            grid_ncols = math.lcm(*counts)

            resolved_size, margins = compute_layout_geometry(
                grid_nrows=grid_nrows,
                grid_ncols=grid_ncols,
                eff_nrows=eff_nrows,
                eff_ncols=eff_ncols,
                figsize=figsize,
                width_ratios=None,
                height_ratios=height_ratios,
                wspace=wspace,
                hspace=hspace,
                has_board_header=has_board_header,
                has_board_subtitle=has_board_subtitle,
                rounded=rounded,
            )

            gs_kw: dict[str, Any] = {
                "left": margins["left"],
                "right": margins["right"],
                "top": margins["top"],
                "bottom": margins["bottom"],
                "wspace": margins["wspace"],
                "hspace": margins["hspace"],
            }
            if height_ratios is not None:
                gs_kw["height_ratios"] = list(height_ratios)
            if width_ratios is not None and len(width_ratios) == grid_ncols:
                gs_kw["width_ratios"] = list(width_ratios)

            with plt.rc_context(rc_params):
                fig = plt.figure(figsize=resolved_size, dpi=dpi)
                gs = GridSpec(grid_nrows, grid_ncols, figure=fig, **gs_kw)
                ax_list: list[Axes] = []
                first_ax: Axes | None = None
                for row_idx, n_panels in enumerate(counts):
                    span = grid_ncols // n_panels
                    for panel_idx in range(n_panels):
                        c0 = panel_idx * span
                        c1 = c0 + span
                        ax = fig.add_subplot(
                            gs[row_idx, c0:c1],
                            sharex=first_ax if (sharex and first_ax is not None) else None,
                            sharey=first_ax if (sharey and first_ax is not None) else None,
                        )
                        if first_ax is None:
                            first_ax = ax
                        _style_axis(ax, colors, style=style, rounded=rounded, radius=radius, texture=texture)
                        ax_list.append(ax)
        else:
            eff_ncols = len(counts)
            eff_nrows = max(counts)
            grid_ncols = eff_ncols
            grid_nrows = math.lcm(*counts)

            resolved_size, margins = compute_layout_geometry(
                grid_nrows=grid_nrows,
                grid_ncols=grid_ncols,
                eff_nrows=eff_nrows,
                eff_ncols=eff_ncols,
                figsize=figsize,
                width_ratios=width_ratios,
                height_ratios=None,
                wspace=wspace,
                hspace=hspace,
                has_board_header=has_board_header,
                has_board_subtitle=has_board_subtitle,
                rounded=rounded,
            )

            gs_kw = {
                "left": margins["left"],
                "right": margins["right"],
                "top": margins["top"],
                "bottom": margins["bottom"],
                "wspace": margins["wspace"],
                "hspace": margins["hspace"],
            }
            if width_ratios is not None:
                gs_kw["width_ratios"] = list(width_ratios)
            if height_ratios is not None and len(height_ratios) == grid_nrows:
                gs_kw["height_ratios"] = list(height_ratios)

            with plt.rc_context(rc_params):
                fig = plt.figure(figsize=resolved_size, dpi=dpi)
                gs = GridSpec(grid_nrows, grid_ncols, figure=fig, **gs_kw)
                ax_list = []
                first_ax = None
                for col_idx, n_panels in enumerate(counts):
                    span = grid_nrows // n_panels
                    for panel_idx in range(n_panels):
                        r0 = panel_idx * span
                        r1 = r0 + span
                        ax = fig.add_subplot(
                            gs[r0:r1, col_idx],
                            sharex=first_ax if (sharex and first_ax is not None) else None,
                            sharey=first_ax if (sharey and first_ax is not None) else None,
                        )
                        if first_ax is None:
                            first_ax = ax
                        _style_axis(ax, colors, style=style, rounded=rounded, radius=radius, texture=texture)
                        ax_list.append(ax)

        fig.patch.set_facecolor(colors["back"])
        fig._ep_panel_cards = bool(rounded)
        fig._ep_panel_radius = float(radius)
        fig._ep_texture_enabled = bool(texture)
        if len(ax_list) == 1:
            return fig, ax_list[0]
        return fig, np.asarray(ax_list, dtype=object)

    raise ValueError(
        "Formato de `layout` invalido. Use um inteiro (ex.: 3), uma tupla `(nrows, ncols)`, "
        "uma lista de inteiros (ex.: [1, 2]) ou um mosaico nomeado (ex.: [['a', 'a'], ['b', 'c']])."
    )


def _create_grid_board(
    nrows: int,
    ncols: int,
    *,
    figsize: tuple[float, float] | None,
    width_ratios: Sequence[float] | None,
    height_ratios: Sequence[float] | None,
    wspace: float | None,
    hspace: float | None,
    has_board_header: bool,
    has_board_subtitle: bool,
    rounded: bool,
    radius: float,
    sharex: bool | str,
    sharey: bool | str,
    dpi: int,
    colors: Mapping[str, str],
    rc_params: Mapping[str, Any],
    style: Mapping[str, Any] | None = None,
    texture: bool = True,
) -> tuple[Figure, Axes | np.ndarray]:
    resolved_size, margins = compute_layout_geometry(
        grid_nrows=nrows,
        grid_ncols=ncols,
        eff_nrows=nrows,
        eff_ncols=ncols,
        figsize=figsize,
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        wspace=wspace,
        hspace=hspace,
        has_board_header=has_board_header,
        has_board_subtitle=has_board_subtitle,
        rounded=rounded,
    )

    gkw: dict[str, Any] = {}
    if width_ratios is not None:
        gkw["width_ratios"] = list(width_ratios)
    if height_ratios is not None:
        gkw["height_ratios"] = list(height_ratios)

    with plt.rc_context(rc_params):
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=resolved_size,
            dpi=dpi,
            sharex=sharex,
            sharey=sharey,
            gridspec_kw=gkw or None,
        )

    fig.patch.set_facecolor(colors["back"])
    fig.subplots_adjust(**margins)
    fig._ep_panel_cards = bool(rounded)
    fig._ep_panel_radius = float(radius)
    fig._ep_texture_enabled = bool(texture)
    for ax in fig.axes:
        _style_axis(ax, colors, style=style, rounded=rounded, radius=radius, texture=texture)

    return fig, axes
