"""plots.py - Classe `Plots` (`fp.plots`): todos os 20 graficos com padrao unificado de construcao e entradas universais."""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence
import warnings

import matplotlib.dates as mdates
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import CenteredNorm, Normalize, to_hex, to_rgb, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.stats import gaussian_kde

from .inputs import (
    is_categorical,
    is_datetime,
    is_sequence_not_str,
    melt_wide_columns,
    resolve_category_values,
    resolve_surface_grid,
)
from .layout import normalize_orient
from .theme import blend_colors, contrast_text_color

if TYPE_CHECKING:
    from .core import FolioPlots

_BEZIER_K = 0.5522847498


class _RoundedBar(Rectangle):
    """Barra com cantos externos circularmente arredondados em coordenadas de tela (sem distorcao)."""

    def __init__(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        *,
        orient: str = "v",
        radius_pt: float = 5.0,
        round_all: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(xy, width, height, **kwargs)
        self._ep_orient = orient
        self._ep_radius_pt = max(0.0, float(radius_pt))
        self._ep_round_all = bool(round_all)

    def _build_display_path(self, x0: float, y0: float, x1: float, y1: float, r_px: float) -> MplPath:
        pw = x1 - x0
        ph = y1 - y0
        r = min(r_px, pw * 0.48, ph * 0.48)
        if r <= 0.25:
            verts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
            codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
            return MplPath(verts, codes)

        if self._ep_round_all:
            r_bl = r_br = r_tr = r_tl = r
        elif self._ep_orient == "v":
            if self.get_height() >= 0:
                r_bl, r_br, r_tr, r_tl = 0.0, 0.0, r, r
            else:
                r_bl, r_br, r_tr, r_tl = r, r, 0.0, 0.0
        else:
            if self.get_width() >= 0:
                r_bl, r_br, r_tr, r_tl = 0.0, r, r, 0.0
            else:
                r_bl, r_br, r_tr, r_tl = r, 0.0, 0.0, r

        k = _BEZIER_K
        verts: list[tuple[float, float]] = [(x0 + r_bl, y0)]
        codes: list[int] = [MplPath.MOVETO]

        verts.append((x1 - r_br, y0))
        codes.append(MplPath.LINETO)
        if r_br > 0:
            verts.extend([
                (x1 - r_br * (1.0 - k), y0),
                (x1, y0 + r_br * (1.0 - k)),
                (x1, y0 + r_br),
            ])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])

        verts.append((x1, y1 - r_tr))
        codes.append(MplPath.LINETO)
        if r_tr > 0:
            verts.extend([
                (x1, y1 - r_tr * (1.0 - k)),
                (x1 - r_tr * (1.0 - k), y1),
                (x1 - r_tr, y1),
            ])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])

        verts.append((x0 + r_tl, y1))
        codes.append(MplPath.LINETO)
        if r_tl > 0:
            verts.extend([
                (x0 + r_tl * (1.0 - k), y1),
                (x0, y1 - r_tl * (1.0 - k)),
                (x0, y1 - r_tl),
            ])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])

        verts.append((x0, y0 + r_bl))
        codes.append(MplPath.LINETO)
        if r_bl > 0:
            verts.extend([
                (x0, y0 + r_bl * (1.0 - k)),
                (x0 + r_bl * (1.0 - k), y0),
                (x0 + r_bl, y0),
            ])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])

        verts.append((x0 + r_bl, y0))
        codes.append(MplPath.CLOSEPOLY)
        return MplPath(verts, codes)

    def draw(self, renderer: Any) -> None:
        if not self.get_visible():
            return
        trans = self.get_data_transform()
        x, y = self.get_xy()
        w, h = self.get_width(), self.get_height()
        p0 = trans.transform((x, y))
        p1 = trans.transform((x + w, y + h))
        x0, x1 = min(float(p0[0]), float(p1[0])), max(float(p0[0]), float(p1[0]))
        y0, y1 = min(float(p0[1]), float(p1[1])), max(float(p0[1]), float(p1[1]))
        if x1 - x0 <= 0.0 or y1 - y0 <= 0.0:
            return

        dpi = self.figure.dpi if self.figure is not None else 300.0
        r_px = self._ep_radius_pt * (dpi / 72.0)
        path = self._build_display_path(x0, y0, x1, y1, r_px)

        renderer.open_group("patch", self.get_gid())
        gc = renderer.new_gc()
        ec = self.get_edgecolor()
        lw = float(self.get_linewidth() or 0.0)
        if ec[3] == 0 or lw <= 0:
            gc.set_linewidth(0.0)
        else:
            gc.set_foreground(ec, isRGBA=True)
            gc.set_linewidth(lw)
        gc.set_antialiased(self.get_antialiased())
        hatch = self.get_hatch()
        if hatch:
            gc.set_hatch(hatch)
            if ec[3] > 0:
                gc.set_hatch_color(ec)
        self._set_gc_clip(gc)

        fc = self.get_facecolor() if self.get_fill() else None
        rgb_face = fc if (fc is not None and fc[3] > 0) else None
        renderer.draw_path(gc, path, mtransforms.IdentityTransform(), rgb_face)
        gc.restore()
        renderer.close_group("patch")


def _squarify_layout(
    values: Sequence[float], x: float, y: float, w: float, h: float
) -> list[tuple[float, float, float, float]]:
    """Algoritmo Squarified Treemap puro em Python (Bruls, Huizing, van Wijk)."""
    vals = [float(v) for v in values if v > 0]
    if not vals or w <= 0 or h <= 0:
        return []
    total = sum(vals)
    areas = [v / total * (w * h) for v in vals]

    def _worst(row: list[float], short_side: float) -> float:
        if not row or short_side <= 0:
            return float("inf")
        s = sum(row)
        r_max, r_min = max(row), min(row)
        if r_min <= 0:
            return float("inf")
        s2, w2 = s * s, short_side * short_side
        return max((w2 * r_max) / s2, s2 / (w2 * r_min))

    rects: list[tuple[float, float, float, float]] = []
    rx, ry, rw, rh = x, y, w, h
    idx, n = 0, len(areas)

    while idx < n:
        short = min(rw, rh)
        row = [areas[idx]]
        idx += 1
        while idx < n:
            cand = row + [areas[idx]]
            if _worst(cand, short) <= _worst(row, short):
                row = cand
                idx += 1
            else:
                break

        row_sum = sum(row)
        if rw >= rh:
            strip_w = row_sum / rh if rh > 0 else 0.0
            cur_y = ry + rh
            for a in row:
                bh = a / strip_w if strip_w > 0 else 0.0
                cur_y -= bh
                rects.append((rx, cur_y, strip_w, bh))
            rx += strip_w
            rw = max(0.0, rw - strip_w)
        else:
            strip_h = row_sum / rw if rw > 0 else 0.0
            cur_x = rx
            top_y = ry + rh - strip_h
            for a in row:
                bw = a / strip_h if strip_h > 0 else 0.0
                rects.append((cur_x, top_y, bw, strip_h))
                cur_x += bw
            rh = max(0.0, rh - strip_h)

    return rects


def _beeswarm_offsets(
    vals: np.ndarray,
    radii_y: np.ndarray,
    radii_x: np.ndarray,
    max_spread: float = 0.40,
) -> np.ndarray:
    """Deslocamentos deterministas sem sobreposicao para grafico beeswarm."""
    n = len(vals)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(vals, kind="mergesort")
    offsets = np.zeros(n, dtype=float)
    placed_x: list[float] = []
    placed_y: list[float] = []
    placed_rx: list[float] = []
    placed_ry: list[float] = []

    for rank, i in enumerate(order):
        yi, rxi, ryi = float(vals[i]), float(radii_x[i]), float(radii_y[i])
        conflicts: list[tuple[float, float]] = []
        for px, py, prx, pry in zip(placed_x, placed_y, placed_rx, placed_ry):
            dy = abs(yi - py)
            min_dy = ryi + pry
            if dy < min_dy:
                ratio = min(dy / max(min_dy, 1e-12), 1.0)
                min_dx = (rxi + prx) * float(np.sqrt(max(0.0, 1.0 - ratio * ratio)))
                conflicts.append((px, min_dx))

        if not conflicts:
            best_x = 0.0
        else:
            candidates = [0.0]
            for px, min_dx in conflicts:
                candidates.append(px + min_dx + 1e-4)
                candidates.append(px - min_dx - 1e-4)
            sign_pref = 1.0 if (rank % 2 == 0) else -1.0
            candidates.sort(key=lambda c: (abs(c), 0 if c * sign_pref >= 0 else 1))
            best_x = None
            for cand in candidates:
                if all(abs(cand - px) >= min_dx - 1e-6 for px, min_dx in conflicts):
                    best_x = cand
                    break
            if best_x is None:
                best_x = float(np.clip(candidates[0], -max_spread, max_spread))
            best_x = float(np.clip(best_x, -max_spread, max_spread))

        offsets[i] = best_x
        placed_x.append(best_x)
        placed_y.append(yi)
        placed_rx.append(rxi)
        placed_ry.append(ryi)

    return offsets


class Plots:
    """Catalogo unificado dos 20 graficos do FolioPlots (`fp.plots.*`).

    Padrao consistente em todos os graficos:
    - Sempre recebe `ax` como primeiro argumento e retorna `ax`.
    - Aceita `data` (DataFrame long/wide, dict, Series, arrays, matriz 2D ou funcao) e `x`/`y` (e `z` em 2D/3D).
    - Hierarquia UI/UX padronizada via `main`, `second` e `hue`, adaptada automaticamente ao preset ativo.
    """

    def __init__(self, ctx: FolioPlots) -> None:
        self._ctx = ctx

    def __repr__(self) -> str:
        return f"Plots(preset={self._ctx.preset!r})"

    # ------------------------------------------------------------------
    # Helpers internos de renderizacao de barras e cards
    # ------------------------------------------------------------------

    def _convert_bars_to_rounded(
        self,
        ax: Axes,
        start_idx: int,
        *,
        orient: str = "v",
        radius_pt: float = 5.0,
        stacked: bool = False,
    ) -> None:
        new_rects = [p for p in ax.patches[start_idx:] if isinstance(p, Rectangle) and not isinstance(p, _RoundedBar)]
        if not new_rects:
            return

        outer_ids: set[int] = set()
        if stacked:
            groups: dict[float, list[Rectangle]] = {}
            for r in new_rects:
                key = round(r.get_x() if orient == "v" else r.get_y(), 4)
                groups.setdefault(key, []).append(r)
            for grp in groups.values():
                pos_bars = [b for b in grp if (b.get_height() if orient == "v" else b.get_width()) > 0]
                neg_bars = [b for b in grp if (b.get_height() if orient == "v" else b.get_width()) < 0]
                if pos_bars:
                    top_b = max(pos_bars, key=lambda b: (b.get_y() + b.get_height()) if orient == "v" else (b.get_x() + b.get_width()))
                    outer_ids.add(id(top_b))
                if neg_bars:
                    bot_b = min(neg_bars, key=lambda b: (b.get_y() + b.get_height()) if orient == "v" else (b.get_x() + b.get_width()))
                    outer_ids.add(id(bot_b))

        for rect in new_rects:
            if stacked and id(rect) not in outer_ids:
                continue
            val = rect.get_height() if orient == "v" else rect.get_width()
            if val == 0 or not np.isfinite(val):
                continue
            rb = _RoundedBar(
                rect.get_xy(),
                rect.get_width(),
                rect.get_height(),
                orient=orient,
                radius_pt=radius_pt,
                facecolor=rect.get_facecolor(),
                edgecolor=rect.get_edgecolor(),
                linewidth=rect.get_linewidth(),
                hatch=rect.get_hatch(),
                zorder=rect.get_zorder(),
                label=rect.get_label(),
            )
            rect.remove()
            ax.add_patch(rb)

    def _draw_gradient_bar_patch(
        self,
        ax: Axes,
        rect: Rectangle,
        *,
        color: str,
        orient: str = "h",
        zorder: float = 3.0,
    ) -> None:
        x, y = rect.get_xy()
        w, h = rect.get_width(), rect.get_height()
        if w == 0 or h == 0:
            return
        x0, x1 = min(x, x + w), max(x, x + w)
        y0, y1 = min(y, y + h), max(y, y + h)
        r, g, b = to_rgb(color)
        t = np.linspace(0.0, 1.0, 128)
        al = np.where(
            t < 0.22,
            0.58 + (t / 0.22) * 0.38,
            np.where(t < 0.78, 0.96, 0.96 * (1.0 - (t - 0.78) / 0.22) ** 1.3),
        )
        if orient == "h":
            grad = np.zeros((2, 128, 4), dtype=float)
            grad[:, :, 0], grad[:, :, 1], grad[:, :, 2] = r, g, b
            grad[:, :, 3] = (al[::-1] if w < 0 else al)[None, :]
        else:
            grad = np.zeros((128, 2, 4), dtype=float)
            grad[:, :, 0], grad[:, :, 1], grad[:, :, 2] = r, g, b
            grad[:, :, 3] = (al[::-1] if h < 0 else al)[:, None]

        rect.set_facecolor((r, g, b, 0.0))
        rect.set_edgecolor("none")
        im = ax.imshow(
            grad, aspect="auto", extent=(x0, x1, y0, y1),
            origin="lower", interpolation="bicubic", zorder=zorder,
        )
        im.set_clip_path(rect)

    def _apply_bar_preset_style(
        self,
        rect: Rectangle,
        *,
        col: str,
        role: str,
        bg: str,
        is_stacked: bool = False,
    ) -> None:
        b_style = self._ctx.style.get("bar_style", "editorial")
        if b_style == "blueprint":
            fill_al = 0.26 if role == "main" else (0.18 if role == "second" else 0.09)
            lw = 1.6 if role == "main" else (1.2 if role == "second" else 0.85)
            r, g, b = to_rgb(col)
            rect.set_facecolor((r, g, b, fill_al))
            rect.set_edgecolor(col)
            rect.set_linewidth(lw)
            if role == "main":
                rect.set_hatch("////")
            elif role == "second":
                rect.set_hatch("///")
        elif b_style == "glow":
            fill_al = 0.76 if role == "main" else (0.64 if role == "second" else 0.36)
            lw = 1.65 if role == "main" else (1.25 if role == "second" else 0.85)
            r, g, b = to_rgb(col)
            rect.set_facecolor((r, g, b, fill_al))
            rect.set_edgecolor(col if not is_stacked else bg)
            rect.set_linewidth(lw if not is_stacked else 1.2)
        else:
            rect.set_alpha(0.96 if role != "base" else 0.72)

    def _draw_metric_card(
        self,
        ax: Axes,
        *,
        value: Any,
        label: str = "",
        delta: str = "",
        delta_color: str | None = None,
        subtitle: str = "",
        color: str = "main",
        kind: str | None = None,
        decimals: int = 2,
        rounded: bool = True,
        radius: float = 10.0,
    ) -> None:
        c = self._ctx
        old = getattr(ax, "_ep_metric_card_artists", [])
        c._remove_artists(old)
        ax._ep_metric_card_artists = []

        accent = c._resolve_color(color, c.MAIN)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("none")
        for sp in ax.spines.values():
            sp.set_visible(False)

        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ab = ax.get_window_extent(renderer)
        dpi = fig.dpi
        inch_trans = c._inch_trans(fig)
        x0_in = ab.x0 / dpi
        y0_in = ab.y0 / dpi
        w_in = max(ab.width / dpi, 0.4)
        h_in = max(ab.height / dpi, 0.4)
        r_in = min((float(radius) / 72.0) if rounded else 0.0, w_in * 0.22, h_in * 0.22)

        artists: list[Any] = []
        card_style = c.style.get("card_style", "editorial")
        is_blue = card_style == "titleblock"
        is_ml = card_style == "dark_glow"
        is_amil = card_style == "amil"
        is_amil_dark = card_style == "amil_dark"
        is_amil_any = is_amil or is_amil_dark
        if is_blue:
            r_in = 0.0
        boxstyle = f"round,pad=0.0,rounding_size={r_in}" if r_in > 0 else "square,pad=0.0"
        card_face = "#FFFFFF" if is_amil else c.CARD
        bg_patch = FancyBboxPatch(
            (x0_in, y0_in), w_in, h_in,
            boxstyle=boxstyle, transform=inch_trans,
            facecolor=card_face, edgecolor="#FFFFFF" if is_blue else c.LINE,
            linewidth=1.25 if (is_blue or is_amil_any) else 1.05, zorder=1, clip_on=False,
        )
        fig.add_artist(bg_patch)
        artists.append(bg_patch)

        pad_in = 0.20
        if is_blue:
            div_y = y0_in + h_in - 0.42
            div_line = Line2D(
                [x0_in, x0_in + w_in], [div_y, div_y],
                transform=inch_trans, color="#FFFFFF", linewidth=0.85, alpha=0.72, zorder=2, clip_on=False,
            )
            fig.add_artist(div_line)
            artists.append(div_line)
        else:
            bar_w = min(0.75, w_in * 0.24)
            bar_h = 0.052
            if is_ml:
                glow_bar = Rectangle(
                    (x0_in + pad_in - 0.02, y0_in + h_in - 0.16), bar_w + 0.04, bar_h + 0.04,
                    transform=inch_trans, facecolor=accent, alpha=0.20, edgecolor="none", zorder=1.8, clip_on=False,
                )
                fig.add_artist(glow_bar)
                artists.append(glow_bar)
            bar_patch = Rectangle(
                (x0_in + pad_in, y0_in + h_in - 0.14), bar_w, bar_h,
                transform=inch_trans, facecolor=accent, edgecolor="none", zorder=2, clip_on=False,
            )
            fig.add_artist(bar_patch)
            artists.append(bar_patch)

        if label:
            lbl_y = (y0_in + h_in - 0.22) if is_blue else (y0_in + h_in - 0.34)
            lbl_txt = f"[{label.upper()}]" if is_blue else label.upper()
            artists.append(
                fig.text(
                    x0_in + pad_in, lbl_y, lbl_txt, transform=inch_trans,
                    ha="left", va="center", fontfamily=c.FONT_SUBTITLE,
                    fontsize=8.2 if is_blue else 8.4, fontweight="bold",
                    color=c.SECOND if is_blue else c.LABEL, zorder=3, parse_math=False,
                )
            )

        if kind is not None and isinstance(value, (int, float, np.number)):
            val_str = c._fmt_num(float(value), kind=kind, decimals=decimals)
        else:
            val_str = str(value)

        artists.append(
            fig.text(
                x0_in + pad_in, y0_in + h_in * 0.46, val_str, transform=inch_trans,
                ha="left", va="center", fontfamily=c.FONT_TITLE,
                fontsize=24.5 if len(val_str) <= 10 else 19.5, fontweight="bold",
                color=accent if is_amil_any else c.TEXT, zorder=3, parse_math=False,
            )
        )

        if delta or subtitle:
            if delta_color is not None:
                d_col = c._resolve_color(delta_color, accent)
            elif isinstance(delta, str) and delta.strip().startswith("-"):
                d_col = c.NEG if is_amil_any else c.MAIN
            elif isinstance(delta, str) and delta.strip().startswith("+"):
                d_col = c.POS if is_amil_any else c.SECOND
            else:
                d_col = accent

            y_bot = y0_in + 0.24
            x_sub_in = x0_in + pad_in
            if delta:
                t_delta = fig.text(
                    x0_in + pad_in, y_bot, str(delta), transform=inch_trans,
                    ha="left", va="center", fontfamily=c.FONT_LEGEND,
                    fontsize=9.4, fontweight="bold", color=d_col, zorder=3, parse_math=False,
                )
                artists.append(t_delta)
                fig.canvas.draw()
                d_box = t_delta.get_window_extent(fig.canvas.get_renderer())
                x_sub_in = (d_box.x1 / dpi) + 0.12
            if subtitle:
                artists.append(
                    fig.text(
                        x_sub_in, y_bot, str(subtitle), transform=inch_trans,
                        ha="left", va="center", fontfamily=c.FONT_SUBTITLE,
                        fontsize=8.5, color=c.LABEL, zorder=3, parse_math=False,
                    )
                )

        ax._ep_metric_card_artists = artists

    # ------------------------------------------------------------------
    # 1. BAR (1D, 2D, agrupado, empilhado, normalizado 100%, wide, dict, gradiente, arredondado)
    # ------------------------------------------------------------------

    def bar(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: str | None = None,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        orient: str | None = None,
        width: float = 0.58,
        agg: str = "mean",
        stacked: bool = False,
        normalize: bool = False,
        rounded: bool | None = None,
        radius: float | None = None,
        clean_axis: bool | None = None,
        gradient: bool = False,
        *,
        pos: Any = None,
        neg: Any = None,
    ) -> Axes:
        """Barras com hierarquia de destaque (`main`, `second`, `pos`, `neg`), wide/long DataFrames, dict, empilhamento e gradiente."""
        c = self._ctx
        ori_explicit = normalize_orient(orient) if orient is not None else None
        use_rounded = c.rounded if rounded is None else bool(rounded)
        bar_radius = min(float(radius) if radius is not None else c.radius, 7.0)
        bg = c._surface_bg(ax)

        # Suporte a dicionario {categoria: valor}
        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            cats, vals = resolve_category_values(data, order=order, chart_name="bar")
            return self.bar(
                ax, cats, vals, main=main, second=second, orient=ori_explicit or "v",
                width=width, rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis, gradient=gradient,
                pos=pos, neg=neg,
            )

        # Suporte a DataFrame wide `y=['col1', 'col2']`
        if isinstance(data, pd.DataFrame) and is_sequence_not_str(y) and hue is None:
            long_df, x_col, val_col, var_col = melt_wide_columns(data, x, y)
            res = self.bar(
                ax, long_df, x=x_col, y=val_col, hue=var_col, order=order, main=main, second=second,
                orient=ori_explicit, width=width, agg=agg, stacked=stacked, normalize=normalize,
                rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis, gradient=gradient,
                pos=pos, neg=neg,
            )
            if res.get_ylabel() == val_col:
                res.set_ylabel("")
            if res.get_xlabel() == val_col:
                res.set_xlabel("")
            return res

        if data is None:
            if x is None and y is None:
                raise ValueError("Informe `data` ou `x`/`y` para `bar`.")
            if x is not None and y is not None:
                return self.bar(
                    ax, x, y, order=order, main=main, second=second,
                    orient=ori_explicit, width=width, rounded=use_rounded, radius=bar_radius,
                    clean_axis=clean_axis, gradient=gradient, pos=pos, neg=neg,
                )
            s_only = pd.Series(x if x is not None else y)
            ori_auto = ori_explicit or ("v" if x is not None else "h")
            return self.bar(
                ax, s_only, order=order, main=main, second=second,
                orient=ori_auto, width=width, rounded=use_rounded, radius=bar_radius,
                clean_axis=clean_axis, gradient=gradient, pos=pos, neg=neg,
            )

        if isinstance(data, pd.Series) and x is None and y is None:
            cats, vals = resolve_category_values(data, order=order, chart_name="bar")
            return self.bar(
                ax, cats, vals, main=main, second=second, orient=ori_explicit or "v",
                width=width, rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis, gradient=gradient,
                pos=pos, neg=neg,
            )

        if not isinstance(data, pd.DataFrame):
            if x is None and y is None:
                cats, vals = resolve_category_values(data, order=order, chart_name="bar")
                return self.bar(
                    ax, cats, vals, main=main, second=second, orient=ori_explicit or "v",
                    width=width, rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis, gradient=gradient,
                    pos=pos, neg=neg,
                )
            raw_a = list(data)
            raw_b = list(x if x is not None else y)
            # Detecta automaticamente caso (vals, cats) invertido
            if is_categorical(raw_b) and not is_categorical(raw_a):
                raw_cats, raw_vals = raw_b, np.asarray(raw_a, dtype=float)
                ori = ori_explicit or "h"
            else:
                raw_cats, raw_vals = raw_a, np.asarray(raw_b, dtype=float)
                ori = ori_explicit or "v"

            ax._ep_bar_orient = ori
            ax._ep_bar_stacked = False
            if order is not None:
                val_map = dict(zip(raw_cats, raw_vals))
                cats = list(order)
                vals = np.asarray([val_map.get(k, 0.0) for k in cats], dtype=float)
            else:
                cats = raw_cats
                vals = raw_vals

            cmap = c._palette_map(cats, main=main, second=second, pos=pos, neg=neg, values=vals)
            cat_pos = np.arange(len(cats), dtype=float)
            grid_axes = getattr(ax, "_ep_grid_axes", set())
            z_col, z_alpha = c._zero_line_color()
            n_before = len(ax.patches)

            for i, (cat, val) in enumerate(zip(cats, vals)):
                col = cmap[cat]
                role = c._color_role(col)
                zo = 4 if role == "main" else (3.5 if role == "second" else 3)
                cont = ax.bar([cat_pos[i]], [val], color=col, width=width, zorder=zo) if ori == "v" else ax.barh([cat_pos[i]], [val], color=col, height=width, zorder=zo)
                for rect in cont:
                    if gradient:
                        self._draw_gradient_bar_patch(ax, rect, color=col, orient=ori, zorder=zo)
                    else:
                        self._apply_bar_preset_style(rect, col=col, role=role, bg=bg)

            if use_rounded and not gradient:
                self._convert_bars_to_rounded(ax, n_before, orient=ori, radius_pt=bar_radius)

            if ori == "v":
                ax.axhline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
                ax.set_xticks(cat_pos)
                ax.set_xticklabels([str(ct) for ct in cats])
                ax._ep_x_cat_map = {str(ct): float(i) for i, ct in enumerate(cats)}
                hide_ticks = ("y" not in grid_axes) if clean_axis is None else bool(clean_axis)
                if hide_ticks:
                    ax.set_yticks([])
                    if "left" in ax.spines:
                        ax.spines["left"].set_visible(False)
            else:
                ax.axvline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
                ax.set_yticks(cat_pos)
                ax.set_yticklabels([str(ct) for ct in cats])
                ax._ep_y_cat_map = {str(ct): float(i) for i, ct in enumerate(cats)}
                ax.margins(y=0.07)
                hide_ticks = ("x" not in grid_axes) if clean_axis is None else bool(clean_axis)
                if hide_ticks:
                    ax.set_xticks([])
                    if "bottom" in ax.spines:
                        ax.spines["bottom"].set_visible(False)
                ax.tick_params(axis="y", length=0)
            c._style_axis_fonts(ax)
            return ax

        # DataFrame: se nenhum x/y for passado, usa 1ª (e 2ª) coluna automaticamente
        if x is None and y is None:
            if data.shape[1] == 1:
                x = data.columns[0]
            elif data.shape[1] >= 2:
                x, y = data.columns[0], data.columns[1]
            else:
                raise ValueError("DataFrame vazio informado para `bar`.")

        if x is None or y is None:
            cat_col = x if x is not None else y
            ori = ori_explicit or ("v" if x is not None else "h")
            ax._ep_bar_orient = ori
            cats = list(order) if order is not None else list(data[cat_col].value_counts().index)

            if hue is None:
                counts = data[cat_col].value_counts()
                self.bar(
                    ax, cats, [counts.get(k, 0) for k in cats],
                    main=main, second=second, orient=ori, width=width,
                    rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis, gradient=gradient,
                    pos=pos, neg=neg,
                )
            elif stacked:
                self._plot_stacked_bar(
                    ax, data, cat_col=cat_col, num_col=None, hue=hue, cats=cats,
                    main=main, second=second, orient=ori, width=width, agg="count",
                    normalize=normalize, rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis,
                    pos=pos, neg=neg,
                )
            else:
                ax._ep_bar_stacked = False
                hues = list(dict.fromkeys(data[hue].dropna()))
                cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
                cx, cy = (cat_col, None) if ori == "v" else (None, cat_col)
                n_before = len(ax.patches)
                sns.countplot(
                    data=data, x=cx, y=cy, hue=hue, order=cats, hue_order=hues,
                    palette=cmap, saturation=1.0, edgecolor=bg, linewidth=1.2, ax=ax, zorder=3,
                )
                if c.style.get("bar_style") in ("blueprint", "glow"):
                    for rect in ax.patches[n_before:]:
                        if isinstance(rect, Rectangle):
                            fc_hex = to_hex(rect.get_facecolor()[:3], keep_alpha=False).upper()
                            self._apply_bar_preset_style(rect, col=fc_hex, role=c._color_role(fc_hex), bg=bg)
                if use_rounded:
                    self._convert_bars_to_rounded(ax, n_before, orient=ori, radius_pt=bar_radius)
                if ori == "v":
                    c._expand_ylim_top(ax, 0.22)
                c._sort_hue_legend(ax, cmap)
            ax.set_xlabel("") if ori == "v" else ax.set_ylabel("")
            c._style_axis_fonts(ax)
            return ax

        y_cat = is_categorical(data[y]) and not is_categorical(data[x])
        cat_col, num_col = (y, x) if y_cat else (x, y)
        ori = ori_explicit or ("h" if y_cat else "v")
        ax._ep_bar_orient = ori
        cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))

        if hue is None:
            agg_df = data.groupby(cat_col, observed=False)[num_col].agg(agg)
            self.bar(
                ax, cats, [agg_df.get(k, 0) for k in cats],
                main=main, second=second, orient=ori, width=width,
                rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis, gradient=gradient,
                pos=pos, neg=neg,
            )
        elif stacked:
            self._plot_stacked_bar(
                ax, data, cat_col=cat_col, num_col=num_col, hue=hue, cats=cats,
                main=main, second=second, orient=ori, width=width, agg=agg,
                normalize=normalize, rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis,
                pos=pos, neg=neg,
            )
        else:
            ax._ep_bar_stacked = False
            hues = list(dict.fromkeys(data[hue].dropna()))
            hue_means = [float(data.loc[data[hue] == h, num_col].agg(agg)) for h in hues]
            cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg, values=hue_means)
            bx, by = (cat_col, num_col) if ori == "v" else (num_col, cat_col)
            n_before = len(ax.patches)
            sns.barplot(
                data=data, x=bx, y=by, hue=hue, order=cats, hue_order=hues,
                estimator=agg, errorbar=None, palette=cmap, saturation=1.0,
                edgecolor=bg, linewidth=1.2, ax=ax, zorder=3,
            )
            if c.style.get("bar_style") in ("blueprint", "glow"):
                for rect in ax.patches[n_before:]:
                    if isinstance(rect, Rectangle):
                        fc_hex = to_hex(rect.get_facecolor()[:3], keep_alpha=False).upper()
                        self._apply_bar_preset_style(rect, col=fc_hex, role=c._color_role(fc_hex), bg=bg)
            if use_rounded:
                self._convert_bars_to_rounded(ax, n_before, orient=ori, radius_pt=bar_radius)
            z_col, z_alpha = c._zero_line_color()
            if ori == "h":
                ax.axvline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
                ax.set_ylabel("")
            else:
                ax.axhline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
                c._expand_ylim_top(ax, 0.22)
                ax.set_xlabel("")
            c._sort_hue_legend(ax, cmap)

        c._style_axis_fonts(ax)
        return ax

    def _plot_stacked_bar(
        self,
        ax: Axes,
        data: pd.DataFrame,
        *,
        cat_col: str,
        num_col: str | None,
        hue: str,
        cats: list[Any],
        main: Any,
        second: Any,
        orient: str,
        width: float,
        agg: str,
        normalize: bool,
        rounded: bool,
        radius: float,
        clean_axis: bool | None,
        pos: Any = None,
        neg: Any = None,
    ) -> None:
        c = self._ctx
        ax._ep_bar_orient = orient
        ax._ep_bar_stacked = True
        hues = list(dict.fromkeys(data[hue].dropna()))
        bg = c._surface_bg(ax)

        if num_col is None:
            piv = pd.crosstab(data[cat_col], data[hue]).reindex(index=cats, columns=hues, fill_value=0).astype(float)
        else:
            piv = (
                data.pivot_table(index=cat_col, columns=hue, values=num_col, aggfunc=agg, observed=False)
                .reindex(index=cats, columns=hues)
                .fillna(0.0)
                .astype(float)
            )

        hue_sums = [float(piv[h].sum()) for h in hues]
        cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg, values=hue_sums)

        if normalize:
            row_sums = piv.abs().sum(axis=1).replace(0, np.nan)
            piv = piv.div(row_sums, axis=0).fillna(0.0) * 100.0

        hues_stack = sorted(hues, key=lambda h: 0 if cmap[h] in (c.MAIN, c.POS, c.NEG) else (1 if cmap[h] == c.SECOND else 2))
        cat_pos = np.arange(len(cats), dtype=float)
        base_pos = np.zeros(len(cats), dtype=float)
        base_neg = np.zeros(len(cats), dtype=float)
        n_before = len(ax.patches)

        for h in hues_stack:
            vals = piv[h].to_numpy(dtype=float)
            starts = np.where(vals >= 0, base_pos, base_neg)
            col = cmap[h]
            role = c._color_role(col)
            al = 0.96 if role != "base" else 0.72
            if orient == "v":
                cont = ax.bar(cat_pos, vals, bottom=starts, width=width, color=col, alpha=al, edgecolor=bg, linewidth=1.2, label=str(h), zorder=3)
            else:
                cont = ax.barh(cat_pos, vals, left=starts, height=width, color=col, alpha=al, edgecolor=bg, linewidth=1.2, label=str(h), zorder=3)
            if c.style.get("bar_style") in ("blueprint", "glow"):
                for rect in cont:
                    self._apply_bar_preset_style(rect, col=col, role=role, bg=bg, is_stacked=True)
            base_pos = np.where(vals >= 0, base_pos + vals, base_pos)
            base_neg = np.where(vals < 0, base_neg + vals, base_neg)

        if rounded:
            self._convert_bars_to_rounded(ax, n_before, orient=orient, radius_pt=radius, stacked=True)

        z_col, z_alpha = c._zero_line_color()
        grid_axes = getattr(ax, "_ep_grid_axes", set())
        if orient == "v":
            ax.axhline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
            ax.set_xticks(cat_pos)
            ax.set_xticklabels([str(ct) for ct in cats])
            ax._ep_x_cat_map = {str(ct): float(i) for i, ct in enumerate(cats)}
            c._expand_ylim_top(ax, 0.22)
            hide_ticks = ("y" not in grid_axes) if clean_axis is None else bool(clean_axis)
            if hide_ticks and not normalize:
                ax.set_yticks([])
            if normalize:
                ax.set_ylim(0, 118)
                ax.set_yticks([0, 20, 40, 60, 80, 100])
                c.elements.format(ax, "y", "pct", 0)
        else:
            ax.axvline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
            ax.set_yticks(cat_pos)
            ax.set_yticklabels([str(ct) for ct in cats])
            ax._ep_y_cat_map = {str(ct): float(i) for i, ct in enumerate(cats)}
            c._expand_ylim_top(ax, 0.16)
            hide_ticks = ("x" not in grid_axes) if clean_axis is None else bool(clean_axis)
            if hide_ticks and not normalize:
                ax.set_xticks([])
            if normalize:
                ax.set_xlim(0, 108)
                ax.set_xticks([0, 20, 40, 60, 80, 100])
                c.elements.format(ax, "x", "pct", 0)
        c._sort_hue_legend(ax, cmap)

    # ------------------------------------------------------------------
    # 2. LOLLIPOP (1D, 2D, agrupado via hue, dict, vertical/horizontal)
    # ------------------------------------------------------------------

    def lollipop(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: str | None = None,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        orient: str | None = None,
        agg: str = "mean",
        marker_size: float = 95.0,
        clean_axis: bool | None = None,
        *,
        pos: Any = None,
        neg: Any = None,
    ) -> Axes:
        """Lollipop com contraste entre destaque e contexto; suporta 1D, 2D, dict, `hue`, `pos` e `neg`."""
        c = self._ctx
        ori_explicit = normalize_orient(orient) if orient is not None else None
        bg = c._surface_bg(ax)

        # Suporte a DataFrame wide `y=['col1', 'col2']`
        if isinstance(data, pd.DataFrame) and is_sequence_not_str(y) and hue is None:
            long_df, x_col, val_col, var_col = melt_wide_columns(data, x, y)
            return self.lollipop(
                ax, long_df, x=x_col, y=val_col, hue=var_col, order=order, main=main, second=second,
                orient=ori_explicit, agg=agg, marker_size=marker_size, clean_axis=clean_axis,
                pos=pos, neg=neg,
            )

        # Multi-serie com `hue` em DataFrame (dodged lollipops)
        if isinstance(data, pd.DataFrame) and hue is not None:
            if x is None or y is None:
                cat_col = x if x is not None else y
                if cat_col is None:
                    raise ValueError("Informe `x` ou `y` para `lollipop` com `hue`.")
                ori = ori_explicit or ("v" if x is not None else "h")
                cats = list(order) if order is not None else list(data[cat_col].value_counts().index)
                hues = list(dict.fromkeys(data[hue].dropna()))
                piv = pd.crosstab(data[cat_col], data[hue]).reindex(index=cats, columns=hues, fill_value=0).astype(float)
            else:
                y_cat = is_categorical(data[y]) and not is_categorical(data[x])
                cat_col, num_col = (y, x) if y_cat else (x, y)
                ori = ori_explicit or ("h" if y_cat else "v")
                cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))
                hues = list(dict.fromkeys(data[hue].dropna()))
                piv = (
                    data.pivot_table(index=cat_col, columns=hue, values=num_col, aggfunc=agg, observed=False)
                    .reindex(index=cats, columns=hues)
                    .fillna(0.0)
                    .astype(float)
                )

            hue_means = [float(piv[h].mean()) for h in hues]
            cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg, values=hue_means)
            cat_pos = np.arange(len(cats), dtype=float)
            n_h = len(hues)
            offsets = np.linspace(-0.24, 0.24, n_h) if n_h > 1 else [0.0]
            z_col, z_alpha = c._zero_line_color()
            lolli_pts: list[tuple[float, float, float, str, bool, str]] = []
            handles: list[Any] = []
            leg_labels: list[str] = []

            if ori == "h":
                ax.axvline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=2)
            else:
                ax.axhline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=2)

            for hi, h_name in enumerate(hues):
                col = cmap[h_name]
                role = c._color_role(col)
                lw = 2.6 if role == "main" else (2.0 if role == "second" else 1.4)
                al = 0.98 if role == "main" else (0.90 if role == "second" else 0.62)
                sz = marker_size * (1.05 if role == "main" else (0.88 if role == "second" else 0.60))
                zo = 5 if role == "main" else (4 if role == "second" else 3)
                off = float(offsets[hi])
                for i, cat in enumerate(cats):
                    val = float(piv.loc[cat, h_name])
                    if ori == "h":
                        c._draw_glow_line(ax, [0.0, val], [i + off, i + off], color=col, linewidth=lw, alpha=al, zorder=zo)
                        c._draw_styled_marker(ax, [val], [i + off], color=col, size=sz, bg=bg, role=role, alpha=al, zorder=zo + 0.5)
                        lolli_pts.append((val, float(i + off), val, col, role == "base", "h"))
                    else:
                        c._draw_glow_line(ax, [i + off, i + off], [0.0, val], color=col, linewidth=lw, alpha=al, zorder=zo)
                        c._draw_styled_marker(ax, [i + off], [val], color=col, size=sz, bg=bg, role=role, alpha=al, zorder=zo + 0.5)
                        lolli_pts.append((float(i + off), val, val, col, role == "base", "v"))
                handles.append(Line2D([0], [0], color=col, marker="o", linewidth=lw, markersize=6, label=str(h_name)))
                leg_labels.append(str(h_name))

            if ori == "h":
                ax.set_yticks(cat_pos)
                ax.set_yticklabels([str(ct) for ct in cats])
                ax._ep_y_cat_map = {str(ct): float(i) for i, ct in enumerate(cats)}
                ax.tick_params(axis="y", length=0)
                if "left" in ax.spines:
                    ax.spines["left"].set_visible(False)
            else:
                ax.set_xticks(cat_pos)
                ax.set_xticklabels([str(ct) for ct in cats])
                ax._ep_x_cat_map = {str(ct): float(i) for i, ct in enumerate(cats)}
                c._expand_ylim_top(ax, 0.18)

            ax._ep_lollipop_points = lolli_pts
            c._style_hue_legend(ax, handles=handles, labels=leg_labels)
            c._style_axis_fonts(ax)
            return ax

        # Caso padrao (1 serie): dict, Series, arrays ou DataFrame
        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            cats, vals = resolve_category_values(data, order=order, chart_name="lollipop")
            ori = ori_explicit or "h"
        elif data is None:
            if x is None and y is None:
                raise ValueError("Informe `data` ou `x`/`y` para `lollipop`.")
            cats, vals = resolve_category_values(None, x=x, y=y, order=order, chart_name="lollipop")
            ori = ori_explicit or ("h" if (y is not None and (x is None or is_categorical(y))) else "v")
        elif isinstance(data, pd.Series) and x is None and y is None:
            cats, vals = resolve_category_values(data, order=order, chart_name="lollipop")
            ori = ori_explicit or "h"
        elif isinstance(data, pd.DataFrame):
            if x is None and y is None and data.shape[1] >= 2:
                x, y = data.columns[0], data.columns[1]
            if x is None or y is None:
                cat_col = x if x is not None else y
                counts = data[cat_col].value_counts()
                cats = list(order) if order is not None else list(counts.index)
                vals = np.asarray([counts.get(k, 0) for k in cats], dtype=float)
                ori = ori_explicit or ("v" if x is not None else "h")
            else:
                y_cat = is_categorical(data[y]) and not is_categorical(data[x])
                cat_col, num_col = (y, x) if y_cat else (x, y)
                ori = ori_explicit or ("h" if y_cat else "v")
                cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))
                agg_df = data.groupby(cat_col, observed=False)[num_col].agg(agg)
                vals = np.asarray([agg_df.get(k, 0) for k in cats], dtype=float)
        else:
            cats, vals = resolve_category_values(data, x=x, y=y, order=order, chart_name="lollipop")
            ori = ori_explicit or "h"

        cmap = c._palette_map(cats, main=main, second=second, pos=pos, neg=neg, values=vals)
        cat_pos = np.arange(len(cats), dtype=float)
        z_col, z_alpha = c._zero_line_color()
        grid_axes = getattr(ax, "_ep_grid_axes", set())
        lolli_pts = []

        if ori == "h":
            ax.axvline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=2)
            for i, (cat, val) in enumerate(zip(cats, vals)):
                col = cmap[cat]
                role = c._color_role(col)
                lw = 3.0 if role == "main" else (2.3 if role == "second" else 1.5)
                al = 0.98 if role == "main" else (0.90 if role == "second" else 0.62)
                sz = marker_size * (1.25 if role == "main" else (1.0 if role == "second" else 0.65))
                zo = 5 if role == "main" else (4 if role == "second" else 3)
                c._draw_glow_line(ax, [0.0, float(val)], [float(i), float(i)], color=col, linewidth=lw, alpha=al, zorder=zo)
                c._draw_styled_marker(ax, [float(val)], [float(i)], color=col, size=sz, bg=bg, role=role, alpha=al, zorder=zo + 0.5)
                lolli_pts.append((float(val), float(i), float(val), col, role == "base", "h"))
            ax.set_yticks(cat_pos)
            ax.set_yticklabels([str(ct) for ct in cats])
            ax._ep_y_cat_map = {str(ct): float(i) for i, ct in enumerate(cats)}
            ax.tick_params(axis="y", length=0)
            if "left" in ax.spines:
                ax.spines["left"].set_visible(False)
            if clean_axis is True or (clean_axis is None and "x" not in grid_axes):
                ax.set_xlim(min(0.0, float(vals.min())) * 1.08, max(0.0, float(vals.max())) * 1.15)
        else:
            ax.axhline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=2)
            for i, (cat, val) in enumerate(zip(cats, vals)):
                col = cmap[cat]
                role = c._color_role(col)
                lw = 3.0 if role == "main" else (2.3 if role == "second" else 1.5)
                al = 0.98 if role == "main" else (0.90 if role == "second" else 0.62)
                sz = marker_size * (1.25 if role == "main" else (1.0 if role == "second" else 0.65))
                zo = 5 if role == "main" else (4 if role == "second" else 3)
                c._draw_glow_line(ax, [float(i), float(i)], [0.0, float(val)], color=col, linewidth=lw, alpha=al, zorder=zo)
                c._draw_styled_marker(ax, [float(i)], [float(val)], color=col, size=sz, bg=bg, role=role, alpha=al, zorder=zo + 0.5)
                lolli_pts.append((float(i), float(val), float(val), col, role == "base", "v"))
            ax.set_xticks(cat_pos)
            ax.set_xticklabels([str(ct) for ct in cats])
            ax._ep_x_cat_map = {str(ct): float(i) for i, ct in enumerate(cats)}
            if clean_axis is True or (clean_axis is None and "y" not in grid_axes):
                ax.set_ylim(min(0.0, float(vals.min())) * 1.08, max(0.0, float(vals.max())) * 1.15)

        ax._ep_lollipop_points = lolli_pts
        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 3. HIST (1D vertical/horizontal, dict, hue, main='max', arredondado)
    # ------------------------------------------------------------------

    def hist(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        hue: Any = None,
        main: Any = None,
        second: Any = None,
        bins: int | Sequence[float] | str = 16,
        kde: bool = True,
        rounded: bool | None = None,
        radius: float | None = None,
        *,
        y: Any = None,
        pos: Any = None,
        neg: Any = None,
    ) -> Axes:
        """Histograma univariado vertical/horizontal (`main='max'` destaca o bin modal) ou multi-grupo (`hue`/dict)."""
        c = self._ctx
        use_rounded = c.rounded if rounded is None else bool(rounded)
        bar_radius = min(float(radius) if radius is not None else c.radius, 5.0)
        bg = c._surface_bg(ax)

        # Suporte a dicionario {grupo: valores}
        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            rows = [{"_x": float(v), "_hue": k} for k, arr in data.items() for v in arr]
            return self.hist(
                ax, pd.DataFrame(rows), x="_x", hue="_hue", main=main, second=second,
                bins=bins, kde=kde, rounded=use_rounded, radius=bar_radius, pos=pos, neg=neg,
            )

        # Modo horizontal quando `y` e informado sem `x`
        orient_h = (y is not None and x is None)
        if data is None:
            if orient_h:
                data, y = y, None
            elif x is not None:
                data, x = x, None
            else:
                raise ValueError("Informe `data` ou `x`/`y` para `hist`.")

        col_target = y if orient_h else x
        bar_ori = "h" if orient_h else "v"

        if hue is None:
            if isinstance(data, pd.DataFrame):
                if col_target is None:
                    num_cols = list(data.select_dtypes(include=[np.number]).columns)
                    if not num_cols:
                        raise ValueError("Nenhuma coluna numerica encontrada no DataFrame para `hist`.")
                    col_target = num_cols[0]
                vals = data[col_target].dropna()
            else:
                vals = pd.Series(data).dropna()

            is_modal = isinstance(main, str) and main.lower() == "max"
            col_bar = c.BASE if is_modal else (c.POS if pos is True else (c.NEG if neg is True else (c.MAIN if main else (c.SECOND if second else c.BASE))))
            col_kde = c.POS if pos is True else (c.NEG if neg is True else (c.TEXT if (main and not is_modal) else c.MAIN))
            n_before = len(ax.patches)
            sns.histplot(
                x=None if orient_h else vals,
                y=vals if orient_h else None,
                bins=bins, stat="density" if kde else "count",
                color=col_bar, alpha=0.64 if is_modal else (0.90 if (main or second or pos is True or neg is True) else 0.72),
                edgecolor=bg, linewidth=1.4, ax=ax, zorder=3,
            )
            if is_modal:
                new_bars = [p for p in ax.patches[n_before:] if isinstance(p, Rectangle)]
                if new_bars:
                    max_m = max((p.get_width() if orient_h else p.get_height()) for p in new_bars)
                    for p in new_bars:
                        metric = p.get_width() if orient_h else p.get_height()
                        if np.isclose(metric, max_m):
                            p.set_facecolor(c.MAIN)
                            p.set_alpha(0.95)
                            if c.style.get("bar_style") in ("blueprint", "glow"):
                                self._apply_bar_preset_style(p, col=c.MAIN, role="main", bg=bg)
                        elif c.style.get("bar_style") in ("blueprint", "glow"):
                            self._apply_bar_preset_style(p, col=c.BASE, role="base", bg=bg)
            elif c.style.get("bar_style") in ("blueprint", "glow"):
                role_h = "main" if main else ("second" if second else "base")
                for p in ax.patches[n_before:]:
                    if isinstance(p, Rectangle):
                        self._apply_bar_preset_style(p, col=col_bar, role=role_h, bg=bg)
            if use_rounded:
                self._convert_bars_to_rounded(ax, n_before, orient=bar_ori, radius_pt=bar_radius)
            if kde and vals.nunique() > 1:
                n_ln_before = len(ax.lines)
                sns.kdeplot(x=None if orient_h else vals, y=vals if orient_h else None, color=col_kde, linewidth=2.6, bw_adjust=1.15, ax=ax, zorder=5)
                if c.style.get("line_glow", False):
                    for ln in list(ax.lines[n_ln_before:]):
                        c._draw_glow_line(ax, ln.get_xdata(), ln.get_ydata(), color=col_kde, linewidth=2.6, alpha=0.96, zorder=5)
                        ln.remove()
                if orient_h:
                    ax.set_xticks([])
                    ax.set_xlabel("")
                else:
                    ax.set_yticks([])
                    ax.set_ylabel("")
                    if "left" in ax.spines:
                        ax.spines["left"].set_visible(False)
        else:
            df_h = (
                data[[col_target, hue]].dropna()
                if isinstance(data, pd.DataFrame)
                else pd.DataFrame({"x": pd.Series(data).values, "hue": pd.Series(hue).values}).dropna()
            )
            x_col, h_col = (col_target, hue) if isinstance(data, pd.DataFrame) else ("x", "hue")
            hues = list(dict.fromkeys(df_h[h_col]))
            cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
            bin_edges = np.histogram_bin_edges(df_h[x_col], bins=bins)
            ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] in (c.MAIN, c.POS, c.NEG) else (1 if cmap[h] == c.SECOND else 0))

            for i, h in enumerate(ordem_plot):
                sub = df_h.loc[df_h[h_col] == h, x_col]
                col = cmap[h]
                role = c._color_role(col)
                alpha_bar = 0.28 if role == "main" else (0.22 if role == "second" else 0.12)
                lw_kde = 2.8 if role == "main" else (2.2 if role == "second" else 1.4)
                al_kde = 0.96 if role == "main" else (0.88 if role == "second" else 0.55)
                n_before = len(ax.patches)
                sns.histplot(
                    x=None if orient_h else sub,
                    y=sub if orient_h else None,
                    bins=bin_edges, stat="density" if kde else "count",
                    color=col, alpha=alpha_bar, edgecolor=bg,
                    linewidth=0.8, label=str(h), ax=ax, zorder=3 + i,
                )
                if use_rounded:
                    self._convert_bars_to_rounded(ax, n_before, orient=bar_ori, radius_pt=min(bar_radius, 4.0))
                if kde and sub.nunique() > 1:
                    sns.kdeplot(
                        x=None if orient_h else sub, y=sub if orient_h else None,
                        color=col, linewidth=lw_kde, alpha=al_kde, bw_adjust=1.15, ax=ax, zorder=6 + i,
                    )
            if kde:
                if orient_h:
                    ax.set_xticks([])
                    ax.set_xlabel("")
                else:
                    ax.set_yticks([])
                    ax.set_ylabel("")
            c._sort_hue_legend(ax, cmap)

        if not orient_h:
            c._expand_ylim_top(ax, 0.18)
        else:
            c._expand_xlim_right(ax, 0.18)
        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 4. KDEPLOT (1D vertical/horizontal, 2D bivariado contorno, dict, hue)
    # ------------------------------------------------------------------

    def kdeplot(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        hue: Any = None,
        main: Any = None,
        second: Any = None,
        *,
        y: Any = None,
        levels: int = 12,
        pos: Any = None,
        neg: Any = None,
    ) -> Axes:
        """Densidade KDE 1D (vertical/horizontal, multi-grupo via `hue`/dict) ou 2D (quando `x` e `y` sao numericos)."""
        c = self._ctx

        # Caso 2D bivariado: ambos `x` e `y` informados (e numericos)
        if x is not None and y is not None:
            return self.contour(ax, data=data, x=x, y=y, levels=levels)

        # Suporte a dicionario {grupo: valores}
        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            rows = [{"_x": float(v), "_hue": k} for k, arr in data.items() for v in arr]
            return self.kdeplot(ax, pd.DataFrame(rows), x="_x", hue="_hue", main=main, second=second, pos=pos, neg=neg)

        orient_h = (y is not None and x is None)
        if data is None:
            if orient_h:
                data, y = y, None
            elif x is not None:
                data, x = x, None
            else:
                raise ValueError("Informe `data` ou `x`/`y` para `kdeplot`.")

        col_target = y if orient_h else x

        if hue is None:
            if isinstance(data, pd.DataFrame):
                if col_target is None:
                    num_cols = list(data.select_dtypes(include=[np.number]).columns)
                    if not num_cols:
                        raise ValueError("Nenhuma coluna numerica encontrada no DataFrame para `kdeplot`.")
                    col_target = num_cols[0]
                vals = data[col_target].dropna()
            else:
                vals = pd.Series(data).dropna()
            col = c.POS if pos is True else (c.NEG if neg is True else (c.MAIN if main else (c.SECOND if second else c.BASE)))
            n_ln_b = len(ax.lines)
            sns.kdeplot(
                x=None if orient_h else vals, y=vals if orient_h else None,
                fill=True, color=col, alpha=0.28, linewidth=2.7, bw_adjust=1.15, ax=ax, zorder=3,
            )
            if c.style.get("line_glow", False):
                for ln in list(ax.lines[n_ln_b:]):
                    c._draw_glow_line(ax, ln.get_xdata(), ln.get_ydata(), color=col, linewidth=2.7, alpha=0.96, zorder=4)
                    ln.remove()
        else:
            df_k = (
                data[[col_target, hue]].dropna()
                if isinstance(data, pd.DataFrame)
                else pd.DataFrame({"x": pd.Series(data).values, "hue": pd.Series(hue).values}).dropna()
            )
            x_col, h_col = (col_target, hue) if isinstance(data, pd.DataFrame) else ("x", "hue")
            hues = list(dict.fromkeys(df_k[h_col]))
            cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
            ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] in (c.MAIN, c.POS, c.NEG) else (1 if cmap[h] == c.SECOND else 0))

            for i, h in enumerate(ordem_plot):
                sub = df_k.loc[df_k[h_col] == h, x_col]
                col = cmap[h]
                role = c._color_role(col)
                fill_al = 0.26 if role == "main" else (0.18 if role == "second" else 0.09)
                lw = 2.8 if role == "main" else (2.2 if role == "second" else 1.5)
                n_ln_b = len(ax.lines)
                sns.kdeplot(
                    x=None if orient_h else sub, y=sub if orient_h else None,
                    fill=True, color=col, alpha=fill_al, linewidth=lw,
                    bw_adjust=1.15, label=str(h), ax=ax, zorder=3 + i,
                )
                if c.style.get("line_glow", False) and role != "base":
                    for ln in list(ax.lines[n_ln_b:]):
                        c._draw_glow_line(ax, ln.get_xdata(), ln.get_ydata(), color=col, linewidth=lw, alpha=0.96, label=str(h), zorder=4 + i)
                        ln.remove()
            c._sort_hue_legend(ax, cmap)

        if orient_h:
            ax.set_xticks([])
            ax.set_xlabel("")
            c._expand_xlim_right(ax, 0.20)
        else:
            ax.set_yticks([])
            ax.set_ylabel("")
            if "left" in ax.spines:
                ax.spines["left"].set_visible(False)
            c._expand_ylim_top(ax, 0.20)
        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 5. BOXPLOT (1D, 2D cat+num v/h, 3D hue, dict, wide DataFrame)
    # ------------------------------------------------------------------

    def boxplot(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        points: bool = True,
        *,
        pos: Any = None,
        neg: Any = None,
    ) -> Axes:
        """Boxplot translucido com suporte a 1D, 2D (vertical/horizontal), `hue`, dict e DataFrames wide."""
        c = self._ctx

        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            rows = [{"_cat": k, "_val": float(v)} for k, arr in data.items() for v in arr]
            return self.boxplot(ax, pd.DataFrame(rows), x="_cat", y="_val", order=order, main=main, second=second, points=points, pos=pos, neg=neg)

        if isinstance(data, pd.DataFrame) and x is None and y is None:
            num_cols = list(data.select_dtypes(include=[np.number]).columns)
            if not num_cols:
                raise ValueError("Nenhuma coluna numerica encontrada no DataFrame para `boxplot`.")
            if len(num_cols) == 1:
                x = num_cols[0]
            else:
                long_df = data[num_cols].melt(var_name="_var", value_name="_val").dropna()
                return self.boxplot(ax, long_df, x="_var", y="_val", order=order or num_cols, main=main, second=second, points=points, pos=pos, neg=neg)

        if data is None:
            if x is not None and y is not None:
                data = pd.DataFrame({"x": x, "y": y})
                x, y = "x", "y"
            elif x is not None:
                data, x = x, None
            elif y is not None:
                data = pd.DataFrame({"y": y})
                y = "y"
            else:
                raise ValueError("Informe `data` ou `x`/`y` para `boxplot`.")

        bg = c._surface_bg(ax)
        is_blue = c.preset == "blue"
        is_ml = c.preset == "ml"
        box_edge = "#FFFFFF" if is_blue else bg
        med_col = "#FFFFFF" if is_blue else (c.BACK if is_ml else bg)
        box_kw = dict(
            width=0.46 if hue is None else 0.62,
            showfliers=False,
            zorder=3,
            ax=ax,
            boxprops={"alpha": 0.28 if is_blue else 0.78, "edgecolor": box_edge, "linewidth": 1.35},
            whiskerprops={"color": c.LABEL, "linewidth": 1.2},
            capprops={"color": c.LABEL, "linewidth": 1.2},
            medianprops={"color": med_col, "linewidth": 2.4},
        )
        strip_kw = dict(size=3.6, alpha=0.32, jitter=0.18, ax=ax, zorder=2)

        if x is None or y is None:
            if hue is not None:
                if x is None and y is None:
                    vals, hue_vals, orient_h = pd.Series(data), pd.Series(hue), True
                else:
                    col_num = x if x is not None else y
                    vals, hue_vals, orient_h = data[col_num], data[hue], (x is not None)
                box_uni = {**box_kw, "width": 0.42, "boxprops": {"alpha": 0.46, "edgecolor": box_edge, "linewidth": 1.4}}
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="vert: bool was deprecated", module="seaborn")
                    if orient_h:
                        sns.boxplot(x=vals.dropna(), color=c.BASE, **box_uni)
                        ax.set_ylim(-0.62, 0.72)
                        ax.set_yticks([])
                    else:
                        sns.boxplot(y=vals.dropna(), color=c.BASE, **box_uni)
                        ax.set_xlim(-0.62, 0.72)
                        ax.set_xticks([])
                if points:
                    c._scatter_univariate_hue(ax, vals, hue_vals, orient_h=orient_h, main=main, second=second, pos=pos, neg=neg)
                c._style_axis_fonts(ax)
                return ax

            col = c.POS if pos is True else (c.NEG if neg is True else (c.MAIN if main else (c.SECOND if second else c.BASE)))
            if x is None and y is None:
                if points:
                    sns.stripplot(x=data, color=col, **strip_kw)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="vert: bool was deprecated", module="seaborn")
                    sns.boxplot(x=data, color=col, **box_kw)
                ax.set_yticks([])
            else:
                if points:
                    sns.stripplot(data=data, x=x, y=y, color=col, **strip_kw)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="vert: bool was deprecated", module="seaborn")
                    sns.boxplot(data=data, x=x, y=y, color=col, **box_kw)
                ax.set_yticks([]) if x is not None else ax.set_xticks([])
            c._style_axis_fonts(ax)
            return ax

        y_cat = is_categorical(data[y]) and not is_categorical(data[x])
        cat_col = y if y_cat else x
        cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))
        n_patches_before = len(ax.patches)

        if hue is None:
            cmap = c._palette_map(cats, main=main, second=second, pos=pos, neg=neg)
            if points:
                sns.stripplot(data=data, x=x, y=y, hue=cat_col, order=cats, palette=cmap, dodge=False, **strip_kw)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="vert: bool was deprecated", module="seaborn")
                sns.boxplot(data=data, x=x, y=y, hue=cat_col, order=cats, palette=cmap, dodge=False, **box_kw)
            base_rgb = to_rgb(c.BASE)
            for p in ax.patches[n_patches_before:]:
                fc = p.get_facecolor()
                p.set_alpha((0.20 if is_blue else 0.48) if np.allclose(fc[:3], base_rgb, atol=0.06) else (0.36 if is_blue else 0.86))
            if ax.get_legend():
                ax.get_legend().remove()
        else:
            hues = list(dict.fromkeys(data[hue].dropna()))
            cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
            if points:
                sns.stripplot(data=data, x=x, y=y, hue=hue, order=cats, hue_order=hues, palette=cmap, dodge=True, **strip_kw)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="vert: bool was deprecated", module="seaborn")
                sns.boxplot(data=data, x=x, y=y, hue=hue, order=cats, hue_order=hues, palette=cmap, dodge=True, **box_kw)
            base_rgb = to_rgb(c.BASE)
            for p in ax.patches[n_patches_before:]:
                fc = p.get_facecolor()
                p.set_alpha(0.48 if np.allclose(fc[:3], base_rgb, atol=0.06) else 0.86)
            if not y_cat:
                c._expand_ylim_top(ax, 0.16)
            handles, labels = ax.get_legend_handles_labels()
            n_h = len(hues)
            c._style_hue_legend(ax, handles=handles[-n_h:], labels=labels[-n_h:])

        ax.set_ylabel("") if y_cat else ax.set_xlabel("")
        if y == "_val":
            ax.set_ylabel("")
        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 6. VIOLINPLOT (1D, 2D cat+num v/h, 3D split hue, dict, wide DataFrame)
    # ------------------------------------------------------------------

    def violinplot(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        points: bool | None = None,
        clip_q: float | None = 0.98,
        cut: float = 0.0,
        *,
        pos: Any = None,
        neg: Any = None,
    ) -> Axes:
        """Violin plot translucido com suporte a 1D, 2D, split `hue`, dict e DataFrames wide."""
        c = self._ctx

        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            rows = [{"_cat": k, "_val": float(v)} for k, arr in data.items() for v in arr]
            return self.violinplot(
                ax, pd.DataFrame(rows), x="_cat", y="_val", order=order,
                main=main, second=second, points=points, clip_q=clip_q, cut=cut, pos=pos, neg=neg,
            )

        if isinstance(data, pd.DataFrame) and x is None and y is None:
            num_cols = list(data.select_dtypes(include=[np.number]).columns)
            if not num_cols:
                raise ValueError("Nenhuma coluna numerica encontrada no DataFrame para `violinplot`.")
            if len(num_cols) == 1:
                x = num_cols[0]
            else:
                long_df = data[num_cols].melt(var_name="_var", value_name="_val").dropna()
                return self.violinplot(
                    ax, long_df, x="_var", y="_val", order=order or num_cols,
                    main=main, second=second, points=points, clip_q=clip_q, cut=cut, pos=pos, neg=neg,
                )

        if data is None:
            if x is not None and y is not None:
                data = pd.DataFrame({"x": x, "y": y})
                x, y = "x", "y"
            elif x is not None:
                data, x = x, None
            elif y is not None:
                data = pd.DataFrame({"y": y})
                y = "y"
            else:
                raise ValueError("Informe `data` ou `x`/`y` para `violinplot`.")

        show_pts = (hue is not None and (x is None or y is None)) if points is None else bool(points)
        bg = c._surface_bg(ax)

        if x is None or y is None:
            if hue is not None:
                if x is None and y is None:
                    vals, hue_vals, orient_h = pd.Series(data), pd.Series(hue), True
                else:
                    col_num = x if x is not None else y
                    vals, hue_vals, orient_h = data[col_num], data[hue], (x is not None)
                col_v = c.BASE
            else:
                if x is None and y is None:
                    vals, orient_h = pd.Series(data), True
                else:
                    col_num = x if x is not None else y
                    vals, orient_h = data[col_num], (x is not None)
                hue_vals = None
                col_v = c.POS if pos is True else (c.NEG if neg is True else (c.MAIN if main else (c.SECOND if second else c.BASE)))

            vals_clean = vals.dropna()
            vals_p = vals_clean[vals_clean <= vals_clean.quantile(clip_q)] if clip_q is not None else vals_clean
            n_col_before = len(ax.collections)
            sns.violinplot(
                x=vals_p if orient_h else None, y=None if orient_h else vals_p,
                color=col_v, inner=None, width=0.55, bw_adjust=1.2, cut=cut, linewidth=0, ax=ax, zorder=2,
            )
            for poly in ax.collections[n_col_before:]:
                poly.set_facecolor(col_v)
                poly.set_alpha(0.28)
                poly.set_edgecolor(col_v)
                poly.set_linewidth(1.5)

            p05, q1, med, q3, p95 = np.percentile(vals_clean, [5, 25, 50, 75, 95])
            if orient_h:
                ax.hlines(0, p05, p95, color=col_v, linewidth=1.4, zorder=3)
                ax.plot([q1, q3], [0, 0], color=col_v, linewidth=5.5, solid_capstyle="round", zorder=4)
                ax.scatter([med], [0], color=bg, edgecolor=col_v, s=46, linewidth=1.8, zorder=5)
                ax.set_ylim(-0.68, 0.78)
                ax.set_yticks([])
            else:
                ax.vlines(0, p05, p95, color=col_v, linewidth=1.4, zorder=3)
                ax.plot([0, 0], [q1, q3], color=col_v, linewidth=5.5, solid_capstyle="round", zorder=4)
                ax.scatter([0], [med], color=bg, edgecolor=col_v, s=46, linewidth=1.8, zorder=5)
                ax.set_xlim(-0.68, 0.78)
                ax.set_xticks([])

            if show_pts:
                if hue_vals is not None:
                    c._scatter_univariate_hue(ax, vals, hue_vals, orient_h=orient_h, main=main, second=second, pos=pos, neg=neg)
                else:
                    sns.stripplot(
                        x=vals_clean if orient_h else None, y=None if orient_h else vals_clean,
                        color=col_v, size=3.5, alpha=0.38, jitter=0.14, ax=ax, zorder=6,
                    )
            c._style_axis_fonts(ax)
            return ax

        y_cat = is_categorical(data[y]) and not is_categorical(data[x])
        cat_col, num_col = (y, x) if y_cat else (x, y)
        cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))

        grp_cols = [cat_col, hue] if hue is not None else [cat_col]
        df_p = data[grp_cols + [num_col]].dropna().copy()
        if clip_q is not None:
            lim = df_p.groupby(grp_cols, observed=False)[num_col].transform(lambda s: s.quantile(clip_q))
            df_p = df_p[df_p[num_col] <= lim]

        if hue is None:
            cmap = c._palette_map(cats, main=main, second=second, pos=pos, neg=neg)
            n_col_before = len(ax.collections)
            sns.violinplot(
                data=df_p, x=x, y=y, hue=cat_col, order=cats, palette=cmap,
                inner=None, dodge=False, width=0.72, bw_adjust=1.2, cut=cut, linewidth=0, ax=ax, zorder=2,
            )
            if ax.get_legend():
                ax.get_legend().remove()

            cats_validos = [ct for ct in cats if len(df_p[df_p[cat_col] == ct]) > 0]
            for poly, cat in zip(ax.collections[n_col_before:], cats_validos):
                col = cmap[cat]
                role = c._color_role(col)
                poly.set_facecolor(col)
                poly.set_alpha(0.36 if role == "main" else (0.28 if role == "second" else 0.16))
                poly.set_edgecolor(col)
                poly.set_linewidth(1.9 if role == "main" else (1.5 if role == "second" else 1.1))

            if show_pts:
                sns.stripplot(
                    data=data, x=x, y=y, hue=cat_col, order=cats, palette=cmap,
                    dodge=False, size=3.4, alpha=0.35, jitter=0.14, ax=ax, zorder=3,
                )
                if ax.get_legend():
                    ax.get_legend().remove()

            for i, cat in enumerate(cats):
                vals = data.loc[data[cat_col] == cat, num_col].dropna().to_numpy()
                if len(vals) == 0:
                    continue
                p05, q1, med, q3, p95 = np.percentile(vals, [5, 25, 50, 75, 95])
                col = cmap[cat]
                role = c._color_role(col)
                iqr_lw = 6.5 if role == "main" else (5.5 if role == "second" else 4.2)
                med_s = 52 if role == "main" else (46 if role == "second" else 38)
                if y_cat:
                    ax.hlines(i, p05, p95, color=col, linewidth=1.4, alpha=0.85, zorder=4)
                    ax.plot([q1, q3], [i, i], color=col, linewidth=iqr_lw, solid_capstyle="round", zorder=5)
                    ax.scatter([med], [i], color=bg, edgecolor=col, s=med_s, linewidth=1.8, zorder=6)
                else:
                    ax.vlines(i, p05, p95, color=col, linewidth=1.4, alpha=0.85, zorder=4)
                    ax.plot([i, i], [q1, q3], color=col, linewidth=iqr_lw, solid_capstyle="round", zorder=5)
                    ax.scatter([i], [med], color=bg, edgecolor=col, s=med_s, linewidth=1.8, zorder=6)
        else:
            hues = list(dict.fromkeys(data[hue].dropna()))
            cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
            n_col_before = len(ax.collections)
            n_ln_before = len(ax.lines)
            sns.violinplot(
                data=df_p, x=x, y=y, hue=hue, order=cats, hue_order=hues, palette=cmap,
                split=(len(hues) == 2), inner="quartile", width=0.76, bw_adjust=1.2, cut=cut,
                linewidth=1.3, ax=ax, zorder=2,
            )
            for poly in ax.collections[n_col_before:]:
                poly.set_alpha(0.58)
                poly.set_edgecolor(bg)
                poly.set_linewidth(1.4)
            for ln in ax.lines[n_ln_before:]:
                ln.set_color(bg)
                ln.set_linewidth(1.4)
            if show_pts:
                sns.stripplot(
                    data=data, x=x, y=y, hue=hue, order=cats, hue_order=hues, palette=cmap,
                    dodge=True, size=3.3, alpha=0.38, jitter=0.14, ax=ax, zorder=3,
                )
            if not y_cat:
                c._expand_ylim_top(ax, 0.16)
            handles, labels = ax.get_legend_handles_labels()
            n_h = len(hues)
            c._style_hue_legend(ax, handles=handles[:n_h], labels=labels[:n_h])

        ax.set_ylabel("") if y_cat else ax.set_xlabel("")
        if y == "_val":
            ax.set_ylabel("")
        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 7. SCATTERPLOT (2D num/cat/date, 3D via `z=`, hue, size, highlight, elipse, Pareto, diagonais)
    # ------------------------------------------------------------------

    def _draw_scatter_3d(
        self,
        ax: Axes,
        xv: np.ndarray,
        yv: np.ndarray,
        zv: np.ndarray,
        *,
        hue_vals: np.ndarray | None = None,
        size_vals: np.ndarray | None = None,
        main: Any = None,
        second: Any = None,
        pos: Any = None,
        neg: Any = None,
        elev: float = 28.0,
        azim: float = -45.0,
    ) -> Axes:
        """Dispersao 3D ortografica com grade de piso, hastes verticais sutis e profundidade ordenada."""
        c = self._ctx
        bg = c._surface_bg(ax)

        x_lo, x_hi = float(np.min(xv)), float(np.max(xv))
        y_lo, y_hi = float(np.min(yv)), float(np.max(yv))
        z_lo, z_hi = float(np.min(zv)), float(np.max(zv))
        xn = (xv - x_lo) / ((x_hi - x_lo) or 1.0) * 2.0 - 1.0
        yn = (yv - y_lo) / ((y_hi - y_lo) or 1.0) * 2.0 - 1.0
        zn = (zv - z_lo) / ((z_hi - z_lo) or 1.0) * 1.1

        el, az = np.deg2rad(float(elev)), np.deg2rad(float(azim))
        cos_a, sin_a = float(np.cos(az)), float(np.sin(az))
        cos_e, sin_e = float(np.cos(el)), float(np.sin(el))

        def _proj(px: np.ndarray, py: np.ndarray, pz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xr = px * cos_a - py * sin_a
            yr = px * sin_a + py * cos_a
            return xr, yr * sin_e + pz * cos_e, yr * cos_e - pz * sin_e

        # Grade de piso 3D limpa (z = 0)
        ticks_g = np.linspace(-1.0, 1.0, 5)
        floor_segs = []
        for tg in ticks_g:
            u1, v1, _ = _proj(np.array([-1.0, 1.0]), np.array([tg, tg]), np.array([0.0, 0.0]))
            u2, v2, _ = _proj(np.array([tg, tg]), np.array([-1.0, 1.0]), np.array([0.0, 0.0]))
            floor_segs.append(np.column_stack([u1, v1]))
            floor_segs.append(np.column_stack([u2, v2]))
        g_col = "#FFFFFF" if c.preset == "blue" else c.LINE
        ax.add_collection(LineCollection(floor_segs, colors=g_col, linewidths=0.65, alpha=0.45, zorder=1))

        pu, pv, pd_depth = _proj(xn, yn, zn)
        fu, fv, _ = _proj(xn, yn, np.zeros_like(zn))

        # Hastes de projecao ao piso para facilitar percepcao de altura 3D
        stems = [np.array([[fu[i], fv[i]], [pu[i], pv[i]]]) for i in range(len(pu))]
        ax.add_collection(LineCollection(stems, colors=c.LABEL, linewidths=0.55, linestyle=":", alpha=0.32, zorder=2))

        if size_vals is not None and float(np.nanmax(size_vals)) > 0:
            szs = (size_vals / float(np.nanmax(size_vals))) * 140.0 + 26.0
        else:
            szs = np.full(len(pu), 62.0)

        order_d = np.argsort(-pd_depth)
        is_blue = c.preset == "blue"
        is_ml = c.style.get("line_glow", False)

        if hue_vals is None:
            col = c.POS if pos is True else (c.NEG if neg is True else (c.MAIN if (main or not second) else c.SECOND))
            if is_ml:
                ax.scatter(pu[order_d], pv[order_d], color=col, s=szs[order_d] * 2.1, alpha=0.14, edgecolors="none", zorder=3.5)
            ax.scatter(
                pu[order_d], pv[order_d],
                color=bg if is_blue else col, s=szs[order_d], alpha=0.92,
                edgecolor=col if is_blue else bg, linewidth=1.4 if is_blue else 0.85, zorder=4,
            )
        elif not is_categorical(hue_vals):
            hv = np.asarray(hue_vals, dtype=float)
            h_fin = hv[np.isfinite(hv)]
            is_div = h_fin.size > 0 and float(h_fin.min()) < 0.0 < float(h_fin.max())
            sc = ax.scatter(
                pu[order_d], pv[order_d], c=hv[order_d], s=szs[order_d],
                cmap=c._cmap("diverging" if is_div else "sequential"),
                norm=CenteredNorm(vcenter=0.0) if is_div else None,
                alpha=0.92, edgecolors=bg, linewidths=0.8, zorder=4,
            )
            cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.04, pad=0.03)
            cbar.outline.set_visible(False)
            cbar.ax.tick_params(length=0, labelsize=8.3, colors=c.LABEL)
        else:
            hues = list(dict.fromkeys(hue_vals))
            cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
            for h_name in hues:
                mask = (hue_vals == h_name)
                col = cmap[h_name]
                role = c._color_role(col)
                if is_ml and role == "main":
                    ax.scatter(pu[mask], pv[mask], color=col, s=szs[mask] * 2.2, alpha=0.14, edgecolors="none", zorder=3.5)
                ax.scatter(
                    pu[mask], pv[mask], color=bg if is_blue else col, s=szs[mask],
                    alpha=0.94 if role != "base" else 0.55,
                    edgecolor=col if is_blue else bg, linewidth=1.4 if is_blue else 0.85,
                    label=str(h_name), zorder=5 if role == "main" else 4,
                )
            c._sort_hue_legend(ax, cmap)

        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        return ax

    def _draw_scatter_overlays(
        self,
        ax: Axes,
        df_c: pd.DataFrame,
        x: str,
        y: str,
        *,
        labels: str | Sequence[str] | None = None,
        highlight_mask: np.ndarray | None = None,
        ellipse: bool | float | str | Sequence[Any] = False,
        ellipse_by: str | None = None,
        ellipse_groups: Any = None,
        ellipse_style: str = "dashed",
        hue_col: str | None = None,
        hue_cmap: Mapping[Any, str] | None = None,
        main: Any = None,
        second: Any = None,
        pos: Any = None,
        neg: Any = None,
        frontier: bool | str = False,
        diagonal: bool | Sequence[float] = False,
        show_r: bool = False,
    ) -> None:
        c = self._ctx
        if is_categorical(df_c[x]) or is_categorical(df_c[y]):
            return
        xv = np.asarray(mdates.date2num(df_c[x].to_list()), dtype=float) if is_datetime(df_c[x]) else df_c[x].to_numpy(dtype=float)
        yv = np.asarray(mdates.date2num(df_c[y].to_list()), dtype=float) if is_datetime(df_c[y]) else df_c[y].to_numpy(dtype=float)
        if len(xv) == 0:
            return
        bg = c._surface_bg(ax)
        bg_r, bg_g, bg_b = to_rgb(bg)
        is_dark_bg = (0.299 * bg_r + 0.587 * bg_g + 0.114 * bg_b) < 0.45
        is_ml = c.style.get("line_glow", False)

        # Resolve modo da elipse: desativada, global, por categoria ou subconjunto de grupos
        ellipse_active = (
            (ellipse is not False and ellipse is not None)
            or (ellipse_by is not None)
            or (ellipse_groups is not None)
        )
        ellipse_conf = 0.95
        ellipse_group_col: str | None = None
        selected_groups: list[Any] | None = None
        force_global_ellipse = False

        if ellipse_by is not None:
            eb_str = str(ellipse_by).strip()
            if ellipse_by in df_c.columns:
                ellipse_group_col = ellipse_by
            elif eb_str.lower() in ("all", "global", "total"):
                force_global_ellipse = True
            else:
                raise ValueError(f"Coluna '{ellipse_by}' informada em `ellipse_by` nao encontrada nos dados.")

        if isinstance(ellipse, str):
            e_str = ellipse.strip()
            if ellipse_by is None and e_str in df_c.columns:
                ellipse_group_col = e_str
            elif e_str.lower() in ("all", "global", "total"):
                force_global_ellipse = True
                ellipse_group_col = None
            else:
                cand_col = ellipse_group_col or hue_col
                if cand_col is not None:
                    cand_vals = list(dict.fromkeys(df_c[cand_col].dropna()))
                    cand_strs = {str(v) for v in cand_vals}
                    if ellipse in cand_vals or e_str in cand_strs:
                        ellipse_group_col = cand_col
                        selected_groups = [ellipse]
                    else:
                        raise ValueError(
                            f"Elipse '{ellipse}' nao encontrada como coluna nem como categoria em '{cand_col}'. "
                            f"Categorias disponiveis: {cand_vals}"
                        )
                else:
                    raise ValueError(
                        f"Coluna ou categoria de elipse '{ellipse}' nao encontrada nos dados. "
                        "Use True, um nivel de confianca (ex.: 0.90), 'all', o nome de uma coluna "
                        "ou uma categoria de `hue`/`ellipse_by`."
                    )
        elif isinstance(ellipse, (list, tuple, set, np.ndarray, pd.Index, pd.Series)):
            cand_col = ellipse_group_col or hue_col
            if cand_col is None:
                raise ValueError(
                    "Para passar uma lista de grupos em `ellipse`, informe tambem `hue` ou `ellipse_by`."
                )
            ellipse_group_col = cand_col
            selected_groups = list(ellipse)
        elif isinstance(ellipse, bool):
            ellipse_conf = 0.95
        elif ellipse is not None:
            ellipse_conf = max(0.50, min(0.999, float(ellipse)))

        if ellipse_groups is not None:
            if isinstance(ellipse_groups, (list, tuple, set, np.ndarray, pd.Index, pd.Series)):
                selected_groups = list(ellipse_groups)
            else:
                selected_groups = [ellipse_groups]
            if ellipse_group_col is None:
                if hue_col is not None:
                    ellipse_group_col = hue_col
                    force_global_ellipse = False
                else:
                    raise ValueError(
                        "Para filtrar grupos com `ellipse_groups`, informe tambem `hue` ou `ellipse_by`."
                    )

        if (not force_global_ellipse) and ellipse_group_col is None and ellipse_active and hue_col is not None:
            ellipse_group_col = hue_col

        e_style = str(ellipse_style).strip().lower()
        if e_style == "solid":
            e_style = "soft"
        if e_style not in ("dashed", "soft"):
            raise ValueError(f"ellipse_style='{ellipse_style}' invalido. Use 'dashed' (padrao) ou 'soft'.")

        def _fit_and_draw_ellipse(
            pts_e: np.ndarray,
            *,
            fill_color: str,
            edge_color: str,
            fill_alpha: float,
            edge_alpha: float,
            edge_lw: float,
            zorder: float,
            halo_alpha: float = 0.0,
            glow: bool = False,
        ) -> tuple[float, float, float, float] | None:
            pts_fin = pts_e[np.all(np.isfinite(pts_e), axis=1)]
            if len(pts_fin) < 3:
                return None
            cov = np.cov(pts_fin, rowvar=False)
            if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
                return None
            eigvals, eigvecs = np.linalg.eigh(cov)
            ord_e = np.argsort(eigvals)[::-1]
            eigvals = np.maximum(eigvals[ord_e], 1e-12)
            eigvecs = eigvecs[:, ord_e]
            chi2_val = float(-2.0 * np.log(1.0 - ellipse_conf))
            mean_xy = np.mean(pts_fin, axis=0)
            ang_rad = float(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
            ang_deg = float(np.degrees(ang_rad))
            w_e = 2.0 * float(np.sqrt(chi2_val * eigvals[0]))
            h_e = 2.0 * float(np.sqrt(chi2_val * eigvals[1]))
            cx, cy = float(mean_xy[0]), float(mean_xy[1])
            cos_a, sin_a = float(np.cos(ang_rad)), float(np.sin(ang_rad))
            rx = 0.5 * float(np.hypot(w_e * cos_a, h_e * sin_a))
            ry = 0.5 * float(np.hypot(w_e * sin_a, h_e * cos_a))

            # Preenchimento suave em degrade radial do centro para a borda
            can_radial = (
                rx > 1e-12
                and ry > 1e-12
                and ax.get_xscale() == "linear"
                and ax.get_yscale() == "linear"
            )
            if can_radial:
                pad_g = 1.03
                rx_g, ry_g = rx * pad_g, ry * pad_g
                grid_n = 180
                gx = np.linspace(cx - rx_g, cx + rx_g, grid_n)
                gy = np.linspace(cy - ry_g, cy + ry_g, grid_n)
                XX, YY = np.meshgrid(gx, gy)
                dx_g, dy_g = XX - cx, YY - cy
                u_g = (dx_g * cos_a + dy_g * sin_a) / max(w_e * 0.5, 1e-9)
                v_g = (-dx_g * sin_a + dy_g * cos_a) / max(h_e * 0.5, 1e-9)
                r_g = np.hypot(u_g, v_g)
                r_col, g_col, b_col = to_rgb(fill_color)
                rgba = np.zeros((grid_n, grid_n, 4), dtype=float)
                rgba[:, :, 0] = r_col
                rgba[:, :, 1] = g_col
                rgba[:, :, 2] = b_col
                inside = np.clip((1.0 - r_g) / 0.035, 0.0, 1.0)
                p_exp = 1.15 if e_style == "soft" else 1.10
                base_f = 0.24 if e_style == "soft" else 0.25
                radial = base_f + (1.0 - base_f) * (np.clip(1.0 - r_g * r_g, 0.0, 1.0) ** p_exp)
                rgba[:, :, 3] = fill_alpha * radial * inside
                im = ax.imshow(
                    rgba,
                    extent=(cx - rx_g, cx + rx_g, cy - ry_g, cy + ry_g),
                    origin="lower",
                    aspect="auto",
                    interpolation="bilinear",
                    zorder=zorder,
                )
                im.sticky_edges.x[:] = []
                im.sticky_edges.y[:] = []
            else:
                ax.add_patch(
                    Ellipse(
                        (cx, cy), w_e, h_e, angle=ang_deg,
                        facecolor=fill_color, edgecolor="none", alpha=fill_alpha * 0.65, zorder=zorder,
                    )
                )

            if glow:
                ax.add_patch(
                    Ellipse(
                        (cx, cy), w_e, h_e, angle=ang_deg,
                        facecolor="none", edgecolor=edge_color, linestyle="-",
                        linewidth=edge_lw + 2.4, alpha=0.13, zorder=zorder + 0.02,
                    )
                )
            elif halo_alpha > 0.0:
                ax.add_patch(
                    Ellipse(
                        (cx, cy), w_e, h_e, angle=ang_deg,
                        facecolor="none", edgecolor=edge_color, linestyle="-",
                        linewidth=edge_lw + 1.5, alpha=halo_alpha, zorder=zorder + 0.03,
                    )
                )

            contour_ls = "-" if e_style == "soft" else (0, (4.5, 3.5))
            ax.add_patch(
                Ellipse(
                    (cx, cy), w_e, h_e, angle=ang_deg,
                    facecolor="none", edgecolor=edge_color, linestyle=contour_ls,
                    linewidth=edge_lw, alpha=edge_alpha, zorder=zorder + 0.06,
                )
            )
            return (cx - rx, cx + rx, cy - ry, cy + ry)

        if ellipse_active and len(xv) >= 3:
            # Preserva os limites originais dos pontos antes de `imshow` recalcular margens
            orig_xl, orig_xh = ax.get_xlim()
            orig_yl, orig_yh = ax.get_ylim()
            ell_bounds: list[tuple[float, float, float, float]] = []
            if ellipse_group_col is not None:
                all_grps = list(dict.fromkeys(df_c[ellipse_group_col].dropna()))
                if selected_groups is not None:
                    sel_set = set(selected_groups)
                    sel_str = {str(v) for v in selected_groups}
                    grps = [g for g in all_grps if g in sel_set or str(g) in sel_str]
                    if not grps:
                        raise ValueError(
                            f"Nenhum grupo de {selected_groups!r} encontrado na coluna '{ellipse_group_col}'. "
                            f"Disponiveis: {all_grps}"
                        )
                else:
                    grps = all_grps
                if hue_cmap is not None and ellipse_group_col == hue_col:
                    e_cmap = dict(hue_cmap)
                else:
                    e_cmap = c._palette_map(grps, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
                ordem_e = sorted(
                    grps,
                    key=lambda g: 2 if e_cmap.get(g) in (c.MAIN, c.POS, c.NEG) else (1 if e_cmap.get(g) == c.SECOND else 0),
                )
                drawn_groups: list[tuple[Any, str]] = []
                for idx_g, grp in enumerate(ordem_e):
                    g_mask = (df_c[ellipse_group_col] == grp).to_numpy(dtype=bool)
                    pts_g = np.column_stack([xv[g_mask], yv[g_mask]])
                    if highlight_mask is not None:
                        sub_hl = highlight_mask[g_mask]
                        if np.sum(~sub_hl) >= 3:
                            pts_g = pts_g[~sub_hl]
                    col_g = e_cmap.get(grp, c.BASE)
                    role_g = c._color_role(col_g)
                    if e_style == "soft":
                        if role_g == "main":
                            f_al = 0.24 if is_dark_bg else 0.18
                            e_al = 0.54 if is_dark_bg else 0.44
                            e_lw = 1.10
                            h_al = 0.14 if is_dark_bg else 0.10
                            edge_c = col_g
                        elif role_g == "second":
                            f_al = 0.18 if is_dark_bg else 0.14
                            e_al = 0.46 if is_dark_bg else 0.38
                            e_lw = 1.00
                            h_al = 0.10 if is_dark_bg else 0.08
                            edge_c = col_g
                        elif role_g == "other":
                            f_al = 0.17 if is_dark_bg else 0.13
                            e_al = 0.42 if is_dark_bg else 0.34
                            e_lw = 0.95
                            h_al = 0.09 if is_dark_bg else 0.07
                            edge_c = col_g
                        else:
                            f_al = 0.11 if is_dark_bg else 0.09
                            e_al = 0.32 if is_dark_bg else 0.26
                            e_lw = 0.85
                            h_al = 0.05
                            edge_c = c.LABEL
                    else:
                        h_al = 0.0
                        if role_g == "main":
                            f_al = 0.21 if is_dark_bg else 0.15
                            e_al = 0.62 if is_dark_bg else 0.54
                            e_lw = 1.15 if is_dark_bg else 1.10
                            edge_c = col_g
                        elif role_g == "second":
                            f_al = 0.16 if is_dark_bg else 0.12
                            e_al = 0.54 if is_dark_bg else 0.46
                            e_lw = 1.05
                            edge_c = col_g
                        elif role_g == "other":
                            f_al = 0.15 if is_dark_bg else 0.11
                            e_al = 0.48 if is_dark_bg else 0.42
                            e_lw = 1.00
                            edge_c = col_g
                        else:
                            f_al = 0.10 if is_dark_bg else 0.08
                            e_al = 0.38 if is_dark_bg else 0.34
                            e_lw = 0.90
                            edge_c = c.LABEL
                    b_e = _fit_and_draw_ellipse(
                        pts_g,
                        fill_color=col_g,
                        edge_color=edge_c,
                        fill_alpha=f_al,
                        edge_alpha=e_al,
                        edge_lw=e_lw,
                        zorder=1.50 + idx_g * 0.08,
                        halo_alpha=h_al,
                        glow=bool(is_ml and role_g == "main"),
                    )
                    if b_e is not None:
                        ell_bounds.append(b_e)
                        drawn_groups.append((grp, edge_c))

                # Se nao ha legenda de `hue` (elipses criadas via `ellipse="col"` ou `ellipse_by="col"`),
                # adiciona legenda limpa com traco correspondente ao estilo da elipse.
                if drawn_groups and hue_col is None and ax.get_legend() is None:
                    drawn_ord = sorted(
                        drawn_groups,
                        key=lambda item: (
                            0 if e_cmap.get(item[0]) in (c.MAIN, c.POS, c.NEG)
                            else (1 if e_cmap.get(item[0]) == c.SECOND else 2)
                        ),
                    )
                    leg_ls = "-" if e_style == "soft" else (0, (4.5, 3.5))
                    e_handles = [
                        Line2D([0], [0], color=ec, linestyle=leg_ls, linewidth=1.6)
                        for _, ec in drawn_ord
                    ]
                    e_labels = [str(g) for g, _ in drawn_ord]
                    leg_title = "" if ellipse_group_col == "_ellipse_by" else str(ellipse_group_col)
                    c._style_hue_legend(ax, handles=e_handles, labels=e_labels, title=leg_title)
            else:
                pts_e = np.column_stack([xv, yv])
                if highlight_mask is not None and np.sum(~highlight_mask) >= 3:
                    pts_e = pts_e[~highlight_mask]
                b_e = _fit_and_draw_ellipse(
                    pts_e,
                    fill_color=c.BASE,
                    edge_color=c.LABEL,
                    fill_alpha=(0.14 if e_style == "soft" else 0.12) if is_dark_bg else (0.11 if e_style == "soft" else 0.09),
                    edge_alpha=(0.36 if e_style == "soft" else 0.44) if is_dark_bg else (0.32 if e_style == "soft" else 0.40),
                    edge_lw=0.95,
                    zorder=1.6,
                    halo_alpha=(0.06 if e_style == "soft" else 0.0),
                )
                if b_e is not None:
                    ell_bounds.append(b_e)

            if ell_bounds:
                ex_lo = min(b[0] for b in ell_bounds)
                ex_hi = max(b[1] for b in ell_bounds)
                ey_lo = min(b[2] for b in ell_bounds)
                ey_hi = max(b[3] for b in ell_bounds)
                new_xl, new_xh = min(orig_xl, ex_lo), max(orig_xh, ex_hi)
                new_yl, new_yh = min(orig_yl, ey_lo), max(orig_yh, ey_hi)
                pad_x = (new_xh - new_xl) * 0.04 if (ex_lo < orig_xl or ex_hi > orig_xh) else 0.0
                pad_y = (new_yh - new_yl) * 0.04 if (ey_lo < orig_yl or ey_hi > orig_yh) else 0.0
                ax.set_xlim(new_xl - (pad_x if ex_lo < orig_xl else 0.0), new_xh + (pad_x if ex_hi > orig_xh else 0.0))
                ax.set_ylim(new_yl - (pad_y if ey_lo < orig_yl else 0.0), new_yh + (pad_y if ey_hi > orig_yh else 0.0))
                if hue_col is None and ellipse_group_col is not None and ax.get_legend() is not None:
                    c._expand_ylim_top(ax, 0.16)

        if diagonal:
            ratios = [1.0] if diagonal is True else [float(r) for r in diagonal]
            x_lo, x_hi = ax.get_xlim()
            y_lo, y_hi = ax.get_ylim()
            xs_d = np.linspace(x_lo, x_hi, 100)
            for r_val in ratios:
                ys_d = xs_d * r_val
                in_b = (ys_d >= y_lo) & (ys_d <= y_hi)
                if not np.any(in_b):
                    continue
                is_one = np.isclose(r_val, 1.0)
                ax.plot(
                    xs_d[in_b], ys_d[in_b], color=c.LABEL,
                    linestyle="--" if is_one else ":", linewidth=1.35 if is_one else 0.9,
                    alpha=0.72 if is_one else 0.48, zorder=1.5,
                )
                lx, ly = float(xs_d[in_b][-1]), float(ys_d[in_b][-1])
                frac = Fraction(r_val).limit_denominator(8)
                ax.text(
                    lx, ly, f"{frac.numerator}:{frac.denominator}",
                    transform=ax.transData + c._pt(ax.figure, -4, 3),
                    ha="right", va="bottom", fontfamily=c.FONT_LEGEND,
                    fontsize=7.8, fontweight="bold" if is_one else "normal",
                    color=c.LABEL, alpha=0.85, zorder=5,
                )

        if frontier and len(xv) >= 2:
            mode_f = "top-left" if frontier is True else str(frontier).strip().lower()
            sx = -1.0 if "left" in mode_f else 1.0
            sy = 1.0 if "top" in mode_f else -1.0
            order_f = np.argsort(-(sx * xv))
            pareto_idx: list[int] = []
            best_sy = -np.inf
            for idx_p in order_f:
                val_sy = sy * yv[idx_p]
                if val_sy >= best_sy - 1e-12:
                    pareto_idx.append(int(idx_p))
                    best_sy = val_sy
            if len(pareto_idx) >= 2:
                pareto_idx.sort(key=lambda idx_p: xv[idx_p])
                px_f, py_f = xv[pareto_idx], yv[pareto_idx]
                c._draw_glow_line(ax, px_f, py_f, color=c.MAIN, linewidth=2.2, alpha=0.92, zorder=5)
                y_anchor = float(np.min(yv)) if sy > 0 else float(np.max(yv))
                c._fill_gradient_area(ax, px_f, py_f, y_anchor, color=c.MAIN, max_alpha=0.22, min_alpha=0.0, zorder=1.8)
                c._draw_styled_marker(ax, px_f, py_f, color=c.MAIN, size=82, bg=bg, role="main", zorder=7)

        if labels is not None or frontier:
            x_min_d, x_max_d = float(np.nanmin(xv)), float(np.nanmax(xv))
            y_min_d, y_max_d = float(np.nanmin(yv)), float(np.nanmax(yv))
            dx_m = (x_max_d - x_min_d) * 0.10 or 1.0
            dy_m = (y_max_d - y_min_d) * 0.12 or 1.0
            cur_xl, cur_xh = ax.get_xlim()
            cur_yl, cur_yh = ax.get_ylim()
            ax.set_xlim(min(cur_xl, x_min_d - dx_m), max(cur_xh, x_max_d + dx_m))
            ax.set_ylim(min(cur_yl, y_min_d - dy_m), max(cur_yh, y_max_d + dy_m))

        if labels is not None:
            if isinstance(labels, str) and labels in df_c.columns:
                lbl_arr = df_c[labels].astype(str).to_numpy()
            else:
                lbl_arr = pd.Series(labels).iloc[: len(df_c)].astype(str).to_numpy()
            indices = (
                np.where(highlight_mask)[0]
                if (highlight_mask is not None and np.any(highlight_mask) and len(df_c) > 25)
                else np.arange(len(df_c))
            )
            x_lo_l, x_hi_l = ax.get_xlim()
            x_span_l = (x_hi_l - x_lo_l) or 1.0
            pill = dict(facecolor=bg, edgecolor="none", pad=1.0, alpha=0.78)
            for idx_l in indices:
                txt_l = str(lbl_arr[idx_l]).strip()
                if not txt_l or txt_l.lower() == "nan":
                    continue
                is_hi = highlight_mask is not None and bool(highlight_mask[idx_l])
                near_right = (float(xv[idx_l]) - x_lo_l) / x_span_l > 0.80
                ax.text(
                    float(xv[idx_l]), float(yv[idx_l]), txt_l,
                    transform=ax.transData + c._pt(ax.figure, -6 if near_right else 5, 5),
                    ha="right" if near_right else "left", va="bottom", fontfamily=c.FONT_LEGEND,
                    fontstyle="italic" if (c.preset == "times" and not is_hi) else "normal",
                    fontsize=8.3 if is_hi else 7.8, fontweight="bold" if is_hi else "normal",
                    color=c.MAIN if is_hi else c.TEXT, bbox=pill, zorder=8,
                )

        if show_r and len(xv) >= 3 and np.std(xv) > 0 and np.std(yv) > 0:
            r_val = float(np.corrcoef(xv, yv)[0, 1])
            r_str = f"r = {c._fmt_num(r_val, 'num', 2, fixed=True)}"
            x_lo_r, x_hi_r = ax.get_xlim()
            y_lo_r, y_hi_r = ax.get_ylim()
            xn_r = (xv - x_lo_r) / max(x_hi_r - x_lo_r, 1e-9)
            yn_r = (yv - y_lo_r) / max(y_hi_r - y_lo_r, 1e-9)
            corners = [
                (0.97, 0.05, "right", "bottom", int(np.sum((xn_r > 0.72) & (yn_r < 0.25)))),
                (0.97, 0.94, "right", "top", int(np.sum((xn_r > 0.72) & (yn_r > 0.75)))),
                (0.03, 0.94, "left", "top", int(np.sum((xn_r < 0.28) & (yn_r > 0.75)))),
                (0.03, 0.05, "left", "bottom", int(np.sum((xn_r < 0.28) & (yn_r < 0.25)))),
            ]
            cx_r, cy_r, ha_r, va_r, _ = min(corners, key=lambda item: item[4])
            ax.text(
                cx_r, cy_r, r_str, transform=ax.transAxes,
                ha=ha_r, va=va_r, fontfamily=c.FONT_TITLE,
                fontsize=12.0, fontweight="bold", color=c.LABEL, alpha=0.82, zorder=7,
            )

    def scatterplot(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        size: Any = None,
        main: Any = None,
        second: Any = None,
        highlight: Any = None,
        trend: bool = False,
        *,
        z: Any = None,
        labels: str | Sequence[str] | None = None,
        ellipse: bool | float | str | Sequence[Any] = False,
        ellipse_by: Any = None,
        ellipse_groups: Any = None,
        ellipse_style: str = "dashed",
        frontier: bool | str = False,
        diagonal: bool | Sequence[float] = False,
        show_r: bool = False,
        elev: float = 28.0,
        azim: float = -45.0,
        pos: Any = None,
        neg: Any = None,
    ) -> Axes:
        """Scatter 2D (numerico, categorico ou datas) e 3D (`z=`), com destaque, `pos`/`neg`, elipse (global ou por grupo), Pareto e diagonais."""
        c = self._ctx
        bg = c._surface_bg(ax)

        # Modo 3D quando `z` e informado
        if z is not None:
            if isinstance(data, pd.DataFrame):
                cols = [col for col in [x, y, z, hue, size] if col is not None]
                df3 = data[cols].dropna(subset=[x, y, z])
                return self._draw_scatter_3d(
                    ax,
                    df3[x].to_numpy(dtype=float),
                    df3[y].to_numpy(dtype=float),
                    df3[z].to_numpy(dtype=float),
                    hue_vals=df3[hue].to_numpy() if hue is not None else None,
                    size_vals=df3[size].to_numpy(dtype=float) if size is not None else None,
                    main=main, second=second, pos=pos, neg=neg, elev=elev, azim=azim,
                )
            xv3 = np.asarray(x if data is None else data, dtype=float)
            yv3 = np.asarray(y if data is None else x, dtype=float)
            zv3 = np.asarray(z, dtype=float)
            hv3 = np.asarray(hue) if hue is not None else None
            sv3 = np.asarray(size, dtype=float) if size is not None else None
            return self._draw_scatter_3d(ax, xv3, yv3, zv3, hue_vals=hv3, size_vals=sv3, main=main, second=second, pos=pos, neg=neg, elev=elev, azim=azim)

        if not isinstance(data, pd.DataFrame):
            if data is not None and x is not None and y is None:
                x_raw, y_raw = data, x
            elif data is None and x is not None and y is not None:
                x_raw, y_raw = x, y
            else:
                raise ValueError("Informe `(df, x, y)` ou arrays `(x, y)` para `scatterplot`.")
            df_tmp = pd.DataFrame({"x": pd.Series(x_raw).values, "y": pd.Series(y_raw).values})
            x_col, y_col = "x", "y"
            hue_col = None
            size_col = None
            hl_col = highlight
            eb_col = None
            if hue is not None:
                df_tmp["_hue"] = pd.Series(hue).values
                hue_col = "_hue"
            if size is not None:
                df_tmp["_size"] = pd.Series(size).values
                size_col = "_size"
            if ellipse_by is not None:
                if isinstance(ellipse_by, str) and ellipse_by.strip().lower() in ("all", "global", "total"):
                    eb_col = ellipse_by
                else:
                    df_tmp["_ellipse_by"] = pd.Series(ellipse_by).values
                    eb_col = "_ellipse_by"
            data = df_tmp
            x, y, hue, size, highlight, ellipse_by = x_col, y_col, hue_col, size_col, hl_col, eb_col
            hide_auto_labels = True
        else:
            hide_auto_labels = False

        subset = [col for col in [x, y, size] if col is not None]
        df_c = data.dropna(subset=subset).copy()

        if ellipse_by is not None and not isinstance(ellipse_by, str):
            df_c["_ellipse_by"] = pd.Series(ellipse_by, index=data.index).loc[df_c.index].values
            ellipse_by_col: str | None = "_ellipse_by"
        else:
            ellipse_by_col = ellipse_by

        # Suporte nativo a eixos categoricos com leve jitter para legibilidade
        x_is_dt = is_datetime(df_c[x])
        y_is_dt = is_datetime(df_c[y])
        x_is_cat = (not x_is_dt) and is_categorical(df_c[x])
        y_is_cat = (not y_is_dt) and is_categorical(df_c[y])
        x_cats: list[Any] | None = None
        y_cats: list[Any] | None = None
        rng_jit = np.random.default_rng(42)

        if x_is_cat:
            x_cats = list(dict.fromkeys(df_c[x]))
            x_map = {k: i for i, k in enumerate(x_cats)}
            df_c["_x_num"] = df_c[x].map(x_map).astype(float) + rng_jit.uniform(-0.14, 0.14, size=len(df_c))
            x_plot = "_x_num"
        else:
            x_plot = x

        if y_is_cat:
            y_cats = list(dict.fromkeys(df_c[y]))
            y_map = {k: i for i, k in enumerate(y_cats)}
            df_c["_y_num"] = df_c[y].map(y_map).astype(float) + rng_jit.uniform(-0.14, 0.14, size=len(df_c))
            y_plot = "_y_num"
        else:
            y_plot = y

        can_trend = trend and (not x_is_cat) and (not y_is_cat) and (not x_is_dt) and (not y_is_dt)
        ax._ep_last_xy = (df_c[x_plot].to_numpy(), df_c[y_plot].to_numpy())
        is_ml = c.style.get("line_glow", False)
        is_blue = c.preset == "blue"

        def _finish_cat_axes() -> None:
            if x_cats is not None:
                ax.set_xticks(np.arange(len(x_cats)))
                ax.set_xticklabels([str(ct) for ct in x_cats])
                ax._ep_x_cat_map = {str(ct): float(i) for i, ct in enumerate(x_cats)}
                ax.set_xlabel("" if hide_auto_labels else str(x))
            if y_cats is not None:
                ax.set_yticks(np.arange(len(y_cats)))
                ax.set_yticklabels([str(ct) for ct in y_cats])
                ax._ep_y_cat_map = {str(ct): float(i) for i, ct in enumerate(y_cats)}
                ax.set_ylabel("" if hide_auto_labels else str(y))
            if x_is_dt:
                ax.xaxis_date()
                loc = mdates.AutoDateLocator(minticks=4, maxticks=8)
                ax.xaxis.set_major_locator(loc)
                ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
            if hide_auto_labels:
                ax.set_xlabel("")
                ax.set_ylabel("")
            c._style_axis_fonts(ax)

        if highlight is not None:
            mask = (
                df_c[highlight].astype(bool)
                if isinstance(highlight, str)
                else pd.Series(highlight, index=data.index).loc[df_c.index].astype(bool)
            )
            base_df, hi_df = df_c[~mask], df_c[mask]
            if can_trend and len(base_df) > 1:
                sns.regplot(
                    data=base_df, x=x_plot, y=y_plot, scatter=False, ci=None,
                    color=c.SECOND, line_kws={"linewidth": 1.9, "linestyle": "--", "alpha": 0.85}, ax=ax,
                )
            sns.scatterplot(
                data=base_df, x=x_plot, y=y_plot, size=size, color=c.BASE, s=40 if size is None else None,
                alpha=0.52, edgecolor=bg, linewidth=0.6, legend=False, ax=ax, zorder=3,
            )
            if len(hi_df):
                hi_col = c.POS if pos is True else (c.NEG if neg is True else c.MAIN)
                if is_ml:
                    ax.scatter(hi_df[x_plot], hi_df[y_plot], color=hi_col, s=220, alpha=0.18, edgecolors="none", zorder=5.5)
                sns.scatterplot(
                    data=hi_df, x=x_plot, y=y_plot, size=size,
                    color=bg if is_blue else hi_col, s=92 if size is None else None, alpha=0.96,
                    edgecolor=hi_col if is_blue else bg, linewidth=1.8 if is_blue else 1.2,
                    legend=False, ax=ax, zorder=6,
                )
            self._draw_scatter_overlays(
                ax, df_c, x_plot, y_plot, labels=labels, highlight_mask=mask.to_numpy(dtype=bool),
                ellipse=ellipse, ellipse_by=ellipse_by_col, ellipse_groups=ellipse_groups, ellipse_style=ellipse_style,
                main=main, second=second, pos=pos, neg=neg,
                frontier=frontier, diagonal=diagonal, show_r=show_r,
            )
            _finish_cat_axes()
            return ax

        if hue is None:
            if can_trend and len(df_c) > 1:
                sns.regplot(
                    data=df_c, x=x_plot, y=y_plot, scatter=False, ci=None,
                    color=c.SECOND, line_kws={"linewidth": 1.9, "linestyle": "--", "alpha": 0.85}, ax=ax,
                )
            has_ellipse_group = (
                (ellipse_by_col is not None and ellipse_by_col in df_c.columns)
                or (isinstance(ellipse, str) and ellipse.strip() in df_c.columns)
            )
            pts_main = (main is True) if has_ellipse_group else bool(main)
            pts_second = (second is True) if has_ellipse_group else bool(second)
            col = c.POS if pos is True else (c.NEG if neg is True else (c.MAIN if pts_main else (c.SECOND if pts_second else c.BASE)))
            if is_ml and col == c.MAIN:
                ax.scatter(df_c[x_plot], df_c[y_plot], color=col, s=140, alpha=0.14, edgecolors="none", zorder=2.5)
            sns.scatterplot(
                data=df_c, x=x_plot, y=y_plot, size=size,
                color=bg if is_blue else col, s=56 if size is None else None, alpha=0.84,
                edgecolor=col if is_blue else bg, linewidth=1.4 if is_blue else 0.75,
                legend=bool(size), ax=ax, zorder=3,
            )
            if size:
                c._expand_ylim_top(ax, 0.16)
                c._style_hue_legend(ax, title="" if size == "_size" else str(size))
            self._draw_scatter_overlays(
                ax, df_c, x_plot, y_plot, labels=labels,
                ellipse=ellipse, ellipse_by=ellipse_by_col, ellipse_groups=ellipse_groups, ellipse_style=ellipse_style,
                main=main, second=second, pos=pos, neg=neg,
                frontier=frontier, diagonal=diagonal, show_r=show_r,
            )
            _finish_cat_axes()
            return ax

        if not is_categorical(df_c[hue]):
            if can_trend and len(df_c) > 1:
                sns.regplot(
                    data=df_c, x=x_plot, y=y_plot, scatter=False, ci=None,
                    color=c.LABEL, line_kws={"linewidth": 1.8, "linestyle": "--", "alpha": 0.78}, ax=ax,
                )
            sz_max = float(df_c[size].max()) if size and float(df_c[size].max()) > 0 else 1.0
            sz = (df_c[size] / sz_max * 170 + 25) if size else 62
            h_vals = df_c[hue].to_numpy(dtype=float)
            h_fin = h_vals[np.isfinite(h_vals)]
            is_div_h = h_fin.size > 0 and float(h_fin.min()) < 0.0 < float(h_fin.max())
            sc = ax.scatter(
                df_c[x_plot], df_c[y_plot], c=df_c[hue], s=sz,
                cmap=c._cmap("diverging" if is_div_h else "sequential"),
                norm=CenteredNorm(vcenter=0.0) if is_div_h else None,
                alpha=0.90, edgecolors=bg, linewidths=0.75, zorder=4,
            )
            cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.04, pad=0.03)
            cbar.outline.set_visible(False)
            cbar.ax.tick_params(length=0, labelsize=8.5, colors=c.LABEL)
            if hue != "_hue":
                cbar.set_label(str(hue), fontsize=8.8, color=c.LABEL, fontfamily=c.FONT_AXIS)
            self._draw_scatter_overlays(
                ax, df_c, x_plot, y_plot, labels=labels,
                ellipse=ellipse, ellipse_by=ellipse_by_col, ellipse_groups=ellipse_groups, ellipse_style=ellipse_style,
                main=main, second=second, pos=pos, neg=neg,
                frontier=frontier, diagonal=diagonal, show_r=show_r,
            )
            if not hide_auto_labels:
                ax.set_xlabel(str(x))
                ax.set_ylabel(str(y))
            _finish_cat_axes()
            return ax

        hues = list(dict.fromkeys(df_c[hue].dropna()))
        cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
        ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] in (c.MAIN, c.POS, c.NEG) else (1 if cmap[h] == c.SECOND else 0))

        if can_trend and len(df_c) > 1:
            sns.regplot(
                data=df_c, x=x_plot, y=y_plot, scatter=False, ci=None,
                color=c.LABEL, line_kws={"linewidth": 1.8, "linestyle": "--", "alpha": 0.72}, ax=ax,
            )

        sz_max = float(df_c[size].max()) if size and float(df_c[size].max()) > 0 else 1.0
        for i, h in enumerate(ordem_plot):
            sub = df_c[df_c[hue] == h]
            col = cmap[h]
            role = c._color_role(col)
            default_sz = 90 if role == "main" else (68 if role == "second" else (60 if role == "other" else 40))
            sz = (sub[size] / sz_max * 170 + 25) if size else default_sz
            al = 0.95 if role == "main" else (0.88 if role == "second" else (0.80 if role == "other" else 0.50))
            if is_ml and role == "main":
                ax.scatter(sub[x_plot], sub[y_plot], color=col, s=sz * 2.2 if np.ndim(sz) == 0 else sz * 2.0, alpha=0.15, edgecolors="none", zorder=2.8 + i)
            ax.scatter(
                sub[x_plot], sub[y_plot],
                color=bg if (is_blue and role != "base") else col, s=sz, alpha=al,
                edgecolors=col if (is_blue and role != "base") else bg,
                linewidths=1.6 if (is_blue and role != "base") else (1.1 if role == "main" else 0.7),
                label=str(h), zorder=3 + i,
            )
        self._draw_scatter_overlays(
            ax, df_c, x_plot, y_plot, labels=labels,
            ellipse=ellipse, ellipse_by=ellipse_by_col, ellipse_groups=ellipse_groups, ellipse_style=ellipse_style,
            hue_col=hue, hue_cmap=cmap,
            main=main, second=second, pos=pos, neg=neg,
            frontier=frontier, diagonal=diagonal, show_r=show_r,
        )
        c._expand_ylim_top(ax, 0.16)
        if not hide_auto_labels:
            ax.set_xlabel(str(x))
            ax.set_ylabel(str(y))
        c._sort_hue_legend(ax, cmap)
        _finish_cat_axes()
        return ax

    # ------------------------------------------------------------------
    # 8. LINEPLOT (1D, 2D num/cat/date, wide DataFrame, long hue, dict, funcao f(x))
    # ------------------------------------------------------------------

    def lineplot(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: str | None = None,
        main: Any = None,
        second: Any = None,
        smooth: bool = True,
        area: bool = False,
        base_area: float | None = None,
        label: str = "",
        label_dy: float = 0.0,
        agg: str = "mean",
        role: str | None = None,
        *,
        direct_values: bool = False,
        kind: str = "num",
        decimals: int = 1,
        xlim: tuple[float, float] = (-3.0, 3.0),
        resolution: int = 200,
        pos: Any = None,
        neg: Any = None,
    ) -> Axes:
        """Curva com hierarquia de espessura, brilho no ML, area gradiente, `pos`/`neg` (subida/queda) e suporte a funcoes, dicts, wide e long."""
        c = self._ctx
        bg = c._surface_bg(ax)

        # Suporte a funcao matematica `lineplot(ax, lambda x: np.sin(x))`
        if callable(data):
            xs_fn = np.asarray(x, dtype=float) if x is not None else np.linspace(float(xlim[0]), float(xlim[1]), int(resolution))
            ys_fn = np.asarray(data(xs_fn), dtype=float)
            return self.lineplot(
                ax, xs_fn, ys_fn, main=main, second=second, smooth=False, area=area,
                base_area=base_area, label=label, label_dy=label_dy, role=role,
                direct_values=direct_values, kind=kind, decimals=decimals, pos=pos, neg=neg,
            )

        # Suporte a dicionario multi-serie `{'Serie A': [...], 'Serie B': [...]}`
        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            rows = []
            for k, arr in data.items():
                arr_list = list(arr)
                x_idx = list(x) if x is not None else list(range(len(arr_list)))
                for xi, yi in zip(x_idx, arr_list):
                    rows.append({"_x": xi, "_y": float(yi), "_hue": str(k)})
            res = self.lineplot(
                ax, pd.DataFrame(rows), x="_x", y="_y", hue="_hue", main=main, second=second,
                smooth=smooth, area=area, base_area=base_area, agg=agg,
                direct_values=direct_values, kind=kind, decimals=decimals, pos=pos, neg=neg,
            )
            ax.set_ylabel("")
            return res

        # Suporte a DataFrame wide `y=['col1', 'col2']`
        if isinstance(data, pd.DataFrame) and is_sequence_not_str(y) and hue is None:
            long_df, x_col, val_col, var_col = melt_wide_columns(data, x, y)
            res = self.lineplot(
                ax, long_df, x=x_col, y=val_col, hue=var_col, main=main, second=second,
                smooth=smooth, area=area, base_area=base_area, agg=agg,
                direct_values=direct_values, kind=kind, decimals=decimals, pos=pos, neg=neg,
            )
            ax.set_ylabel("")
            return res

        if data is None:
            if x is not None and y is not None:
                data, x, y = x, y, None
            elif y is not None:
                data, y = y, None
            elif x is not None:
                data, x = x, None
            else:
                raise ValueError("Informe `data` ou `x`/`y` para `lineplot`.")

        if isinstance(data, pd.DataFrame):
            if x is None and y is None:
                num_cols = list(data.select_dtypes(include=[np.number]).columns)
                if not num_cols:
                    raise ValueError("Nenhuma coluna numerica encontrada no DataFrame para `lineplot`.")
                if len(num_cols) == 1:
                    y = num_cols[0]
                else:
                    return self.lineplot(
                        ax, data, x=None, y=num_cols, main=main, second=second,
                        smooth=smooth, area=area, base_area=base_area, agg=agg,
                        direct_values=direct_values, kind=kind, decimals=decimals, pos=pos, neg=neg,
                    )
            if x is None and y is not None:
                df_idx = data.copy()
                df_idx["_idx"] = df_idx.index
                x = "_idx"
                data = df_idx
            if y is None:
                raise ValueError("Quando `data` e um DataFrame, informe `y` (e opcionalmente `x`).")

            x_is_dt = is_datetime(data[x])
            x_is_cat = (not x_is_dt) and is_categorical(data[x])

            if x_is_dt:
                df_l = data.dropna(subset=[x, y]).copy()
                df_l[x] = pd.to_datetime(df_l[x])
                x_vals = sorted(df_l[x].unique())
                x_map = None
            else:
                df_l = data.dropna(subset=[x, y])
                x_vals = list(dict.fromkeys(df_l[x]))
                if not x_is_cat:
                    x_vals = sorted(x_vals)
                x_map = {v: i for i, v in enumerate(x_vals)} if x_is_cat else None

            if hue is None:
                serie = df_l.groupby(x, sort=(not x_is_cat), observed=False)[y].agg(agg).dropna()
                if not x_is_cat:
                    serie = serie.sort_index()
                xs = [x_map[k] for k in serie.index] if x_is_cat else serie.index.to_numpy()
                r = None if (pos is True or neg is True) else ("main" if main is True else ("base" if main is False else ("second" if second is True else (role or "main"))))
                self.lineplot(
                    ax, xs, serie.values, main=main, second=second, role=r, smooth=smooth, area=area,
                    base_area=base_area, label=label, label_dy=label_dy,
                    direct_values=direct_values, kind=kind, decimals=decimals, pos=pos, neg=neg,
                )
            else:
                hues = list(dict.fromkeys(df_l[hue].dropna()))
                piv = df_l.pivot_table(
                    index=x, columns=hue, values=y, aggfunc=agg, sort=(not x_is_cat), observed=False
                ).reindex(x_vals)
                hue_deltas = []
                for h in hues:
                    s_h = piv[h].dropna() if h in piv.columns else pd.Series(dtype=float)
                    hue_deltas.append(float(s_h.iloc[-1] - s_h.iloc[0]) if len(s_h) >= 2 else 0.0)
                cmap = c._palette_map(
                    hues, main=main, second=second, auto_cycle=True,
                    pos=pos, neg=neg, values=hue_deltas, signed_values=True,
                )
                has_explicit_focus = any(v is not None and v is not False for v in (main, second, pos, neg))
                ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] in (c.MAIN, c.POS, c.NEG) else (1 if cmap[h] == c.SECOND else 0))

                piv_vals = piv.to_numpy(dtype=float)
                piv_floor = float(np.nanmin(piv_vals)) if np.any(np.isfinite(piv_vals)) else 0.0
                eff_base_area = base_area if base_area is not None else piv_floor

                finais: list[tuple[float, float, str, str, str, float]] = []
                for h in ordem_plot:
                    if h not in piv.columns:
                        continue
                    ys = piv[h].dropna()
                    if len(ys) == 0:
                        continue
                    xs_h = np.arange(len(x_vals))[piv[h].notna()] if x_is_cat else ys.index.to_numpy()
                    col = cmap[h]
                    if has_explicit_focus:
                        r = "pos" if col == c.POS else ("neg" if col == c.NEG else ("main" if col == c.MAIN else ("second" if col == c.SECOND else "base")))
                    else:
                        r = col
                    is_hero_r = r in ("main", "pos", "neg")
                    self.lineplot(
                        ax, xs_h, ys.values, role=r, smooth=smooth,
                        area=(area and (is_hero_r or col == c.MAIN)), base_area=eff_base_area, label="",
                    )
                    x_end_num = float(mdates.date2num(pd.Timestamp(xs_h[-1]))) if x_is_dt else float(xs_h[-1])
                    dot_s = 50 if is_hero_r else (36 if r == "second" else (24 if r == "base" else 42))
                    c._draw_styled_marker(
                        ax, [x_end_num], [float(ys.values[-1])], color=col,
                        size=dot_s, bg=bg, role="main" if is_hero_r else (r if r in ("second", "base") else "second"), zorder=6,
                    )
                    finais.append((float(ys.values[-1]), x_end_num, str(h), col, r, float(ys.values[0])))

                finais.sort(key=lambda t: t[0])
                y_span = (ax.get_ylim()[1] - ax.get_ylim()[0]) or 1.0
                min_gap = y_span * (0.095 if direct_values else 0.068)
                y_pos: list[float] = []
                for y_end, x_end, txt, col, r, y_start in finais:
                    y_adj = y_end if not y_pos else max(y_end, y_pos[-1] + min_gap)
                    y_pos.append(y_adj)
                    is_base_r = r == "base"
                    if direct_values:
                        val_s = c._fmt_num(y_end, kind=kind, decimals=decimals)
                        diff = y_end - y_start
                        sign = "+" if diff > 0 else ""
                        diff_s = f"{sign}{c._fmt_num(diff, kind=kind, decimals=decimals)}"
                        ax.text(
                            x_end, y_adj, txt, transform=ax.transData + c._pt(ax.figure, 8, 4),
                            fontfamily=c.FONT_LEGEND, color=c.LABEL if is_base_r else col,
                            fontsize=8.3 if is_base_r else 9.0, fontweight="normal" if is_base_r else "bold",
                            alpha=0.82 if is_base_r else 1.0, va="center",
                        )
                        ax.text(
                            x_end, y_adj, f"{val_s}  ({diff_s})", transform=ax.transData + c._pt(ax.figure, 8, -7),
                            fontfamily=c.FONT_AXIS, color=c.LABEL, fontsize=7.6, alpha=0.85, va="center",
                        )
                    else:
                        ax.text(
                            x_end, y_adj, txt, transform=ax.transData + c._pt(ax.figure, 8, 0),
                            fontfamily=c.FONT_LEGEND, color=c.LABEL if is_base_r else col,
                            fontsize=8.3 if is_base_r else 9.0, fontweight="normal" if is_base_r else "bold",
                            alpha=0.82 if is_base_r else 1.0, va="center",
                        )

                c._expand_xlim_right(ax, 0.27 if direct_values else 0.22)
                if not x_is_cat and not x_is_dt and finais:
                    max_data_x = max(t[1] for t in finais)
                    cur_ticks = [t for t in ax.get_xticks() if t <= max_data_x + 1e-9 and t >= ax.get_xlim()[0] - 1e-9]
                    if cur_ticks:
                        ax.set_xticks(cur_ticks)

            if x_is_cat:
                ax.set_xticks(np.arange(len(x_vals)))
                ax.set_xticklabels([str(v) for v in x_vals])
                ax._ep_x_cat_map = {str(v): float(i) for i, v in enumerate(x_vals)}
            if y != "_valor":
                ax.set_ylabel(str(y))
            c._style_axis_fonts(ax)
            return ax

        if x is None:
            y_arr = np.asarray(data, dtype=float)
            x_raw: Any = list(range(len(y_arr)))
        else:
            x_raw = data
            y_arr = np.asarray(x, dtype=float)

        x_is_dt = is_datetime(x_raw)
        x_is_cat = (not x_is_dt) and is_categorical(x_raw)

        if x_is_dt:
            xa = np.asarray(mdates.date2num(pd.to_datetime(x_raw).to_list()), dtype=float)
        elif x_is_cat:
            x_list = list(x_raw)
            xa = np.arange(len(x_list), dtype=float)
        else:
            xa = np.asarray(x_raw, dtype=float)

        if not x_is_cat and len(xa) >= 2 and not np.all(np.diff(xa) >= 0):
            ord_i = np.argsort(xa)
            xa, y_arr = xa[ord_i], y_arr[ord_i]

        ax._ep_last_xy = (xa, y_arr)

        if role is not None:
            eff_role = role
        elif pos is True and neg is True:
            eff_role = "pos" if (len(y_arr) >= 2 and float(y_arr[-1]) >= float(y_arr[0])) else "neg"
        elif pos is True:
            eff_role = "pos"
        elif neg is True:
            eff_role = "neg"
        elif main is True:
            eff_role = "main"
        elif main is False:
            eff_role = "base"
        elif second is True:
            eff_role = "second"
        else:
            eff_role = "main"

        lws = {"main": 3.2, "pos": 3.2, "neg": 3.2, "second": 2.3, "base": 1.6}
        alphas = {"main": 0.98, "pos": 0.98, "neg": 0.98, "second": 0.90, "base": 0.68}
        zorders = {"main": 5, "pos": 5, "neg": 5, "second": 4, "base": 3}
        col = c._resolve_color(eff_role, c.MAIN)
        lw = lws.get(eff_role, 2.3)
        al = alphas.get(eff_role, 0.92)
        zo = zorders.get(eff_role, 4)

        can_pchip = smooth and len(xa) >= 3 and np.all(np.diff(xa) > 0)
        if can_pchip:
            xs = np.linspace(xa.min(), xa.max(), 300)
            ys = PchipInterpolator(xa, y_arr)(xs)
        else:
            xs, ys = xa, y_arr

        c._draw_glow_line(ax, xs, ys, color=col, linewidth=lw, alpha=al, zorder=zo)
        if area:
            y_floor = base_area if base_area is not None else float(y_arr.min())
            if c.preset == "blue":
                poly_a = ax.fill_between(xs, y_floor, ys, color=col, alpha=0.14, edgecolor="none", zorder=2)
                poly_a.set_hatch("///")
                poly_a.set_edgecolor(col)
                poly_a.set_linewidth(0.0)
            else:
                c._fill_gradient_area(
                    ax, xs, ys, y_floor, color=col,
                    max_alpha=0.26 if c.preset == "ml" else 0.22, min_alpha=0.01, zorder=2,
                )
        if label:
            dot_s = 48 if eff_role in ("main", "pos", "neg") else (34 if eff_role == "second" else 24)
            c._draw_styled_marker(ax, [xa[-1]], [y_arr[-1]], color=col, size=dot_s, bg=bg, role="main" if eff_role in ("main", "pos", "neg") else eff_role, zorder=6)
            lbl_txt = f"{label}  ({c._fmt_num(float(y_arr[-1]), kind=kind, decimals=decimals)})" if direct_values else label
            ax.text(
                xa[-1], y_arr[-1], lbl_txt, transform=ax.transData + c._pt(ax.figure, 8, label_dy),
                fontfamily=c.FONT_LEGEND, color=c.LABEL if eff_role == "base" else col,
                fontsize=8.3 if eff_role == "base" else 9.0, fontweight="normal" if eff_role == "base" else "bold",
                alpha=0.82 if eff_role == "base" else 1.0, va="center",
            )
        if x_is_dt:
            ax.xaxis_date()
            locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        elif x_is_cat:
            x_list = list(x_raw)
            ax.set_xticks(np.arange(len(x_list)))
            ax.set_xticklabels([str(v) for v in x_list])
            ax._ep_x_cat_map = {str(v): float(i) for i, v in enumerate(x_list)}

        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 9. AREA (empilhado divergente +/- com hachura ou ondas em gradiente)
    # ------------------------------------------------------------------

    def area(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        *,
        hue: str | None = None,
        main: Any = None,
        second: Any = None,
        pos: Any = None,
        neg: Any = None,
        stacked: bool = True,
        smooth: bool = True,
        gradient: bool | None = None,
        hatch_negative: bool = True,
        direct_labels: bool = True,
        agg: str = "mean",
    ) -> Axes:
        """Grafico de area: empilhado divergente (+/- com hachura) ou ondas sobrepostas em gradiente."""
        c = self._ctx
        bg = c._surface_bg(ax)

        if data is None:
            if x is not None and y is not None:
                data, x, y = x, y, None
            elif y is not None:
                data, y = y, None
            elif x is not None:
                data, x = x, None
            else:
                raise ValueError("Informe `data` ou `x`/`y` para `area`.")

        x_is_dt = False
        x_is_cat = False
        x_labels_cat: list[str] = []

        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            series_map = {str(k): np.asarray(v, dtype=float) for k, v in data.items()}
            n_len = len(next(iter(series_map.values())))
            if x is not None:
                x_is_dt = is_datetime(x)
                x_is_cat = (not x_is_dt) and is_categorical(x)
                if x_is_dt:
                    xa = np.asarray(mdates.date2num(pd.to_datetime(x).to_list()), dtype=float)
                elif x_is_cat:
                    x_labels_cat = [str(v) for v in x]
                    xa = np.arange(len(x_labels_cat), dtype=float)
                else:
                    xa = np.asarray(x, dtype=float)
            else:
                xa = np.arange(n_len, dtype=float)
        elif isinstance(data, pd.DataFrame):
            if x is None and y is None:
                num_cols = list(data.select_dtypes(include=[np.number]).columns)
                if not num_cols:
                    raise ValueError("Nenhuma coluna numerica encontrada no DataFrame para `area`.")
                y = num_cols if len(num_cols) > 1 else num_cols[0]
            if x is None:
                df_tmp = data.copy()
                df_tmp["_idx"] = df_tmp.index
                data, x = df_tmp, "_idx"
            if y is None:
                raise ValueError("Quando `data` e um DataFrame, informe `y` para `area`.")

            x_is_dt = is_datetime(data[x])
            x_is_cat = (not x_is_dt) and is_categorical(data[x])

            if is_sequence_not_str(y):
                df_a = data[[x, *y]].dropna(subset=[x]).copy()
                if x_is_dt:
                    df_a[x] = pd.to_datetime(df_a[x])
                    df_a = df_a.sort_values(x)
                    xa = np.asarray(mdates.date2num(df_a[x].to_list()), dtype=float)
                elif x_is_cat:
                    x_labels_cat = [str(v) for v in df_a[x]]
                    xa = np.arange(len(x_labels_cat), dtype=float)
                else:
                    df_a = df_a.sort_values(x)
                    xa = df_a[x].to_numpy(dtype=float)
                series_map = {str(col_y): df_a[col_y].to_numpy(dtype=float) for col_y in y}
            elif hue is not None:
                df_a = data[[x, y, hue]].dropna(subset=[x, y, hue]).copy()
                if x_is_dt:
                    df_a[x] = pd.to_datetime(df_a[x])
                    x_vals = sorted(df_a[x].unique())
                    xa = np.asarray(mdates.date2num(x_vals), dtype=float)
                elif x_is_cat:
                    x_vals = list(dict.fromkeys(df_a[x]))
                    x_labels_cat = [str(v) for v in x_vals]
                    xa = np.arange(len(x_vals), dtype=float)
                else:
                    x_vals = sorted(df_a[x].unique())
                    xa = np.asarray(x_vals, dtype=float)
                hues = list(dict.fromkeys(df_a[hue]))
                piv = df_a.pivot_table(index=x, columns=hue, values=y, aggfunc=agg, observed=False).reindex(index=x_vals, columns=hues).fillna(0.0)
                series_map = {str(h): piv[h].to_numpy(dtype=float) for h in hues}
            else:
                df_a = data[[x, y]].dropna().copy()
                if x_is_dt:
                    df_a[x] = pd.to_datetime(df_a[x])
                    df_a = df_a.sort_values(x)
                    xa = np.asarray(mdates.date2num(df_a[x].to_list()), dtype=float)
                elif x_is_cat:
                    x_labels_cat = [str(v) for v in df_a[x]]
                    xa = np.arange(len(x_labels_cat), dtype=float)
                else:
                    df_a = df_a.sort_values(x)
                    xa = df_a[x].to_numpy(dtype=float)
                series_map = {str(y): df_a[y].to_numpy(dtype=float)}
        else:
            if x is None:
                y_arr = np.asarray(data, dtype=float)
                xa = np.arange(len(y_arr), dtype=float)
                series_map = {"Série": y_arr}
            else:
                x_raw = data
                x_is_dt = is_datetime(x_raw)
                x_is_cat = (not x_is_dt) and is_categorical(x_raw)
                if x_is_dt:
                    xa = np.asarray(mdates.date2num(pd.to_datetime(x_raw).to_list()), dtype=float)
                elif x_is_cat:
                    x_labels_cat = [str(v) for v in x_raw]
                    xa = np.arange(len(x_labels_cat), dtype=float)
                else:
                    xa = np.asarray(x_raw, dtype=float)
                series_map = (
                    {str(k): np.asarray(v, dtype=float) for k, v in x.items()}
                    if isinstance(x, Mapping)
                    else {"Série": np.asarray(x, dtype=float)}
                )

        names = list(series_map.keys())
        series_sums = [float(np.nansum(series_map[k])) for k in names]
        cmap = c._palette_map(names, main=main, second=second, auto_cycle=True, pos=pos, neg=neg, values=series_sums)
        can_pchip = smooth and len(xa) >= 3 and np.all(np.diff(xa) > 0)
        xs = np.linspace(xa.min(), xa.max(), 320) if can_pchip else xa
        smooth_series = {k: (PchipInterpolator(xa, arr)(xs) if can_pchip else arr) for k, arr in series_map.items()}

        use_grad = (not stacked) if gradient is None else bool(gradient)
        has_neg = any(bool(np.any(v < -1e-9)) for v in smooth_series.values())

        if stacked and len(names) >= 1:
            pos_cum = np.zeros_like(xs)
            neg_cum = np.zeros_like(xs)
            placed_labels: list[tuple[float, float, str, str, bool]] = []

            for i, name in enumerate(names):
                ys = smooth_series[name]
                col = cmap[name]
                role = c._color_role(col)
                al = 0.30 if c.preset == "blue" else (0.86 if role == "main" else (0.76 if role == "second" else 0.52))
                pos_part = np.maximum(ys, 0.0)
                neg_part = np.minimum(ys, 0.0)

                if np.any(pos_part > 1e-9):
                    top_p = pos_cum + pos_part
                    poly = ax.fill_between(
                        xs, pos_cum, top_p, facecolor=col, alpha=al,
                        edgecolor=col if c.preset != "times" else c.TEXT,
                        linewidth=1.1 if c.preset != "times" else 0.75,
                        label=name, zorder=2.5 + i * 0.1,
                    )
                    if c.preset == "blue" and role == "main":
                        poly.set_hatch("///")
                    best_k = int(np.argmax(pos_part))
                    if pos_part[best_k] > 0:
                        placed_labels.append((float(xs[best_k]), float((pos_cum[best_k] + top_p[best_k]) / 2.0), name, col, False))
                    pos_cum = top_p

                if np.any(neg_part < -1e-9):
                    bot_n = neg_cum + neg_part
                    poly_n = ax.fill_between(
                        xs, neg_cum, bot_n, facecolor=col, alpha=al * 0.92,
                        edgecolor=bg if hatch_negative else col, linewidth=0.95,
                        label=name if not np.any(pos_part > 1e-9) else None, zorder=2.5 + i * 0.1,
                    )
                    if hatch_negative:
                        poly_n.set_hatch("////")
                    ax.plot(xs, bot_n, color=c.TEXT if c.preset == "times" else col, linewidth=0.9, alpha=0.82, zorder=3.5)
                    best_k = int(np.argmin(neg_part))
                    if abs(neg_part[best_k]) > 0:
                        placed_labels.append((float(xs[best_k]), float((neg_cum[best_k] + bot_n[best_k]) / 2.0), name, col, True))
                    neg_cum = bot_n

            if has_neg:
                ax.axhline(0.0, color=c.TEXT, linewidth=1.1, alpha=0.85, zorder=5)

            if direct_labels and len(names) > 1:
                x_lo_a, x_hi_a = float(xs[0]), float(xs[-1])
                x_sp_a = (x_hi_a - x_lo_a) or 1.0
                for lx, ly, lname, lcol, _ in placed_labels:
                    rel_x = (lx - x_lo_a) / x_sp_a
                    ha_a, dx_a = ("left", 8) if rel_x < 0.14 else (("right", -8) if rel_x > 0.86 else ("center", 0))
                    dark_ink_a = c.BACK if c.style.get("is_dark", False) else c.TEXT
                    txt_c = contrast_text_color(lcol, light="#FFFFFF", dark=dark_ink_a) if c.preset != "blue" else "#FFFFFF"
                    pill = dict(facecolor=lcol, edgecolor="none", pad=1.8, alpha=0.72) if hatch_negative else None
                    ax.text(
                        lx, ly, lname, transform=ax.transData + c._pt(ax.figure, dx_a, 0),
                        ha=ha_a, va="center", fontfamily=c.FONT_LEGEND,
                        fontsize=8.6, fontweight="bold", color=txt_c, bbox=pill, zorder=7,
                    )
            elif len(names) > 1:
                c._sort_hue_legend(ax, cmap)
        else:
            ordem = sorted(names, key=lambda k: 2 if cmap[k] in (c.MAIN, c.POS, c.NEG) else (1 if cmap[k] == c.SECOND else 0))
            for i, name in enumerate(ordem):
                ys = smooth_series[name]
                col = cmap[name]
                role = c._color_role(col)
                lw = 2.6 if role == "main" else (2.1 if role == "second" else 1.6)
                al_max = 0.56 if role == "main" else (0.42 if role == "second" else 0.24)
                if use_grad:
                    c._fill_gradient_area(ax, xs, ys, 0.0, color=col, max_alpha=al_max, min_alpha=0.04, zorder=2.0 + i * 0.2)
                else:
                    ax.fill_between(xs, 0.0, ys, color=col, alpha=al_max * 0.65, edgecolor="none", zorder=2.0 + i * 0.2)
                c._draw_glow_line(
                    ax, xs, ys, color=col, linewidth=lw,
                    alpha=0.98 if role != "base" else 0.75,
                    label=name if len(names) > 1 else None, zorder=4.0 + i * 0.2,
                )
            if len(names) > 1:
                c._sort_hue_legend(ax, cmap)
                c._expand_ylim_top(ax, 0.18)

        if x_is_dt:
            ax.xaxis_date()
            locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        elif x_is_cat:
            ax.set_xticks(np.arange(len(x_labels_cat)))
            ax.set_xticklabels(x_labels_cat)
            ax._ep_x_cat_map = {lbl: float(i) for i, lbl in enumerate(x_labels_cat)}

        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 10. RIDGELINE (dict, 1D, arrays, DataFrame x/y/hue, wide DataFrame)
    # ------------------------------------------------------------------

    def ridgeline(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        *,
        hue: str | None = None,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        pos: Any = None,
        neg: Any = None,
        overlap: float = 0.55,
        show_median: bool = True,
        show_counts: bool = False,
        bw_adjust: float = 1.05,
        sort_by: str | None = None,
    ) -> Axes:
        """Ridgeline com suporte a dict, 1D, arrays, DataFrames long (`x`, `y` ou `hue`) e wide."""
        c = self._ctx
        bg = c._surface_bg(ax)
        x_label_auto = ""

        groups: dict[Any, np.ndarray] = {}
        if data is None:
            if x is not None and y is not None:
                if is_categorical(x) and not is_categorical(y):
                    df_tmp = pd.DataFrame({"_v": y, "_c": x}).dropna()
                else:
                    df_tmp = pd.DataFrame({"_v": x, "_c": y}).dropna()
                cats = list(order) if order is not None else list(dict.fromkeys(df_tmp["_c"]))
                for ct in cats:
                    arr = df_tmp.loc[df_tmp["_c"] == ct, "_v"].to_numpy(dtype=float)
                    if len(arr) > 0:
                        groups[ct] = arr
            elif x is not None or y is not None:
                arr = np.asarray(x if x is not None else y, dtype=float)
                arr = arr[np.isfinite(arr)]
                groups["Distribuição"] = arr
                cats = ["Distribuição"]
            else:
                raise ValueError("Informe `data` ou `x`/`y` para `ridgeline`.")
        elif isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            for k, v in data.items():
                arr = np.asarray(v, dtype=float)
                arr = arr[np.isfinite(arr)]
                if len(arr) > 0:
                    groups[k] = arr
            cats = list(order) if order is not None else list(groups.keys())
        elif isinstance(data, pd.DataFrame):
            if x is None and y is None:
                num_cols = list(data.select_dtypes(include=[np.number]).columns)
                if not num_cols:
                    raise ValueError("Nenhuma coluna numerica encontrada no DataFrame para `ridgeline`.")
                cats = list(order) if order is not None else num_cols
                for col_n in cats:
                    arr = data[col_n].dropna().to_numpy(dtype=float)
                    if len(arr) > 0:
                        groups[col_n] = arr
            else:
                grp_col = y if y is not None else hue
                if grp_col is None:
                    num_col = x if x is not None else y
                    arr = data[num_col].dropna().to_numpy(dtype=float)
                    groups[str(num_col)] = arr
                    cats = [str(num_col)]
                    x_label_auto = str(num_col)
                else:
                    num_col = x if x is not None else y
                    if num_col != grp_col and is_categorical(data[num_col]) and not is_categorical(data[grp_col]):
                        num_col, grp_col = grp_col, num_col
                    x_label_auto = str(num_col)
                    df_r = data[[num_col, grp_col]].dropna()
                    cats = list(order) if order is not None else list(dict.fromkeys(df_r[grp_col]))
                    for ct in cats:
                        arr = df_r.loc[df_r[grp_col] == ct, num_col].to_numpy(dtype=float)
                        if len(arr) > 0:
                            groups[ct] = arr
                    cats = [ct for ct in cats if ct in groups]
        else:
            arr = np.asarray(data, dtype=float)
            arr = arr[np.isfinite(arr)]
            groups["Distribuição"] = arr
            cats = ["Distribuição"]

        cats = [ct for ct in cats if ct in groups and len(groups[ct]) > 0]
        if not cats:
            raise ValueError("Nenhum dado valido encontrado para `ridgeline`.")

        if sort_by is not None:
            desc = str(sort_by).startswith("-")
            key_name = str(sort_by).lstrip("-").lower()
            if key_name == "median":
                cats = sorted(cats, key=lambda ct: float(np.median(groups[ct])), reverse=desc)
            elif key_name == "mean":
                cats = sorted(cats, key=lambda ct: float(np.mean(groups[ct])), reverse=desc)
            elif key_name == "count":
                cats = sorted(cats, key=lambda ct: len(groups[ct]), reverse=desc)

        all_vals = np.concatenate([groups[ct] for ct in cats])
        x_lo, x_hi = float(np.min(all_vals)), float(np.max(all_vals))
        span = (x_hi - x_lo) or 1.0
        xs = np.linspace(x_lo - span * 0.06, x_hi + span * 0.06, 280)

        n_cats = len(cats)
        auto_cmap = c._palette_map(cats, main=main, second=second, auto_cycle=False, pos=pos, neg=neg)
        use_series_gradient = all(v is None or v is False for v in (main, second, pos, neg))
        cm_terrain = c._cmap("sequential")
        ridge_scale = 1.0 + max(0.0, float(overlap))

        ax.set_axisbelow(True)
        ax.xaxis.grid(
            True,
            linestyle=str(c.style.get("grid_linestyle", "-")),
            linewidth=float(c.style.get("grid_linewidth", 0.58)),
            color=c.LINE,
            alpha=float(c.style.get("grid_alpha", 0.72)),
            zorder=0,
        )

        for idx, cat in enumerate(cats):
            y_base = float(n_cats - 1 - idx)
            vals = groups[cat]
            if len(vals) >= 3 and np.std(vals) > 1e-9:
                kde = gaussian_kde(vals, bw_method=lambda s: s.scotts_factor() * float(bw_adjust))
                dens = kde(xs)
            else:
                mu = float(np.mean(vals))
                sd = max(span * 0.05, 1e-6)
                dens = np.exp(-0.5 * ((xs - mu) / sd) ** 2)
            d_max = float(np.max(dens)) or 1.0
            ys = y_base + (dens / d_max) * ridge_scale

            if use_series_gradient:
                if c.preset == "ml":
                    t = idx / max(n_cats - 1, 1)
                    col = to_rgba(cm_terrain(0.18 + 0.74 * t))
                    col_hex = "#{:02X}{:02X}{:02X}".format(int(col[0] * 255), int(col[1] * 255), int(col[2] * 255))
                    role = "main"
                elif c.preset == "blue":
                    col_hex, role = c.MAIN, "main"
                else:
                    col_hex = c.MAIN if idx == 0 else blend_colors(c.MAIN, c.TEXT, 0.58)
                    role = "second"
            else:
                col_hex = auto_cmap[cat]
                role = c._color_role(col_hex)

            z_row = 2.0 + idx * 0.4
            fill_al = 0.24 if c.preset == "blue" else (0.34 if role == "main" else (0.26 if role == "second" else 0.16))
            lw = 2.1 if role == "main" else (1.7 if role == "second" else 1.25)

            if not getattr(ax.figure, "_ep_texture_enabled", True) or getattr(ax, "_ep_panel_rounded", False):
                ax.fill_between(xs, y_base, ys, color=bg, alpha=0.96, zorder=z_row)

            poly_fill = ax.fill_between(xs, y_base, ys, color=col_hex, alpha=fill_al, edgecolor="none", zorder=z_row + 0.05)
            if c.preset == "blue" and role != "base":
                poly_fill.set_hatch("///")
                poly_fill.set_edgecolor(col_hex)
                poly_fill.set_linewidth(0.0)

            ax.plot([xs[0], xs[-1]], [y_base, y_base], color=c.LINE, linewidth=0.75, alpha=0.85, zorder=z_row + 0.08)
            c._draw_glow_line(ax, xs, ys, color=col_hex, linewidth=lw, alpha=0.96 if role != "base" else 0.72, zorder=z_row + 0.15)

            if show_median:
                med = float(np.median(vals))
                c._draw_styled_marker(ax, [med], [y_base], color=col_hex, size=44 if role != "base" else 30, bg=bg, role=role, zorder=z_row + 0.25)

            if show_counts:
                ax.text(
                    xs[-1], y_base + 0.22, f"n={len(vals)}",
                    transform=ax.transData + c._pt(ax.figure, 8, 0),
                    ha="left", va="bottom", fontfamily=c.FONT_LEGEND,
                    fontsize=8.0, color=c.LABEL, alpha=0.88, zorder=z_row + 0.3,
                )

        ax.set_yticks([float(n_cats - 1 - i) for i in range(n_cats)])
        ax.set_yticklabels([str(ct) for ct in cats])
        ax._ep_y_cat_map = {str(ct): float(n_cats - 1 - i) for i, ct in enumerate(cats)}
        ax.set_ylim(-0.35, (n_cats - 1) + ridge_scale + 0.28)
        ax.set_xlim(xs[0], xs[-1] + (span * 0.14 if show_counts else 0.0))
        if "left" in ax.spines:
            ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=10)
        if x_label_auto:
            ax.set_xlabel(x_label_auto)
        ax.set_ylabel("")
        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 11. SWARMPLOT (1D, 2D cat+num v/h, dict, wide DataFrame, hue, size, threshold)
    # ------------------------------------------------------------------

    def swarmplot(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        *,
        hue: str | None = None,
        size: str | None = None,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        pos: Any = None,
        neg: Any = None,
        threshold: float | str | None = None,
        threshold_label: str = "Média",
        above_color: str | None = None,
        below_color: str | None = None,
        marker_size: float = 38.0,
        orient: str | None = None,
    ) -> Axes:
        """Beeswarm sem sobreposicao com suporte a 1D, 2D, dict, wide DataFrame, `hue`, `size` e `threshold`."""
        c = self._ctx
        bg = c._surface_bg(ax)

        if data is None:
            if x is not None and y is not None:
                df_s = pd.DataFrame({"_a": x, "_b": y}).dropna()
                b_cat = is_categorical(df_s["_b"]) and not is_categorical(df_s["_a"])
                cat_col, num_col = ("_b", "_a") if b_cat else ("_a", "_b")
                ori = normalize_orient(orient, default="h" if b_cat else "v")
            elif x is not None or y is not None:
                arr = pd.Series(x if x is not None else y).dropna()
                df_s = pd.DataFrame({"_cat": [""] * len(arr), "_val": arr.to_numpy(dtype=float)})
                cat_col, num_col = "_cat", "_val"
                ori = normalize_orient(orient, default="h" if x is not None else "v")
            else:
                raise ValueError("Informe `data` ou `x`/`y` para `swarmplot`.")
        elif isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            rows = [{"_cat": k, "_val": float(v)} for k, arr in data.items() for v in arr]
            df_s = pd.DataFrame(rows)
            cat_col, num_col = "_cat", "_val"
            ori = normalize_orient(orient, default="v")
        elif isinstance(data, pd.DataFrame):
            if x is None and y is None:
                num_cols = list(data.select_dtypes(include=[np.number]).columns)
                if not num_cols:
                    raise ValueError("Nenhuma coluna numerica encontrada no DataFrame para `swarmplot`.")
                df_s = data[num_cols].melt(var_name="_cat", value_name="_val").dropna()
                cat_col, num_col = "_cat", "_val"
                ori = normalize_orient(orient, default="v")
            elif x is None or y is None:
                num_col = x if x is not None else y
                cols = [col for col in [num_col, hue, size] if col is not None]
                df_s = data[cols].dropna(subset=[num_col]).copy()
                df_s["_cat"] = ""
                cat_col = "_cat"
                ori = normalize_orient(orient, default="h" if x is not None else "v")
            else:
                y_cat = is_categorical(data[y]) and not is_categorical(data[x])
                cat_col, num_col = (y, x) if y_cat else (x, y)
                ori = normalize_orient(orient, default="h" if y_cat else "v")
                cols = [col for col in [cat_col, num_col, hue, size] if col is not None]
                df_s = data[cols].dropna(subset=[cat_col, num_col]).copy()
        else:
            arr = pd.Series(data).dropna()
            df_s = pd.DataFrame({"_cat": [""] * len(arr), "_val": arr.to_numpy(dtype=float)})
            cat_col, num_col = "_cat", "_val"
            ori = normalize_orient(orient, default="h")

        cats = list(order) if order is not None else list(dict.fromkeys(df_s[cat_col]))
        if not cats:
            raise ValueError("Nenhuma categoria encontrada para `swarmplot`.")

        all_vals = df_s[num_col].to_numpy(dtype=float)
        v_min, v_max = float(np.min(all_vals)), float(np.max(all_vals))
        v_span = (v_max - v_min) or 1.0

        if size is not None and size in df_s.columns:
            s_raw = df_s[size].to_numpy(dtype=float)
            s_max, s_min = float(np.nanmax(s_raw)) or 1.0, float(np.nanmin(s_raw))
            s_norm = (s_raw - s_min) / max(s_max - s_min, 1e-9)
            df_s["_sz"] = 14.0 + s_norm * (marker_size * 2.1)
        else:
            df_s["_sz"] = float(marker_size)

        thr_val: float | None = None
        if threshold is not None:
            if isinstance(threshold, str):
                tkey = threshold.strip().lower()
                if tkey == "mean":
                    thr_val = float(np.mean(all_vals))
                elif tkey == "median":
                    thr_val = float(np.median(all_vals))
                else:
                    raise ValueError("`threshold` texto deve ser 'mean' ou 'median', ou um valor numerico.")
            else:
                thr_val = float(threshold)

        default_above = c.POS if pos is True else c.SECOND
        default_below = c.NEG if neg is True else c.MAIN
        col_above = c._resolve_color(above_color, default_above)
        col_below = c._resolve_color(below_color, default_below)
        has_cat_hl = any(v is not None and v is not False for v in (main, second, pos, neg))
        cat_cmap = c._palette_map(cats, main=main, second=second, auto_cycle=False, pos=pos, neg=neg) if has_cat_hl else None
        hue_cmap = None
        if hue is not None and thr_val is None:
            hues = list(dict.fromkeys(df_s[hue].dropna()))
            hue_cmap = c._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)

        n_cats = len(cats)
        scale_rx = 0.0145 * max(1.0, n_cats / 8.0)
        scale_ry = v_span * 0.0046

        legend_seen: set[str] = set()
        for ci, cat in enumerate(cats):
            sub = df_s[df_s[cat_col] == cat].copy()
            if len(sub) == 0:
                continue
            vals = sub[num_col].to_numpy(dtype=float)
            szs = sub["_sz"].to_numpy(dtype=float)
            r_mult = np.sqrt(szs)
            offs = _beeswarm_offsets(vals, r_mult * scale_ry, r_mult * scale_rx, max_spread=0.41)
            cat_coords = ci + offs

            if thr_val is not None:
                is_above = vals >= thr_val
                for mask, col_use in [(~is_above, col_below), (is_above, col_above)]:
                    if not np.any(mask):
                        continue
                    xs_p = cat_coords[mask] if ori == "v" else vals[mask]
                    ys_p = vals[mask] if ori == "v" else cat_coords[mask]
                    ax.scatter(xs_p, ys_p, s=szs[mask], color=col_use, alpha=0.92, edgecolors=bg, linewidths=0.75, zorder=4)
                    if c.style.get("line_glow", False):
                        ax.scatter(xs_p, ys_p, s=szs[mask] * 2.1, color=col_use, alpha=0.12, edgecolors="none", zorder=3.5)
            elif hue_cmap is not None and hue is not None:
                for h_val, col_use in hue_cmap.items():
                    mask = (sub[hue] == h_val).to_numpy()
                    if not np.any(mask):
                        continue
                    role = c._color_role(col_use)
                    xs_p = cat_coords[mask] if ori == "v" else vals[mask]
                    ys_p = vals[mask] if ori == "v" else cat_coords[mask]
                    lbl = str(h_val) if str(h_val) not in legend_seen else None
                    if lbl:
                        legend_seen.add(lbl)
                    ax.scatter(
                        xs_p, ys_p, s=szs[mask], color=col_use,
                        alpha=0.94 if role == "main" else (0.86 if role == "second" else 0.45),
                        edgecolors=bg, linewidths=0.75, label=lbl,
                        zorder=5 if role == "main" else (4 if role == "second" else 3),
                    )
            else:
                col_use = cat_cmap[cat] if cat_cmap is not None else c.MAIN
                role = c._color_role(col_use) if cat_cmap is not None else "main"
                xs_p = cat_coords if ori == "v" else vals
                ys_p = vals if ori == "v" else cat_coords
                ax.scatter(
                    xs_p, ys_p, s=szs, color=col_use,
                    alpha=0.94 if role != "base" else 0.55, edgecolors=bg, linewidths=0.75,
                    zorder=5 if role == "main" else (4 if role == "second" else 3),
                )

        if thr_val is not None:
            pill = dict(facecolor=bg, edgecolor="none", pad=1.8, alpha=0.92)
            if ori == "v":
                ax.axhline(thr_val, color=c.TEXT, linewidth=1.15, alpha=0.82, zorder=6)
                if threshold_label:
                    ax.text(
                        0.0, thr_val, threshold_label, transform=ax.get_yaxis_transform() + c._pt(ax.figure, 4, 5),
                        ha="left", va="bottom", fontfamily=c.FONT_LEGEND, fontsize=8.4, fontweight="bold",
                        color=c.TEXT, bbox=pill, zorder=7,
                    )
            else:
                ax.axvline(thr_val, color=c.TEXT, linewidth=1.15, alpha=0.82, zorder=6)
                if threshold_label:
                    ax.text(
                        thr_val, 1.0, threshold_label, transform=ax.get_xaxis_transform() + c._pt(ax.figure, 5, -4),
                        ha="left", va="top", fontfamily=c.FONT_LEGEND, fontsize=8.4, fontweight="bold",
                        color=c.TEXT, bbox=pill, zorder=7,
                    )

        cat_pos = np.arange(n_cats, dtype=float)
        single_blank = (n_cats == 1 and cats[0] == "")
        if ori == "v":
            ax.set_xticks([] if single_blank else cat_pos)
            if not single_blank:
                ax.set_xticklabels([str(ct) for ct in cats])
                ax._ep_x_cat_map = {str(ct): float(i) for i, ct in enumerate(cats)}
            ax.set_xlim(-0.62, n_cats - 0.38)
            ax.set_xlabel("")
            if num_col not in ("_val", "_a", "_b"):
                ax.set_ylabel(str(num_col))
        else:
            ax.set_yticks([] if single_blank else cat_pos)
            if not single_blank:
                ax.set_yticklabels([str(ct) for ct in cats])
                ax._ep_y_cat_map = {str(ct): float(i) for i, ct in enumerate(cats)}
            ax.set_ylim(-0.62, n_cats - 0.38)
            ax.set_ylabel("")
            if num_col not in ("_val", "_a", "_b"):
                ax.set_xlabel(str(num_col))

        if hue_cmap is not None:
            c._sort_hue_legend(ax, hue_cmap)
            c._expand_ylim_top(ax, 0.16)

        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 12. DUMBBELL (wide 2/3 pontos, long DataFrame via `hue`, arrays, dict)
    # ------------------------------------------------------------------

    def dumbbell(
        self,
        ax: Axes,
        data: Any = None,
        y: Any = None,
        start: Any = None,
        end: Any = None,
        *,
        x: Any = None,
        mid: Any = None,
        hue: str | None = None,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        pos: Any = None,
        neg: Any = None,
        show_delta: bool = True,
        delta_kind: str = "pct",
        kind: str = "num",
        decimals: int = 0,
        labels: Sequence[str] | None = None,
        sort_by: str | None = None,
        style: str | None = None,
        agg: str = "mean",
    ) -> Axes:
        """Dumbbell/range de 2 ou 3 marcos; aceita DataFrame wide, long (`x`, `y`, `hue`), dict ou arrays."""
        c = self._ctx
        bg = c._surface_bg(ax)

        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            cats = list(order) if order is not None else list(data.keys())
            tuples = [tuple(data[k]) for k in cats]
            v_start = np.asarray([t[0] for t in tuples], dtype=float)
            if len(tuples[0]) >= 3:
                v_mid = np.asarray([t[1] for t in tuples], dtype=float)
                v_end = np.asarray([t[2] for t in tuples], dtype=float)
                default_lbls = ["Início", "Meio", "Atual"]
            else:
                v_mid = None
                v_end = np.asarray([t[1] for t in tuples], dtype=float)
                default_lbls = ["Antes", "Depois"]
        elif isinstance(data, pd.DataFrame):
            # Modo long DataFrame `(df, x="valor", y="pais", hue="ano")`
            if hue is not None and (start is None or end is None):
                val_col = x if x is not None else start
                cat_col = y
                if cat_col is None or val_col is None:
                    raise ValueError("Em formato long com `hue`, informe `x` (valor), `y` (categoria) e `hue` (2 ou 3 marcos).")
                hues = list(dict.fromkeys(data[hue].dropna()))
                if len(hues) < 2:
                    raise ValueError("`hue` em `dumbbell` precisa ter pelo menos 2 marcos distintos.")
                piv = data.pivot_table(index=cat_col, columns=hue, values=val_col, aggfunc=agg, observed=False)
                cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))
                piv = piv.reindex(cats)
                v_start = piv[hues[0]].to_numpy(dtype=float)
                if len(hues) >= 3:
                    v_mid = piv[hues[1]].to_numpy(dtype=float)
                    v_end = piv[hues[-1]].to_numpy(dtype=float)
                    default_lbls = [str(hues[0]), str(hues[1]), str(hues[-1])]
                else:
                    v_mid = None
                    v_end = piv[hues[1]].to_numpy(dtype=float)
                    default_lbls = [str(hues[0]), str(hues[1])]
            else:
                if y is None or start is None or end is None:
                    raise ValueError("Quando `data` e um DataFrame, informe `y`, `start` e `end` (ou `x`, `y` e `hue`).")
                cols = [col for col in [y, start, mid, end] if col is not None]
                df_d = data[cols].dropna(subset=[y, start, end]).copy()
                cats = list(order) if order is not None else list(df_d[y])
                df_d = df_d.set_index(y).reindex(cats).reset_index()
                v_start = df_d[start].to_numpy(dtype=float)
                v_end = df_d[end].to_numpy(dtype=float)
                v_mid = df_d[mid].to_numpy(dtype=float) if mid is not None else None
                default_lbls = [str(start), str(mid), str(end)] if mid is not None else [str(start), str(end)]
        elif data is None:
            if y is None or start is None or end is None:
                raise ValueError("Informe `y`, `start` e `end` (ou `data`) para `dumbbell`.")
            cats = list(y)
            v_start = np.asarray(start, dtype=float)
            v_end = np.asarray(end, dtype=float)
            v_mid = np.asarray(mid, dtype=float) if mid is not None else None
            default_lbls = ["Início", "Meio", "Atual"] if v_mid is not None else ["Antes", "Depois"]
        else:
            cats = list(data)
            v_start = np.asarray(y if start is None else start, dtype=float)
            v_end = np.asarray(start if end is None else end, dtype=float)
            v_mid = np.asarray(mid, dtype=float) if mid is not None else None
            if order is not None:
                idx_map = {ct: i for i, ct in enumerate(cats)}
                idxs = [idx_map[ct] for ct in order if ct in idx_map]
                cats = [cats[i] for i in idxs]
                v_start, v_end = v_start[idxs], v_end[idxs]
                if v_mid is not None:
                    v_mid = v_mid[idxs]
            default_lbls = ["Início", "Meio", "Atual"] if v_mid is not None else ["Antes", "Depois"]

        if sort_by is not None:
            skey = str(sort_by).strip().lower()
            if skey == "delta":
                ord_i = np.argsort(-(v_end - v_start))
            elif skey == "pct":
                ord_i = np.argsort(-((v_end - v_start) / np.where(np.abs(v_start) > 1e-9, np.abs(v_start), 1.0)))
            elif skey == "end":
                ord_i = np.argsort(-v_end)
            else:
                ord_i = np.argsort(-v_start)
            cats = [cats[i] for i in ord_i]
            v_start, v_end = v_start[ord_i], v_end[ord_i]
            if v_mid is not None:
                v_mid = v_mid[ord_i]

        n = len(cats)
        if n == 0:
            raise ValueError("Nenhum dado valido encontrado para `dumbbell`.")

        lbls = list(labels) if labels is not None else default_lbls
        bar_mode = style if style is not None else ("dot" if c.preset == "ml" else "bar")
        has_hl = any(v is not None and v is not False for v in (main, second, pos, neg))
        deltas_db = (v_end - v_start).tolist()
        cmap = (
            c._palette_map(cats, main=main, second=second, pos=pos, neg=neg, values=deltas_db, signed_values=True)
            if has_hl
            else {ct: c.SECOND for ct in cats}
        )

        ax.set_axisbelow(True)
        ax.xaxis.grid(
            True,
            linestyle=str(c.style.get("grid_linestyle", "-")),
            linewidth=float(c.style.get("grid_linewidth", 0.58)),
            color=c.LINE,
            alpha=float(c.style.get("grid_alpha", 0.72)),
            zorder=0,
        )

        all_v = np.concatenate([v_start, v_end] + ([v_mid[np.isfinite(v_mid)]] if v_mid is not None else []))
        x_min, x_max = float(np.nanmin(all_v)), float(np.nanmax(all_v))
        x_span = (x_max - x_min) or 1.0
        cap_w = x_span * 0.022

        for i, cat in enumerate(cats):
            yp = float(n - 1 - i)
            s_v, e_v = float(v_start[i]), float(v_end[i])
            m_v = float(v_mid[i]) if (v_mid is not None and np.isfinite(v_mid[i])) else None
            col = cmap[cat]
            role = c._color_role(col) if has_hl else "main"
            is_dim = has_hl and role == "base"

            span_lo = min([v for v in [s_v, m_v, e_v] if v is not None])
            span_hi = max([v for v in [s_v, m_v, e_v] if v is not None])

            if bar_mode == "bar":
                bar_h = 0.24 if not is_dim else 0.18
                cap_h = 0.62 if not is_dim else 0.46
                al_conn = 0.88 if not is_dim else 0.46
                if c.preset == "blue":
                    ax.add_patch(Rectangle((span_lo, yp - bar_h / 2.0), span_hi - span_lo, bar_h, facecolor=to_rgba(col, 0.28 if not is_dim else 0.12), edgecolor=col, linewidth=1.3 if not is_dim else 0.8, zorder=3))
                else:
                    ax.add_patch(Rectangle((span_lo, yp - bar_h / 2.0), span_hi - span_lo, bar_h, facecolor=col, alpha=al_conn, edgecolor="none", zorder=3))

                milestones = [(s_v, 0.28), (e_v, 0.88)] if m_v is None else [(s_v, 0.26), (m_v, 0.56), (e_v, 0.90)]
                for mv, mal in milestones:
                    al_use = mal if not is_dim else mal * 0.55
                    if c.preset == "blue":
                        ax.add_patch(Rectangle((mv - cap_w / 2.0, yp - cap_h / 2.0), cap_w, cap_h, facecolor=to_rgba(col, al_use * 0.55), edgecolor=col, linewidth=1.2 if not is_dim else 0.75, zorder=4))
                    else:
                        ax.add_patch(Rectangle((mv - cap_w / 2.0, yp - cap_h / 2.0), cap_w, cap_h, facecolor=col, alpha=al_use, edgecolor="none", zorder=4))
            else:
                lw = 3.2 if not is_dim else 1.8
                c._draw_glow_line(ax, [span_lo, span_hi], [yp, yp], color=col, linewidth=lw, alpha=0.88 if not is_dim else 0.48, zorder=3)
                ax.scatter([s_v], [yp], facecolor=bg, edgecolor=col, s=64 if not is_dim else 42, linewidths=1.8, zorder=5)
                if m_v is not None:
                    ax.scatter([m_v], [yp], facecolor=blend_colors(col, bg, 0.5), edgecolor=col, s=68 if not is_dim else 44, linewidths=1.5, zorder=5)
                c._draw_styled_marker(ax, [e_v], [yp], color=col, size=92 if not is_dim else 56, bg=bg, role=role, zorder=6)

            if i == 0 and lbls:
                pts_top = [s_v, e_v] if m_v is None else [s_v, m_v, e_v]
                for pv, plbl in zip(pts_top, lbls):
                    ax.plot([pv, pv], [yp + 0.36, yp + 0.50], color=c.LABEL, linewidth=0.7, alpha=0.7, zorder=5)
                    ax.text(pv, yp + 0.55, str(plbl), ha="center", va="bottom", fontfamily=c.FONT_LEGEND, fontsize=8.2, fontweight="bold", color=c.LABEL, zorder=6)

            if show_delta:
                diff = e_v - s_v
                if delta_kind == "pct" and abs(s_v) > 1e-9:
                    pct_val = (diff / abs(s_v)) * 100.0
                    d_str = f"{'+' if pct_val > 0 else ''}{c._fmt_num(pct_val, 'pct', decimals)}"
                elif delta_kind == "end":
                    d_str = c._fmt_num(e_v, kind, decimals)
                else:
                    d_str = f"{'+' if diff > 0 else ''}{c._fmt_num(diff, kind, decimals)}"

                ax.text(
                    span_hi + cap_w * 0.6, yp, d_str, transform=ax.transData + c._pt(ax.figure, 8, 0),
                    ha="left", va="center", fontfamily=c.FONT_LEGEND,
                    fontsize=9.0 if not is_dim else 8.2, fontweight="bold" if not is_dim else "normal",
                    color=c.LABEL if is_dim else col, zorder=7,
                )

        ax.set_yticks([float(n - 1 - i) for i in range(n)])
        ax.set_yticklabels([str(ct) for ct in cats])
        ax._ep_y_cat_map = {str(ct): float(n - 1 - i) for i, ct in enumerate(cats)}
        ax.set_ylim(-0.62, n - 0.05)
        ax.set_xlim(x_min - x_span * 0.06, x_max + x_span * (0.20 if show_delta else 0.08))
        if "left" in ax.spines:
            ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=10)
        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 13. GANTT (DataFrame, dict, arrays; datas ou numeros; `hue` ou `group`)
    # ------------------------------------------------------------------

    def gantt(
        self,
        ax: Axes,
        data: Any = None,
        task: Any = None,
        start: Any = None,
        end: Any = None,
        *,
        y: Any = None,
        hue: Any = None,
        group: Any = None,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        pos: Any = None,
        neg: Any = None,
        label_pos: str = "below",
        bar_height: float = 0.56,
        top_axis: bool = True,
    ) -> Axes:
        """Cronograma Gantt (datas ou intervalos numericos); aceita DataFrame, dict ou arrays e `hue`/`group`."""
        c = self._ctx
        task_arg = task if task is not None else y
        grp_arg = hue if hue is not None else group

        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            rows = [{"_task": str(k), "_start": v[0], "_end": v[1]} for k, v in data.items()]
            df_g = pd.DataFrame(rows)
            task_col, start_col, end_col, grp_col = "_task", "_start", "_end", None
        elif isinstance(data, pd.DataFrame):
            if task_arg is None or start is None or end is None:
                raise ValueError("Quando `data` e um DataFrame, informe `task` (ou `y`), `start` e `end`.")
            task_col, start_col, end_col, grp_col = str(task_arg), str(start), str(end), (str(grp_arg) if grp_arg is not None else None)
            cols = [col for col in [task_col, start_col, end_col, grp_col] if col is not None]
            df_g = data[cols].dropna(subset=[task_col, start_col, end_col]).copy()
        elif data is None and task_arg is not None and start is not None and end is not None:
            d_tmp: dict[str, Any] = {"_task": list(task_arg), "_start": list(start), "_end": list(end)}
            if grp_arg is not None:
                d_tmp["_grp"] = list(grp_arg)
            df_g = pd.DataFrame(d_tmp)
            task_col, start_col, end_col, grp_col = "_task", "_start", "_end", ("_grp" if grp_arg is not None else None)
        else:
            raise ValueError("Informe um DataFrame, dict `{tarefa: (inicio, fim)}` ou arrays `task`, `start`, `end`.")

        if order is not None:
            order_map = {t: i for i, t in enumerate(order)}
            df_g["_ord"] = df_g[task_col].map(lambda t: order_map.get(t, 999999))
            df_g = df_g.sort_values("_ord").drop(columns=["_ord"])

        s_col, e_col = df_g[start_col], df_g[end_col]
        is_dt = is_datetime(s_col) or is_datetime(e_col)
        if not is_dt and (pd.api.types.is_object_dtype(s_col) or pd.api.types.is_string_dtype(s_col)):
            try:
                s_parsed, e_parsed = pd.to_datetime(s_col), pd.to_datetime(e_col)
                is_dt = True
                s_nums = np.asarray(mdates.date2num(s_parsed.to_list()), dtype=float)
                e_nums = np.asarray(mdates.date2num(e_parsed.to_list()), dtype=float)
            except Exception:
                s_nums, e_nums = s_col.to_numpy(dtype=float), e_col.to_numpy(dtype=float)
        elif is_dt:
            s_nums = np.asarray(mdates.date2num(pd.to_datetime(s_col).to_list()), dtype=float)
            e_nums = np.asarray(mdates.date2num(pd.to_datetime(e_col).to_list()), dtype=float)
        else:
            s_nums, e_nums = s_col.to_numpy(dtype=float), e_col.to_numpy(dtype=float)

        n = len(df_g)
        if n == 0:
            raise ValueError("Nenhum item valido para `gantt`.")

        if grp_col is not None:
            groups = list(dict.fromkeys(df_g[grp_col].dropna()))
            cmap = c._palette_map(groups, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
            row_cols = [cmap[g] for g in df_g[grp_col]]
        else:
            tasks_list = list(df_g[task_col])
            cmap = c._palette_map(tasks_list, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
            row_cols = [cmap[t] for t in tasks_list]

        ax.set_axisbelow(True)
        ax.xaxis.grid(
            True,
            linestyle=str(c.style.get("grid_linestyle", "-")),
            linewidth=float(c.style.get("grid_linewidth", 0.58)),
            color=c.LINE,
            alpha=float(c.style.get("grid_alpha", 0.78)),
            zorder=0,
        )

        step_y = 0.88 if label_pos == "below" else 1.0
        y_coords = [float(n - 1 - i) * step_y for i in range(n)]
        tasks = [str(t) for t in df_g[task_col]]

        for i, (t_name, s_v, e_v, col) in enumerate(zip(tasks, s_nums, e_nums, row_cols)):
            yp = y_coords[i]
            dur = max(e_v - s_v, 0.0)
            role = c._color_role(col)
            if c.preset == "blue":
                patch = Rectangle((s_v, yp - bar_height / 2.0), dur, bar_height, facecolor=to_rgba(col, 0.25 if role != "base" else 0.12), edgecolor=col, linewidth=1.4 if role != "base" else 0.9, hatch="///" if role == "main" else None, zorder=3 + i * 0.05)
            elif c.preset == "ml":
                patch = Rectangle((s_v, yp - bar_height / 2.0), dur, bar_height, facecolor=to_rgba(col, 0.72 if role != "base" else 0.40), edgecolor=col, linewidth=1.4, zorder=3 + i * 0.05)
            else:
                patch = Rectangle((s_v, yp - bar_height / 2.0), dur, bar_height, facecolor=col, alpha=0.84 if role != "base" else 0.56, edgecolor="none", zorder=3 + i * 0.05)
            ax.add_patch(patch)

            if label_pos == "below":
                ax.text(
                    s_v, yp - bar_height / 2.0, t_name, transform=ax.transData + c._pt(ax.figure, 1, -4),
                    ha="left", va="top", fontfamily=c.FONT_LEGEND, fontsize=8.3,
                    fontweight="bold" if role == "main" else "normal", color=c.TEXT if role != "base" else c.LABEL, zorder=6,
                )
            elif label_pos == "inside":
                dark_ink_g = c.BACK if c.style.get("is_dark", False) else c.TEXT
                txt_col = contrast_text_color(col, light="#FFFFFF", dark=dark_ink_g)
                ax.text(s_v + dur / 2.0, yp, t_name, ha="center", va="center", fontfamily=c.FONT_LEGEND, fontsize=8.3, fontweight="bold", color=txt_col, zorder=6)

        if label_pos == "left":
            ax.set_yticks(y_coords)
            ax.set_yticklabels(tasks)
            ax.tick_params(axis="y", length=0, pad=10)
        else:
            ax.set_yticks([])

        x_lo, x_hi = float(np.min(s_nums)), float(np.max(e_nums))
        x_span = (x_hi - x_lo) or 1.0
        ax.set_xlim(x_lo - x_span * 0.02, x_hi + x_span * 0.04)
        ax.set_ylim(-1.05, (y_coords[0] if y_coords else 0.0) + 0.62)

        if is_dt:
            ax.xaxis_date()
            locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

        if top_axis:
            ax.xaxis.tick_top()
            ax.xaxis.set_label_position("top")
            if "bottom" in ax.spines:
                ax.spines["bottom"].set_visible(False)
            if "left" in ax.spines:
                ax.spines["left"].set_visible(False)
            ax.spines["top"].set_visible(True)
            ax.spines["top"].set_color(c.LINE)
            ax.spines["top"].set_linewidth(0.85)
            ax.tick_params(axis="x", top=True, bottom=False, length=3.5, pad=6)

        if grp_col is not None and len(cmap) > 1:
            handles = [Rectangle((0, 0), 1, 1, facecolor=col_v, edgecolor="none", alpha=0.88) for col_v in cmap.values()]
            c._style_hue_legend(ax, handles=handles, labels=[str(k) for k in cmap.keys()], loc="lower left")

        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 14. RADAR (1 serie, dict multi-serie, DataFrame long `x`/`y`/`hue` ou wide)
    # ------------------------------------------------------------------

    def radar(
        self,
        ax: Axes,
        data: Any = None,
        categories: Sequence[str] | str | None = None,
        values: str | Sequence[float] | None = None,
        *,
        x: Any = None,
        y: Any = None,
        hue: str | None = None,
        main: Any = None,
        second: Any = None,
        pos: Any = None,
        neg: Any = None,
        rmax: float | None = None,
        rings: int = 4,
        show_values: bool = True,
        kind: str = "num",
        decimals: int = 1,
        fill_alpha: float | None = None,
        agg: str = "mean",
    ) -> Axes:
        """Radar/polar em 2D nativo; aceita `(x, y, hue)`, `(categories, values)`, DataFrame wide, dict ou arrays."""
        c = self._ctx
        bg = c._surface_bg(ax)
        cat_arg = categories if categories is not None else x
        val_arg = values if values is not None else y

        series_dict: dict[str, np.ndarray] = {}
        cats: list[str] = []

        if isinstance(data, pd.DataFrame):
            # Modo wide DataFrame `(df, x="modelo", y=["M1", "M2", "M3"])`
            if is_sequence_not_str(val_arg):
                cats = [str(ct) for ct in val_arg]
                idx_col = str(cat_arg) if cat_arg is not None else None
                for i_row, row in data.iterrows():
                    s_name = str(row[idx_col]) if idx_col is not None else str(i_row)
                    series_dict[s_name] = np.asarray([float(row[ct]) for ct in cats], dtype=float)
            elif cat_arg is not None and val_arg is not None:
                cat_col, val_col = str(cat_arg), str(val_arg)
                cats = [str(ct) for ct in dict.fromkeys(data[cat_col].dropna())]
                if hue is None:
                    grp = data.groupby(cat_col, observed=False)[val_col].agg(agg)
                    series_dict["Série"] = np.asarray([float(grp.get(ct, 0.0)) for ct in cats], dtype=float)
                else:
                    for h_name in dict.fromkeys(data[hue].dropna()):
                        sub = data[data[hue] == h_name].groupby(cat_col, observed=False)[val_col].agg(agg)
                        series_dict[str(h_name)] = np.asarray([float(sub.get(ct, 0.0)) for ct in cats], dtype=float)
            else:
                raise ValueError("Quando `data` e um DataFrame, informe `x` e `y` (ou `categories` e `values`).")
        elif isinstance(data, Mapping):
            if cat_arg is None or isinstance(cat_arg, str):
                raise ValueError("Quando `data` e um dicionario `{serie: valores}`, informe a lista `categories` (ou `x`).")
            cats = [str(ct) for ct in cat_arg]
            for k, v in data.items():
                series_dict[str(k)] = np.asarray(v, dtype=float)
        elif data is None and cat_arg is not None and val_arg is not None:
            cats = [str(ct) for ct in cat_arg]
            series_dict["Série"] = np.asarray(val_arg, dtype=float)
        elif data is not None:
            cats = [str(ct) for ct in data]
            vals_arr = np.asarray(cat_arg if val_arg is None else val_arg, dtype=float)
            series_dict["Série"] = vals_arr
        else:
            raise ValueError("Informe `data` ou `x`/`y` (ou `categories`/`values`) para `radar`.")

        n_vars = len(cats)
        if n_vars < 3:
            raise ValueError("`radar` requer pelo menos 3 categorias.")

        all_v = np.concatenate(list(series_dict.values()))
        r_top = float(rmax) if rmax is not None else float(np.nanmax(all_v)) * 1.12
        if r_top <= 0:
            r_top = 1.0

        angles = np.pi / 2.0 - np.linspace(0.0, 2.0 * np.pi, n_vars, endpoint=False)
        ring_ls = "--" if c.preset == "blue" else "-"
        ring_col = c.LABEL if c.preset == "blue" else c.LINE
        ring_al = 0.42 if c.preset == "blue" else 0.85
        scale_ang = np.pi / 2.0 - np.deg2rad(22.0)

        for k in range(1, int(rings) + 1):
            frac = k / float(rings)
            ax.add_patch(
                Circle(
                    (0.0, 0.0), frac, facecolor="none", edgecolor=ring_col,
                    linestyle=ring_ls if k < rings else "-", linewidth=0.95 if k == rings else 0.65,
                    alpha=ring_al if k < rings else min(1.0, ring_al + 0.2), zorder=1,
                )
            )
            ax.text(
                frac * float(np.cos(scale_ang)), frac * float(np.sin(scale_ang)),
                c._fmt_num(r_top * frac, kind, decimals),
                ha="left", va="bottom", fontfamily=c.FONT_AXIS, fontsize=7.2, color=c.LABEL, alpha=0.72, zorder=2,
            )

        for ang, cat in zip(angles, cats):
            cx, cy = float(np.cos(ang)), float(np.sin(ang))
            ax.plot([0.0, cx], [0.0, cy], color=ring_col, linewidth=0.65, alpha=ring_al, zorder=1)
            lx, ly = 1.16 * cx, 1.16 * cy
            ha = "center" if abs(cx) < 0.18 else ("left" if cx > 0 else "right")
            va = "center" if abs(cy) < 0.18 else ("bottom" if cy > 0 else "top")
            ax.text(lx, ly, cat, ha=ha, va=va, fontfamily=c.FONT_AXIS, fontsize=8.8, fontweight="bold", color=c.TEXT, zorder=6)

        names = list(series_dict.keys())
        cmap = c._palette_map(names, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
        ordem = sorted(names, key=lambda s: 2 if cmap[s] in (c.MAIN, c.POS, c.NEG) else (1 if cmap[s] == c.SECOND else 0))

        for i, s_name in enumerate(ordem):
            vals = np.clip(series_dict[s_name], 0.0, r_top)
            radii = vals / r_top
            px, py = radii * np.cos(angles), radii * np.sin(angles)
            px_c, py_c = np.append(px, px[0]), np.append(py, py[0])

            col = cmap[s_name]
            role = c._color_role(col)
            f_al = float(fill_alpha) if fill_alpha is not None else (0.24 if role == "main" else (0.18 if role == "second" else 0.10))
            lw = 2.4 if role == "main" else (1.9 if role == "second" else 1.35)

            poly = Polygon(np.column_stack([px, py]), closed=True, facecolor=col, alpha=f_al, edgecolor="none", zorder=3 + i * 0.2)
            if c.preset == "blue" and role == "main":
                poly.set_hatch("///")
                poly.set_edgecolor(col)
                poly.set_linewidth(0.0)
            ax.add_patch(poly)

            c._draw_glow_line(ax, px_c, py_c, color=col, linewidth=lw, alpha=0.96 if role != "base" else 0.65, label=s_name if len(names) > 1 else None, zorder=4 + i * 0.2)
            c._draw_styled_marker(ax, px, py, color=col, size=46 if role == "main" else (36 if role == "second" else 24), bg=bg, role=role, zorder=5 + i * 0.2)

            if show_values and len(names) <= 2 and role != "base":
                for ang, rv, vx, vy in zip(angles, vals, px, py):
                    off = 0.10 if (len(names) == 1 or role == "main") else -0.10
                    ax.text(vx + off * np.cos(ang), vy + off * np.sin(ang), c._fmt_num(float(rv), kind, decimals), ha="center", va="center", fontfamily=c.FONT_LEGEND, fontsize=7.8, fontweight="bold", color=col, zorder=7)

        if len(names) > 1:
            handles, leg_labels = ax.get_legend_handles_labels()
            cmap_str = {str(k): v for k, v in cmap.items()}
            pares = sorted(
                zip(handles, leg_labels),
                key=lambda t: 0 if cmap_str.get(str(t[1])) in (c.MAIN, c.POS, c.NEG) else (1 if cmap_str.get(str(t[1])) == c.SECOND else 2),
            )
            c._style_hue_legend(ax, handles=[p[0] for p in pares], labels=[p[1] for p in pares], loc="upper center")

        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_aspect("equal")
        ax.set_xlim(-1.46, 1.46)
        ax.set_ylim(-1.34, 1.62 if len(names) > 1 else 1.40)
        ax.set_xticks([])
        ax.set_yticks([])
        return ax

    # ------------------------------------------------------------------
    # 15. HEATMAP (matriz 2D, correlacao, crosstab, pivot via `values=` ou `z=`, arrays)
    # ------------------------------------------------------------------

    def heatmap(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        values: str | None = None,
        agg: str = "mean",
        triangular: bool | None = None,
        kind: str = "num",
        decimals: int = 2,
        cmap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        center: float | None = None,
        *,
        z: Any = None,
    ) -> Axes:
        """Heatmap com contraste automatico WCAG; aceita matriz 2D, crosstab `(x, y)`, pivot `(x, y, z/values)` ou arrays."""
        c = self._ctx
        bg = c._surface_bg(ax)
        val_arg = values if values is not None else z

        if data is None and x is not None and y is not None:
            if val_arg is None:
                df_mat = pd.crosstab(pd.Series(y), pd.Series(x))
                decimals = 0 if decimals == 2 else decimals
            else:
                df_tmp = pd.DataFrame({"_x": x, "_y": y, "_z": val_arg})
                df_mat = df_tmp.pivot_table(index="_y", columns="_x", values="_z", aggfunc=agg, observed=False)
        elif x is not None and y is not None and isinstance(data, pd.DataFrame):
            if val_arg is None:
                df_mat = pd.crosstab(data[y], data[x])
                decimals = 0 if decimals == 2 else decimals
            else:
                df_mat = data.pivot_table(index=y, columns=x, values=val_arg, aggfunc=agg, observed=False)
        elif isinstance(data, pd.DataFrame):
            df_mat = data
        elif data is not None:
            df_mat = pd.DataFrame(np.asarray(data, dtype=float))
        else:
            raise ValueError("Informe uma matriz 2D, DataFrame ou arrays `x`, `y` para `heatmap`.")

        arr = df_mat.to_numpy(dtype=float)
        finite = arr[np.isfinite(arr)]
        is_sym = arr.shape[0] == arr.shape[1] and np.allclose(np.nan_to_num(arr), np.nan_to_num(arr.T), atol=1e-6)
        has_neg = bool(np.any(finite < 0)) if finite.size else False
        is_corr = is_sym and finite.size > 0 and float(finite.min()) >= -1.0001 and float(finite.max()) <= 1.0001

        tri = is_sym if triangular is None else triangular
        cm_kind = ("diverging" if (is_sym or has_neg) else "sequential") if cmap is None else cmap

        if cm_kind == "diverging":
            if center is None:
                center = 0.0
            if is_corr:
                vmin = -1.0 if vmin is None else vmin
                vmax = 1.0 if vmax is None else vmax
            elif vmin is None and vmax is None and finite.size:
                max_abs = float(np.max(np.abs(finite - center))) or 1.0
                vmin, vmax = center - max_abs, center + max_abs

        mask = np.triu(np.ones_like(df_mat, dtype=bool), k=1) if tri else None

        if kind == "num" and not c.pt_br:
            d = max(0, min(int(decimals), 6))
            annot_arg: Any = True
            fmt_arg = f".{d}f"
            max_len = max(len(f"{v:.{d}f}") for v in finite) if finite.size else 4
        else:
            fixed_fmt = kind == "num"
            map_fn = getattr(df_mat, "map", None) or df_mat.applymap
            annot_arg = map_fn(lambda v: c._fmt_num(float(v), kind=kind, decimals=decimals, fixed=fixed_fmt))
            fmt_arg = ""
            max_len = max(len(str(v)) for v in annot_arg.to_numpy().ravel()) if annot_arg.size else 4

        hm_size = 9.4 if max_len <= 5 else (8.2 if max_len <= 7 else 6.8)
        use_square = max_len <= 6
        cm_obj = c._cmap(cm_kind)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The set_bad function will be deprecated", module="seaborn")
            sns.heatmap(
                df_mat, mask=mask, annot=annot_arg, fmt=fmt_arg, cmap=cm_obj,
                vmin=vmin, vmax=vmax, center=center, square=use_square,
                linewidths=1.6 if c.preset == "blue" else 3.0,
                linecolor="#FFFFFF" if c.preset == "blue" else bg,
                cbar=False, annot_kws={"size": hm_size, "weight": "bold", "family": c.FONT_LEGEND}, ax=ax,
            )

        if ax.collections:
            mesh = ax.collections[0]
            dark_ink = c.BACK if c.style.get("is_dark", False) else c.TEXT
            n_rows_mat, n_cols_mat = df_mat.shape
            for txt in ax.texts:
                tx, ty = txt.get_position()
                r_idx, c_idx = int(np.floor(ty)), int(np.floor(tx))
                if 0 <= r_idx < n_rows_mat and 0 <= c_idx < n_cols_mat:
                    cell_val = float(arr[r_idx, c_idx])
                    if np.isfinite(cell_val):
                        cell_rgba = cm_obj(mesh.norm(cell_val))
                        txt.set_color(contrast_text_color(cell_rgba[:3], light="#FFFFFF", dark=dark_ink))

        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(axis="both", length=0)
        ax.set_aspect("equal" if use_square else "auto", anchor="W")
        ax.set_xticklabels([str(col_n) for col_n in df_mat.columns], rotation=25, ha="right", color=c.TEXT, fontsize=8.8, fontfamily=c.FONT_AXIS)
        ax.set_yticklabels([str(row_n) for row_n in df_mat.index], rotation=0, color=c.TEXT, fontsize=8.8, fontfamily=c.FONT_AXIS)
        ax.set_xlabel("")
        ax.set_ylabel("")
        return ax

    # ------------------------------------------------------------------
    # 16. DONUT (dict, Series, 1D/2D arrays, DataFrame 1 ou 2 vars)
    # ------------------------------------------------------------------

    def donut(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        *,
        pos: Any = None,
        neg: Any = None,
        center_text: str = "",
        center_sub: str = "",
        kind: str = "pct",
        decimals: int = 1,
        width: float = 0.36,
        agg: str = "sum",
    ) -> Axes:
        """Grafico de rosca com destaque, rotulos diretos e dial tecnico no preset `blue`."""
        c = self._ctx
        bg = c._surface_bg(ax)

        cats, vals = resolve_category_values(data, x=x, y=y, order=order, agg=agg, chart_name="donut")
        vals = np.maximum(vals, 0.0)
        total = float(vals.sum())
        if total <= 0:
            raise ValueError("Os valores para `donut` devem ter soma positiva.")

        cmap = c._palette_map(cats, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
        cols = [cmap[ct] for ct in cats]

        wedges, _ = ax.pie(
            vals, colors=cols, startangle=90, counterclock=False,
            wedgeprops={"width": width, "edgecolor": bg, "linewidth": 2.6}, radius=1.0,
        )

        is_blue = c.preset == "blue"
        for wedge, col in zip(wedges, cols):
            role = c._color_role(col)
            if is_blue:
                wedge.set_alpha(0.32 if role == "main" else (0.22 if role == "second" else 0.11))
                wedge.set_edgecolor(col)
                wedge.set_linewidth(1.5 if role == "main" else 1.0)
                if role == "main":
                    wedge.set_hatch("////")
            else:
                wedge.set_alpha(0.98 if role == "main" else (0.90 if role == "second" else 0.60))

        if is_blue:
            ax.add_patch(Circle((0, 0), 1.06, facecolor="none", edgecolor="#FFFFFF", linestyle="--", linewidth=0.7, alpha=0.45, zorder=2))
            ax.add_patch(Circle((0, 0), 1.0 - width - 0.05, facecolor="none", edgecolor="#FFFFFF", linestyle="-", linewidth=0.65, alpha=0.42, zorder=2))

        for wedge, cat, val, col in zip(wedges, cats, vals, cols):
            pct = (val / total) * 100.0
            if pct < 2.0:
                continue
            ang = 0.5 * (wedge.theta1 + wedge.theta2)
            rad = np.deg2rad(ang)
            x_edge, y_edge = np.cos(rad), np.sin(rad)
            x_lbl, y_lbl = 1.20 * x_edge, 1.20 * y_edge
            ha = "left" if x_edge >= 0 else "right"
            role = c._color_role(col)
            is_hi = role != "base"
            val_str = c._fmt_num(pct if kind == "pct" else val, kind=kind, decimals=decimals)
            ax.annotate(
                f"{cat}\n{val_str}", xy=(0.98 * x_edge, 0.98 * y_edge), xytext=(x_lbl, y_lbl),
                ha=ha, va="center", fontfamily=c.FONT_LEGEND,
                fontsize=9.1 if is_hi else 8.2, fontweight="bold" if is_hi else "normal",
                color=col if is_hi else c.LABEL, alpha=1.0 if is_hi else 0.85,
                arrowprops=dict(arrowstyle="-", color="#FFFFFF" if is_blue else c.LINE, lw=0.95, alpha=0.65 if is_blue else 1.0),
            )

        if center_text:
            ax.text(0, 0.08 if center_sub else 0.0, str(center_text), ha="center", va="center", fontfamily=c.FONT_TITLE, fontsize=16.5, fontweight="bold", color=c.TEXT)
        if center_sub:
            ax.text(0, -0.16, str(center_sub), ha="center", va="center", fontfamily=c.FONT_SUBTITLE, fontsize=8.4, color=c.LABEL)

        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_aspect("equal")
        ax.set_xlim(-1.58, 1.58)
        ax.set_ylim(-1.35, 1.35)
        ax.set_xticks([])
        ax.set_yticks([])
        return ax

    # ------------------------------------------------------------------
    # 17. TREEMAP (dict, Series, 1D/2D arrays, DataFrame 1 ou 2 vars)
    # ------------------------------------------------------------------

    def treemap(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        *,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        pos: Any = None,
        neg: Any = None,
        kind: str = "pct",
        decimals: int = 0,
        rounded: bool | None = None,
        radius: float | None = None,
        pad: float = 0.014,
        agg: str = "sum",
    ) -> Axes:
        """Treemap proporcional squarified com tipografia hierarquica e contraste automatico."""
        c = self._ctx
        cats, vals = resolve_category_values(data, x=x, y=y, order=order, agg=agg, chart_name="treemap")

        pairs = [(ct, float(v)) for ct, v in zip(cats, vals) if np.isfinite(v) and v > 0]
        if not pairs:
            raise ValueError("Os valores para `treemap` devem ser positivos.")
        if order is None:
            pairs.sort(key=lambda t: t[1], reverse=True)

        cats_s = [p[0] for p in pairs]
        vals_s = [p[1] for p in pairs]
        total = float(sum(vals_s))

        cmap = c._palette_map(cats_s, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
        rects = _squarify_layout(vals_s, 0.0, 0.0, 1.0, 1.0)
        use_round = (c.preset != "blue") if rounded is None else bool(rounded)
        r_size = 0.025 if radius is None else min(float(radius) / 360.0, 0.06)

        for (rx, ry, rw, rh), cat, val in zip(rects, cats_s, vals_s):
            px, py = rx + pad * 0.5, ry + pad * 0.5
            pw, ph = max(rw - pad, 0.004), max(rh - pad, 0.004)
            col = cmap[cat]
            role = c._color_role(col)

            if c.preset == "blue":
                patch = FancyBboxPatch((px, py), pw, ph, boxstyle="square,pad=0.0", facecolor=to_rgba(col, 0.28 if role == "main" else (0.18 if role == "second" else 0.09)), edgecolor=col, linewidth=1.5 if role == "main" else 1.0, hatch="////" if role == "main" else None, zorder=3)
                txt_col = "#FFFFFF"
            elif c.preset == "ml":
                r_eff = min(r_size, pw * 0.16, ph * 0.16) if use_round else 0.0
                bs = f"round,pad=0.0,rounding_size={r_eff}" if r_eff > 0 else "square,pad=0.0"
                patch = FancyBboxPatch((px, py), pw, ph, boxstyle=bs, facecolor=to_rgba(col, 0.72 if role != "base" else 0.36), edgecolor=col, linewidth=1.6 if role == "main" else 1.1, zorder=3)
                eff_rgb = tuple(to_rgb(col)[k] * 0.72 + to_rgb(c.BACK)[k] * 0.28 for k in range(3))
                txt_col = contrast_text_color(eff_rgb, light="#F2EFE6", dark="#12151C")
            else:
                r_eff = min(r_size, pw * 0.16, ph * 0.16) if use_round else 0.0
                bs = f"round,pad=0.0,rounding_size={r_eff}" if r_eff > 0 else "square,pad=0.0"
                patch = FancyBboxPatch((px, py), pw, ph, boxstyle=bs, facecolor=col, alpha=0.95 if role != "base" else 0.76, edgecolor="none", zorder=3)
                dark_ink_t = c.BACK if c.style.get("is_dark", False) else c.TEXT
                txt_col = contrast_text_color(col, light="#FFFFFF", dark=dark_ink_t)

            ax.add_patch(patch)

            pct = (val / total) * 100.0
            val_str = c._fmt_num(pct if kind == "pct" else val, kind=kind, decimals=decimals)
            if pw >= 0.14 and ph >= 0.14:
                fs_lbl = 10.2 if (pw > 0.28 and ph > 0.25) else 8.6
                fs_val = 20.0 if (pw > 0.32 and ph > 0.30) else (14.5 if (pw > 0.22 and ph > 0.20) else 10.5)
                ax.text(px + 0.025, py + ph - 0.032, str(cat), ha="left", va="top", fontfamily=c.FONT_SUBTITLE, fontsize=fs_lbl, fontweight="bold", color=txt_col, alpha=0.92, zorder=5)
                ax.text(px + pw - 0.025, py + 0.028, val_str, ha="right", va="bottom", fontfamily=c.FONT_TITLE, fontsize=fs_val, fontweight="bold", color=txt_col, zorder=5)
            elif pw >= 0.08 and ph >= 0.08:
                ax.text(px + pw / 2.0, py + ph / 2.0, f"{cat}\n{val_str}", ha="center", va="center", fontfamily=c.FONT_LEGEND, fontsize=7.6, fontweight="bold", color=txt_col, zorder=5)

        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_xticks([])
        ax.set_yticks([])
        return ax

    # ------------------------------------------------------------------
    # 18. CONTOUR (funcao, matriz 2D, DataFrame KDE 2D ou XYZ 3D, arrays, trajetoria)
    # ------------------------------------------------------------------

    def contour(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        *,
        z: Any = None,
        Z: Any = None,
        func: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        levels: int = 16,
        filled: bool = True,
        lines: bool = True,
        path: Any = None,
        path_color: str | None = None,
        path_arrows: bool = True,
        path_label: str = "",
        cmap: str | None = None,
        colorbar: bool = False,
        xlim: tuple[float, float] = (-3.0, 3.0),
        ylim: tuple[float, float] = (-3.0, 3.0),
        resolution: int = 120,
    ) -> Axes:
        """Contorno 2D (funcao, matriz, densidade 2D KDE ou pontos 3D `(x, y, z)`) com trajetoria opcional."""
        c = self._ctx
        bg = c._surface_bg(ax)

        X, Y, Z_arr, xlabel, ylabel = resolve_surface_grid(
            data=data, x=x, y=y, z=z, Z=Z, func=func,
            xlim=xlim, ylim=ylim, resolution=resolution, chart_name="contour",
        )

        cm_use = c._cmap(cmap or "terrain")
        cf = None
        if filled:
            cf = ax.contourf(X, Y, Z_arr, levels=int(levels), cmap=cm_use, alpha=0.88 if c.preset != "blue" else 0.55, zorder=1)

        if lines:
            if c.preset == "blue":
                line_col, line_al, line_lw = "#FFFFFF", 0.62, 0.75
            elif c.preset == "ml":
                line_col, line_al, line_lw = "#0B0E14", 0.36, 0.65
            else:
                line_col, line_al, line_lw = c.TEXT, 0.28, 0.65
            ax.contour(X, Y, Z_arr, levels=int(levels), colors=line_col, linestyles="solid", linewidths=line_lw, alpha=line_al, zorder=2)

        if path is not None:
            if isinstance(path, tuple) and len(path) == 2 and np.ndim(path[0]) == 1:
                px, py = np.asarray(path[0], dtype=float), np.asarray(path[1], dtype=float)
            else:
                pts = np.asarray(path, dtype=float)
                px, py = pts[:, 0], pts[:, 1]

            default_pcol = "#FC6255" if c.preset == "ml" else ("#FFBE00" if c.preset in ("amil", "amil-dark") else c.MAIN)
            pcol = c._resolve_color(path_color, default_pcol)
            c._draw_glow_line(ax, px, py, color=pcol, linewidth=2.3, alpha=0.98, zorder=6)

            if path_arrows and len(px) >= 2:
                step = max(1, len(px) // 6)
                for k in range(0, len(px) - 1, step):
                    ax.annotate("", xy=(px[k + 1], py[k + 1]), xytext=(px[k], py[k]), arrowprops=dict(arrowstyle="-|>", color=pcol, lw=1.4, mutation_scale=11), zorder=7)

            ax.scatter([px[0]], [py[0]], facecolor=bg, edgecolor=pcol, s=56, linewidths=1.8, zorder=8)
            c._draw_styled_marker(ax, [px[-1]], [py[-1]], color=pcol, size=86, bg=bg, role="main", zorder=9)
            if path_label:
                pill = dict(facecolor=bg, edgecolor="none", pad=1.8, alpha=0.88)
                ax.text(px[-1], py[-1], path_label, transform=ax.transData + c._pt(ax.figure, 9, 8), ha="left", va="bottom", fontfamily=c.FONT_LEGEND, fontsize=8.6, fontweight="bold", color=pcol, bbox=pill, zorder=10)

        if colorbar and cf is not None:
            cbar = ax.figure.colorbar(cf, ax=ax, fraction=0.044, pad=0.03)
            cbar.outline.set_visible(False)
            cbar.ax.tick_params(length=0, labelsize=8.2, colors=c.LABEL)

        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)
        c._style_axis_fonts(ax)
        return ax

    # ------------------------------------------------------------------
    # 19. SURFACE (funcao, matriz 2D, DataFrame KDE 2D ou XYZ 3D, arrays, wireframe shadow, trajetoria 3D)
    # ------------------------------------------------------------------

    def surface(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        *,
        z: Any = None,
        Z: Any = None,
        func: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        elev: float = 34.0,
        azim: float = -48.0,
        cmap: str | None = None,
        wireframe: bool | None = None,
        wireframe_shadow: bool = False,
        path: Any = None,
        path_color: str | None = None,
        xlim: tuple[float, float] = (-3.0, 3.0),
        ylim: tuple[float, float] = (-3.0, 3.0),
        resolution: int = 52,
        shade: bool = True,
    ) -> Axes:
        """Superficie 3D ortografica (funcao, matriz 2D, KDE 2D ou nuvem 3D `(x, y, z)`) em qualquer `ax` 2D."""
        c = self._ctx
        X, Y, Z_arr, _, _ = resolve_surface_grid(
            data=data, x=x, y=y, z=z, Z=Z, func=func,
            xlim=xlim, ylim=ylim, resolution=resolution, chart_name="surface",
        )

        x_lo, x_hi = float(X.min()), float(X.max())
        y_lo, y_hi = float(Y.min()), float(Y.max())
        z_lo, z_hi = float(np.nanmin(Z_arr)), float(np.nanmax(Z_arr))
        x_span, y_span, z_span = (x_hi - x_lo) or 1.0, (y_hi - y_lo) or 1.0, (z_hi - z_lo) or 1.0

        Xn = (X - x_lo) / x_span * 2.0 - 1.0
        Yn = (Y - y_lo) / y_span * 2.0 - 1.0
        Zn = (Z_arr - z_lo) / z_span * 0.88

        el, az = np.deg2rad(float(elev)), np.deg2rad(float(azim))
        cos_a, sin_a = float(np.cos(az)), float(np.sin(az))
        cos_e, sin_e = float(np.cos(el)), float(np.sin(el))

        def _project(px: np.ndarray, py: np.ndarray, pz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xr = px * cos_a - py * sin_a
            yr = px * sin_a + py * cos_a
            return xr, yr * sin_e + pz * cos_e, yr * cos_e - pz * sin_e

        cm_use = c._cmap(cmap or "terrain")
        use_wire = (c.preset == "blue") if wireframe is None else bool(wireframe)
        all_u: list[np.ndarray] = []
        all_v: list[np.ndarray] = []

        if wireframe_shadow:
            us, vs, _ = _project(Xn, Yn, Zn * 0.65 - 0.82)
            all_u.append(us)
            all_v.append(vs)
            stride = max(1, Xn.shape[0] // 22)
            segs_s = [np.column_stack([us[r_i, :], vs[r_i, :]]) for r_i in range(0, Xn.shape[0], stride)]
            segs_s.extend(np.column_stack([us[:, c_i], vs[:, c_i]]) for c_i in range(0, Xn.shape[1], stride))
            w_col = "#FFFFFF" if c.style.get("is_dark", False) else c.LABEL
            ax.add_collection(LineCollection(segs_s, colors=w_col, linewidths=0.45, alpha=0.22, zorder=1))
            mid_r, mid_c = Xn.shape[0] // 2, Xn.shape[1] // 2
            c_slice_1 = "#E056A0" if c.preset == "ml" else c.MAIN
            c_slice_2 = c.MAIN if c.preset == "ml" else c.SECOND
            c._draw_glow_line(ax, us[mid_r, :], vs[mid_r, :], color=c_slice_1, linewidth=1.6, alpha=0.92, zorder=1.6)
            c._draw_glow_line(ax, us[:, mid_c], vs[:, mid_c], color=c_slice_2, linewidth=1.6, alpha=0.92, zorder=1.6)

        U, V, D = _project(Xn, Yn, Zn)
        all_u.append(U)
        all_v.append(V)

        p00 = np.stack([U[:-1, :-1], V[:-1, :-1]], axis=-1)
        p01 = np.stack([U[:-1, 1:], V[:-1, 1:]], axis=-1)
        p11 = np.stack([U[1:, 1:], V[1:, 1:]], axis=-1)
        p10 = np.stack([U[1:, :-1], V[1:, :-1]], axis=-1)
        quads = np.stack([p00, p01, p11, p10], axis=2).reshape(-1, 4, 2)

        d_face = 0.25 * (D[:-1, :-1] + D[:-1, 1:] + D[1:, 1:] + D[1:, :-1]).ravel()
        z_face = 0.25 * (Zn[:-1, :-1] + Zn[:-1, 1:] + Zn[1:, 1:] + Zn[1:, :-1]).ravel()
        order_d = np.argsort(-d_face)

        if shade:
            dz_y, dz_x = np.gradient(Zn)
            nx, ny = -dz_x[:-1, :-1], -dz_y[:-1, :-1]
            nz = np.full_like(nx, 0.14)
            norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
            light = np.array([-0.45, -0.35, 0.82])
            light /= np.linalg.norm(light)
            illum = np.clip((nx * light[0] + ny * light[1] + nz * light[2]) / norm, 0.0, 1.0).ravel()
            shade_mult = 0.52 + 0.60 * illum
        else:
            shade_mult = np.ones_like(z_face)

        norm_z = Normalize(vmin=float(z_face.min()), vmax=float(z_face.max()) or 1.0)
        rgba = cm_use(norm_z(z_face)).copy()
        rgba[:, :3] = np.clip(rgba[:, :3] * shade_mult[:, None], 0.0, 1.0)

        if use_wire:
            if c.preset == "blue":
                br, bg_c, bb = to_rgb(c.BACK)
                face_cols = np.column_stack([np.full(len(order_d), br), np.full(len(order_d), bg_c), np.full(len(order_d), bb), np.full(len(order_d), 0.72)])
                edge_cols = np.column_stack([np.ones(len(order_d)), np.ones(len(order_d)), np.ones(len(order_d)), 0.28 + 0.62 * norm_z(z_face[order_d])])
                pc = PolyCollection(quads[order_d], facecolors=face_cols, edgecolors=edge_cols, linewidths=0.55, antialiaseds=True, zorder=3)
            else:
                rgba[:, 3] = 0.25
                pc = PolyCollection(quads[order_d], facecolors=rgba[order_d], edgecolors=rgba[order_d, :3], linewidths=0.55, antialiaseds=True, zorder=3)
        else:
            pc = PolyCollection(quads[order_d], facecolors=rgba[order_d], edgecolors=rgba[order_d], linewidths=0.22, antialiaseds=True, zorder=3)
        ax.add_collection(pc)

        if path is not None:
            if isinstance(path, tuple) and len(path) == 3:
                px, py, pz = [np.asarray(arr, dtype=float) for arr in path]
            elif isinstance(path, tuple) and len(path) == 2 and np.ndim(path[0]) == 1:
                px, py = np.asarray(path[0], dtype=float), np.asarray(path[1], dtype=float)
                interp = RegularGridInterpolator((Y[:, 0], X[0, :]), Z_arr, bounds_error=False, fill_value=None)
                pz = interp(np.column_stack([py, px]))
            else:
                pts = np.asarray(path, dtype=float)
                px, py = pts[:, 0], pts[:, 1]
                if pts.shape[1] >= 3:
                    pz = pts[:, 2]
                else:
                    interp = RegularGridInterpolator((Y[:, 0], X[0, :]), Z_arr, bounds_error=False, fill_value=None)
                    pz = interp(np.column_stack([py, px]))

            pxn = (px - x_lo) / x_span * 2.0 - 1.0
            pyn = (py - y_lo) / y_span * 2.0 - 1.0
            pzn = (pz - z_lo) / z_span * 0.88 + 0.025
            pu, pv, _ = _project(pxn, pyn, pzn)
            default_pcol = "#FC6255" if c.preset == "ml" else ("#FFBE00" if c.preset in ("amil", "amil-dark") else c.MAIN)
            pcol = c._resolve_color(path_color, default_pcol)
            c._draw_glow_line(ax, pu, pv, color=pcol, linewidth=2.4, alpha=0.98, zorder=6)
            c._draw_styled_marker(ax, [pu[-1]], [pv[-1]], color=pcol, size=72, bg=c._surface_bg(ax), role="main", zorder=7)

        u_cat = np.concatenate([a.ravel() for a in all_u])
        v_cat = np.concatenate([a.ravel() for a in all_v])
        u_pad = (u_cat.max() - u_cat.min()) * 0.06 or 0.1
        v_pad = (v_cat.max() - v_cat.min()) * 0.06 or 0.1
        ax.set_xlim(float(u_cat.min() - u_pad), float(u_cat.max() + u_pad))
        ax.set_ylim(float(v_cat.min() - v_pad), float(v_cat.max() + v_pad))
        ax.set_aspect("equal")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        return ax

    # ------------------------------------------------------------------
    # 20. CARD (Indicador Big Number adaptado ao preset)
    # ------------------------------------------------------------------

    def card(
        self,
        ax: Axes,
        value: Any,
        label: str = "",
        delta: str = "",
        *,
        delta_color: str | None = None,
        subtitle: str = "",
        color: str = "main",
        pos: bool = False,
        neg: bool = False,
        kind: str | None = None,
        decimals: int = 2,
        rounded: bool | None = None,
        radius: float | None = None,
    ) -> Axes:
        """Cria um card de metrica adaptado ao preset (`times`, `blue`, `ml`, `amil`, `amil-dark`); aceita `pos=True`/`neg=True`."""
        c = self._ctx
        ax._ep_is_card_panel = True
        use_round = bool(c.style.get("card_rounded_default", True)) if rounded is None else bool(rounded)
        eff_color = "pos" if pos else ("neg" if neg else color)
        spec = dict(
            value=value,
            label=label,
            delta=delta,
            delta_color=delta_color,
            subtitle=subtitle,
            color=eff_color,
            kind=kind,
            decimals=decimals,
            rounded=use_round,
            radius=c.radius if radius is None else float(radius),
        )
        ax._ep_card_spec = spec
        self._draw_metric_card(ax, **spec)
        return ax
