"""core.py - Coordenador principal `FolioPlots` compondo `figure` (`FigureManager`), `plots` (`Plots`) e `elements` (`Elements`)."""

from __future__ import annotations

from functools import wraps
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from .elements import Elements
from .figure import FigureManager
from .inputs import is_categorical, is_datetime
from .plots import Plots, _RoundedBar
from .theme import (
    DEFAULT_PRESET,
    build_colormaps,
    build_fonts,
    build_palette,
    build_rc_params,
    get_preset_spec,
    normalize_preset,
)

__all__ = ["FolioPlots", "FigureManager", "Plots", "Elements", "_RoundedBar"]


class FolioPlots:
    """Ponto de entrada unico do FolioPlots com composicao limpa em 3 classes especializadas:

    - `fp.figure` (`FigureManager`): configuracoes da instancia, criacao de figura unica (`fp.figure()`),
      boards multi-painel (`fp.figure.board()`), exibicao e exportacao (`save`, `show`, `close`).
    - `fp.plots` (`Plots`): catalogo unificado dos 20 graficos (`bar`, `lineplot`, `area`, `scatterplot`,
      `ridgeline`, `swarmplot`, `dumbbell`, `gantt`, `radar`, `treemap`, `contour`, `surface`, etc.).
    - `fp.elements` (`Elements`): cabecalhos, rodape, grades, eixos, formatacao, legendas e anotacoes.

    Todos os metodos tambem ficam disponiveis como atalhos diretos em `fp` (ex.: `fp.bar(...)`,
    `fp.header(...)`, `fp.board(...)`, `fp.save(...)`), preservando ergonomia maxima.
    """

    def __init__(
        self,
        preset: str = DEFAULT_PRESET,
        *,
        main: str | None = None,
        second: str | None = None,
        base: str | None = None,
        line: str | None = None,
        back: str | None = None,
        card: str | None = None,
        neutral: str | None = None,
        text: str | None = None,
        label: str | None = None,
        pos: str | None = None,
        neg: str | None = None,
        font: str | Sequence[str] | None = None,
        font_title: str | Sequence[str] | None = None,
        font_subtitle: str | Sequence[str] | None = None,
        font_legend: str | Sequence[str] | None = None,
        font_axis: str | Sequence[str] | None = None,
        rounded: bool = False,
        radius: float = 10.0,
        texture: bool = True,
        pt_br: bool = False,
        dpi: int = 300,
        save_dpi: int = 300,
    ) -> None:
        if int(dpi) < 72 or int(save_dpi) < 72:
            raise ValueError("`dpi` e `save_dpi` devem ser maiores ou iguais a 72.")
        if float(radius) < 0:
            raise ValueError("`radius` deve ser maior ou igual a 0.")

        self.preset: str = normalize_preset(preset)
        spec = get_preset_spec(self.preset)
        self.style: dict[str, Any] = dict(spec["style"])

        self.pt_br = bool(pt_br)
        self.dpi = int(dpi)
        self.save_dpi = int(save_dpi)
        self.rounded = bool(rounded)
        self.radius = float(radius)
        self.texture = bool(texture)

        palette, series, self._line_customized = build_palette(
            self.preset,
            main=main,
            second=second,
            base=base,
            line=line,
            back=back,
            card=card,
            neutral=neutral,
            text=text,
            label=label,
            pos=pos,
            neg=neg,
        )
        fonts = build_fonts(
            self.preset,
            font=font,
            font_title=font_title,
            font_subtitle=font_subtitle,
            font_legend=font_legend,
            font_axis=font_axis,
        )

        self.colors: dict[str, str] = dict(palette)
        self.series: list[str] = list(series)
        self.fonts: dict[str, str] = dict(fonts)

        # Atributos principais (nomes canonicos + aliases convenientes)
        self.MAIN = self.colors["main"]
        self.SECOND = self.colors["second"]
        self.BASE = self.colors["base"]
        self.LINE = self.colors["line"]
        self.BACK = self.colors["back"]
        self.CARD = self.colors["card"]
        self.NEUTRAL = self.colors["neutral"]
        self.TEXT = self.colors["text"]
        self.LABEL = self.colors["label"]
        self.POS = self.colors["pos"]
        self.NEG = self.colors["neg"]

        self.BG = self.BACK
        self.GRID = self.LINE
        self.TITLE = self.TEXT

        self.FONT_TITLE = self.fonts["title"]
        self.FONT_SUBTITLE = self.fonts["subtitle"]
        self.FONT_LEGEND = self.fonts["legend"]
        self.FONT_AXIS = self.fonts["axis"]

        self._colormaps = build_colormaps(
            self.colors,
            preset=self.preset,
            custom_main=(main is not None),
            custom_second=(second is not None),
        )
        self._rc_params = build_rc_params(
            self.colors, self.fonts, self.style, dpi=self.dpi, save_dpi=self.save_dpi
        )

        # Composicao limpa em 3 classes especializadas compartilhando o mesmo contexto visual
        self.figure: FigureManager = FigureManager(self)
        self.plots: Plots = Plots(self)
        self.elements: Elements = Elements(self)

        self.apply_theme()

    def __repr__(self) -> str:
        return (
            f"FolioPlots(preset={self.preset!r}, dpi={self.dpi}, "
            f"rounded={self.rounded}, texture={self.texture}, pt_br={self.pt_br})"
        )

    # ------------------------------------------------------------------
    # Primitivas internas compartilhadas por `FigureManager`, `Plots` e `Elements`
    # ------------------------------------------------------------------

    def _resolve_figure(self, target: Figure | Axes) -> Figure:
        return target.figure if isinstance(target, Axes) else target

    def _pt(self, fig: Figure, dx: float = 0.0, dy: float = 0.0) -> mtransforms.ScaledTranslation:
        return mtransforms.ScaledTranslation(dx / 72.0, dy / 72.0, fig.dpi_scale_trans)

    def _inch_trans(self, fig: Figure) -> mtransforms.Transform:
        return (
            mtransforms.Affine2D().scale(1.0 / fig.get_figwidth(), 1.0 / fig.get_figheight())
            + fig.transFigure
        )

    def _surface_bg(self, ax: Axes) -> str:
        return self.CARD if getattr(ax, "_ep_panel_rounded", False) else self.BACK

    def _resolve_color(self, color: str | None, default: str) -> str:
        if color is None:
            return default
        if isinstance(color, str):
            lookup = {
                "main": self.MAIN,
                "second": self.SECOND,
                "base": self.BASE,
                "line": self.LINE,
                "grid": self.LINE,
                "back": self.BACK,
                "bg": self.BACK,
                "card": self.CARD,
                "neutral": self.NEUTRAL,
                "text": self.TEXT,
                "title": self.TEXT,
                "label": self.LABEL,
                "pos": self.POS,
                "positive": self.POS,
                "neg": self.NEG,
                "negative": self.NEG,
            }
            return lookup.get(color.strip().lower(), color)
        return color

    def _default_ref_line_color(self) -> str:
        return self.LABEL

    def _zero_line_color(self) -> tuple[str, float]:
        return (self.LINE, 0.80) if self._line_customized else (self.LABEL, 0.45)

    def _palette_map(
        self,
        items: Sequence[Any],
        main: Any = None,
        second: Any = None,
        auto_cycle: bool = False,
        pos: Any = None,
        neg: Any = None,
        values: Sequence[float] | None = None,
        signed_values: bool = False,
    ) -> dict[Any, str]:
        cats = list(dict.fromkeys(items))
        pos_flag = pos is True
        neg_flag = neg is True
        pos_names = None if isinstance(pos, bool) else pos
        neg_names = None if isinstance(neg, bool) else neg

        has_explicit = any(
            v is not None and v is not False
            for v in (main, second, pos, neg)
        )
        if not has_explicit and auto_cycle:
            ciclo = list(self.series) if self.series else [self.MAIN, self.SECOND, self.BASE, self.LABEL]
            return {k: ciclo[i % len(ciclo)] for i, k in enumerate(cats)}

        scalar_types = (str, int, float, bool, np.number, np.bool_)
        m = {main} if (isinstance(main, scalar_types) and not isinstance(main, bool)) else (set(main) if (main is not None and not isinstance(main, bool)) else set())
        s = {second} if (isinstance(second, scalar_types) and not isinstance(second, bool)) else (set(second) if (second is not None and not isinstance(second, bool)) else set())
        p_set = {pos_names} if isinstance(pos_names, scalar_types) else set(pos_names or [])
        n_set = {neg_names} if isinstance(neg_names, scalar_types) else set(neg_names or [])
        m_str = {str(v) for v in m}
        s_str = {str(v) for v in s}
        p_str = {str(v) for v in p_set}
        n_str = {str(v) for v in n_set}

        val_by_cat: dict[Any, float] = {}
        has_pos_v = False
        has_neg_v = False
        if values is not None and len(values) == len(items):
            for k, v in zip(items, values):
                if k not in val_by_cat:
                    fv = float(v)
                    val_by_cat[k] = fv
                    if np.isfinite(fv):
                        if fv > 0:
                            has_pos_v = True
                        elif fv < 0:
                            has_neg_v = True
        use_sign_split = bool(val_by_cat) and (signed_values or (has_pos_v and has_neg_v) or (pos_flag and neg_flag))

        def _pick(k: Any) -> str:
            if k in m or str(k) in m_str:
                return self.MAIN
            if k in s or str(k) in s_str:
                return self.SECOND
            if k in p_set or str(k) in p_str:
                return self.POS
            if k in n_set or str(k) in n_str:
                return self.NEG
            if pos_flag or neg_flag:
                if use_sign_split and k in val_by_cat:
                    fv = val_by_cat[k]
                    if np.isfinite(fv):
                        if pos_flag and fv > 0:
                            return self.POS
                        if neg_flag and fv < 0:
                            return self.NEG
                    return self.BASE
                if pos_flag and not neg_flag:
                    return self.POS
                if neg_flag and not pos_flag:
                    return self.NEG
            if main is True:
                return self.MAIN
            if second is True:
                return self.SECOND
            return self.BASE

        return {k: _pick(k) for k in cats}

    def _color_role(self, col: str) -> str:
        if col in (self.MAIN, self.POS, self.NEG):
            return "main"
        if col == self.SECOND:
            return "second"
        if col == self.BASE:
            return "base"
        return "other"

    def _cmap(self, kind: str = "diverging"):
        if kind in self._colormaps:
            return self._colormaps[kind]
        return plt.get_cmap(kind)

    def _expand_ylim_top(self, ax: Axes, frac: float = 0.20) -> None:
        ymin, ymax = ax.get_ylim()
        span = (ymax - ymin) or 1.0
        ax.set_ylim(ymin, ymax + span * frac)

    def _expand_xlim_right(self, ax: Axes, frac: float = 0.16) -> None:
        xmin, xmax = ax.get_xlim()
        span = (xmax - xmin) or 1.0
        ax.set_xlim(xmin, xmax + span * frac)

    def _resolve_coord(self, ax: Axes, val: Any, axis: str = "x") -> Any:
        if isinstance(val, (pd.Timestamp, np.datetime64)):
            return float(mdates.date2num(pd.Timestamp(val)))
        if not isinstance(val, str):
            return val
        ticks = ax.get_xticks() if axis == "x" else ax.get_yticks()
        labels = [t.get_text() for t in (ax.get_xticklabels() if axis == "x" else ax.get_yticklabels())]
        for pos, txt in zip(ticks, labels):
            if txt == val:
                return float(pos)
        cat_map = getattr(ax, f"_ep_{axis}_cat_map", None)
        if cat_map and val in cat_map:
            return float(cat_map[val])
        return val

    def _resolve_x_array(self, ax: Axes, raw_x: Any) -> np.ndarray:
        s = pd.Series(raw_x)
        if is_datetime(s):
            return np.asarray(mdates.date2num(s.to_list()), dtype=float)
        arr = list(raw_x)
        if not is_categorical(arr):
            return np.asarray(arr, dtype=float)
        cat_map = getattr(ax, "_ep_x_cat_map", None)
        if cat_map and all(str(v) in cat_map for v in arr):
            return np.asarray([cat_map[str(v)] for v in arr], dtype=float)
        ticks = ax.get_xticks()
        labels = [t.get_text() for t in ax.get_xticklabels()]
        tick_map = {txt: float(pos) for pos, txt in zip(ticks, labels) if txt}
        if tick_map and all(str(v) in tick_map for v in arr):
            return np.asarray([tick_map[str(v)] for v in arr], dtype=float)
        return np.arange(len(arr), dtype=float)

    def _style_axis_fonts(self, ax: Axes) -> None:
        for tick in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            tick.set_fontfamily(self.FONT_AXIS)
            tick.set_fontsize(8.8)
            tick.set_color(self.LABEL)
        ax.xaxis.label.set_fontfamily(self.FONT_AXIS)
        ax.yaxis.label.set_fontfamily(self.FONT_AXIS)
        ax.xaxis.label.set_fontsize(9.2)
        ax.yaxis.label.set_fontsize(9.2)
        ax.xaxis.label.set_color(self.LABEL)
        ax.yaxis.label.set_color(self.LABEL)

    def _style_hue_legend(
        self,
        ax: Axes,
        handles: Sequence[Any] | None = None,
        labels: Sequence[str] | None = None,
        title: str = "",
        loc: str = "upper right",
        ncol: int | None = None,
    ) -> None:
        old = ax.get_legend()
        if handles is None or labels is None:
            handles, labels = ax.get_legend_handles_labels()
        if old is not None:
            old.remove()
        if not handles:
            return
        n_cols = ncol if ncol is not None else min(len(handles), 5)
        bg_face = self._surface_bg(ax)
        leg = ax.legend(
            handles,
            labels,
            title=title or None,
            loc=loc,
            ncol=n_cols,
            prop={"family": self.FONT_LEGEND, "size": 8.5},
            title_fontproperties={"family": self.FONT_LEGEND, "size": 8.5, "weight": "bold"},
            handlelength=1.25,
            handletextpad=0.5,
            columnspacing=1.2,
            frameon=True,
            facecolor=bg_face,
            edgecolor="none",
            framealpha=0.92,
        )
        for txt in leg.get_texts():
            txt.set_color(self.LABEL)
        if leg.get_title():
            leg.get_title().set_color(self.TEXT)
        for h in getattr(leg, "legend_handles", getattr(leg, "legendHandles", [])):
            if hasattr(h, "set_edgecolor"):
                try:
                    h.set_edgecolor("none")
                except Exception:
                    pass

    def _sort_hue_legend(self, ax: Axes, cmap: Mapping[Any, str], title: str = "") -> None:
        handles, labels = ax.get_legend_handles_labels()
        if not handles:
            return
        cmap_str = {str(k): v for k, v in cmap.items()}
        pares = sorted(
            zip(handles, labels),
            key=lambda t: (
                0 if cmap_str.get(str(t[1])) in (self.MAIN, self.POS, self.NEG) else (1 if cmap_str.get(str(t[1])) == self.SECOND else 2)
            ),
        )
        self._style_hue_legend(
            ax, handles=[p[0] for p in pares], labels=[p[1] for p in pares], title=title
        )

    def _scatter_univariate_hue(
        self,
        ax: Axes,
        vals: Any,
        hue_vals: Any,
        orient_h: bool,
        main: Any = None,
        second: Any = None,
        spread: float = 0.14,
        pos: Any = None,
        neg: Any = None,
    ) -> None:
        df_pts = pd.DataFrame({"val": pd.Series(vals).values, "hue": pd.Series(hue_vals).values}).dropna()
        hues = list(dict.fromkeys(df_pts["hue"]))
        cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True, pos=pos, neg=neg)
        ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] in (self.MAIN, self.POS, self.NEG) else (1 if cmap[h] == self.SECOND else 0))

        rng = np.random.default_rng(42)
        df_pts["jit"] = rng.uniform(-spread, spread, size=len(df_pts))
        bg = self._surface_bg(ax)

        handles, labels = [], []
        for i, h in enumerate(ordem_plot):
            sub = df_pts[df_pts["hue"] == h]
            col = cmap[h]
            role = self._color_role(col)
            xs = sub["val"] if orient_h else sub["jit"]
            ys = sub["jit"] if orient_h else sub["val"]
            sc = ax.scatter(
                xs, ys, color=col,
                s=34 if role == "main" else (26 if role == "second" else 15),
                alpha=0.90 if role == "main" else (0.78 if role == "second" else 0.30),
                edgecolors=bg, linewidths=0.85 if role != "base" else 0.4,
                label=str(h), zorder=6 + i,
            )
            handles.append(sc)
            labels.append(str(h))

        cmap_str = {str(k): v for k, v in cmap.items()}
        pares = sorted(
            zip(handles, labels),
            key=lambda t: (
                0 if cmap_str.get(str(t[1])) in (self.MAIN, self.POS, self.NEG) else (1 if cmap_str.get(str(t[1])) == self.SECOND else 2)
            ),
        )
        self._style_hue_legend(ax, handles=[p[0] for p in pares], labels=[p[1] for p in pares])

    def _draw_glow_line(
        self,
        ax: Axes,
        x: Any,
        y: Any,
        *,
        color: str,
        linewidth: float = 2.4,
        alpha: float = 0.96,
        zorder: float = 4.0,
        linestyle: str = "-",
        glow: bool | None = None,
        label: str | None = None,
    ) -> Line2D:
        use_glow = bool(self.style.get("line_glow", False)) if glow is None else bool(glow)
        if use_glow and alpha >= 0.72:
            ax.plot(x, y, color=color, linewidth=linewidth * 3.1, alpha=0.07 * alpha, linestyle=linestyle, solid_capstyle="round", zorder=max(0.5, zorder - 0.35))
            ax.plot(x, y, color=color, linewidth=linewidth * 1.9, alpha=0.16 * alpha, linestyle=linestyle, solid_capstyle="round", zorder=max(0.6, zorder - 0.2))
        return ax.plot(x, y, color=color, linewidth=linewidth, alpha=alpha, linestyle=linestyle, solid_capstyle="round", label=label, zorder=zorder)[0]

    def _draw_styled_marker(
        self,
        ax: Axes,
        x: Any,
        y: Any,
        *,
        color: str,
        size: float = 52.0,
        bg: str | None = None,
        role: str = "main",
        zorder: float = 6.0,
        alpha: float = 1.0,
    ) -> None:
        surf = bg if bg is not None else self._surface_bg(ax)
        m_style = self.style.get("line_marker_style", "dot")
        xs, ys = np.atleast_1d(x), np.atleast_1d(y)
        if m_style == "hollow":
            ax.scatter(xs, ys, facecolor=surf, edgecolor=color, s=size * 1.05, linewidths=1.8 if role != "base" else 1.2, alpha=alpha, zorder=zorder)
        elif m_style == "glow":
            if role != "base":
                ax.scatter(xs, ys, color=color, s=size * 3.0, alpha=0.16 * alpha, edgecolors="none", zorder=zorder - 0.25)
            ax.scatter(xs, ys, color=color, s=size, alpha=alpha, edgecolors=surf, linewidths=1.2, zorder=zorder)
        else:
            ax.scatter(xs, ys, color=color, s=size, alpha=alpha, edgecolors=surf, linewidths=1.35, zorder=zorder)

    def _fill_gradient_area(
        self,
        ax: Axes,
        xs: np.ndarray,
        ys_top: np.ndarray,
        y_base: float | np.ndarray,
        *,
        color: str,
        max_alpha: float = 0.28,
        min_alpha: float = 0.02,
        zorder: float = 2.0,
    ) -> None:
        xs_arr = np.asarray(xs, dtype=float)
        yt_arr = np.asarray(ys_top, dtype=float)
        yb_arr = np.broadcast_to(np.asarray(y_base, dtype=float), xs_arr.shape).copy()
        if len(xs_arr) < 2:
            return
        y_min = float(min(np.nanmin(yt_arr), np.nanmin(yb_arr)))
        y_max = float(max(np.nanmax(yt_arr), np.nanmax(yb_arr)))
        x_min, x_max = float(np.nanmin(xs_arr)), float(np.nanmax(xs_arr))
        if y_max <= y_min or x_max <= x_min:
            return

        r, g, b = to_rgb(color)
        grad = np.zeros((128, 2, 4), dtype=float)
        grad[:, :, 0], grad[:, :, 1], grad[:, :, 2] = r, g, b
        grad[:, :, 3] = np.linspace(min_alpha, max_alpha, 128)[:, None]

        poly = Polygon(
            np.column_stack([np.concatenate([xs_arr, xs_arr[::-1]]), np.concatenate([yt_arr, yb_arr[::-1]])]),
            closed=True, facecolor="none", edgecolor="none",
        )
        ax.add_patch(poly)
        im = ax.imshow(grad, aspect="auto", extent=(x_min, x_max, y_min, y_max), origin="lower", interpolation="bicubic", zorder=zorder)
        im.sticky_edges.x[:] = []
        im.sticky_edges.y[:] = []
        im.set_clip_path(poly)

    def _fmt_num(self, val: float, kind: str = "num", decimals: int = 2, fixed: bool = False) -> str:
        if not np.isfinite(val):
            return ""
        kind_norm = str(kind).strip().lower()
        if kind_norm == "currency":
            kind_norm = "moeda"
        elif kind_norm == "compact":
            kind_norm = "compacto"

        d = max(0, min(int(decimals), 6))
        s = f"{abs(val):,.{d}f}"
        if not fixed and d > 0 and "." in s:
            s = s.rstrip("0").rstrip(".")
        if self.pt_br:
            s = s.replace(",", "_").replace(".", ",").replace("_", ".")
        neg = "-" if val < 0 else ""
        if kind_norm == "pct":
            return f"{neg}{s}%"
        if kind_norm == "pct_prop":
            return self._fmt_num(val * 100.0, kind="pct", decimals=d, fixed=fixed)
        if kind_norm == "moeda":
            return f"{neg}R$ {s}"
        if kind_norm == "compacto":
            if abs(val) >= 1e9:
                return f"{self._fmt_num(val / 1e9, 'num', d, fixed)}B"
            if abs(val) >= 1e6:
                return f"{self._fmt_num(val / 1e6, 'num', d, fixed)}M"
            if abs(val) >= 1e3:
                return f"{self._fmt_num(val / 1e3, 'num', d, fixed)}k"
        return f"{neg}{s}"

    def _remove_artists(self, artists: Sequence[Any]) -> None:
        for artist in artists:
            try:
                artist.remove()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Atalhos ergonomicos diretos (preservam assinatura e docstring originais via @wraps)
    # ------------------------------------------------------------------

    @wraps(FigureManager.apply_theme)
    def apply_theme(self) -> FolioPlots:
        return self.figure.apply_theme()

    @wraps(FigureManager.board)
    def board(self, *args: Any, **kwargs: Any) -> tuple[Figure, Axes | np.ndarray | dict[str, Axes]]:
        return self.figure.board(*args, **kwargs)

    @wraps(FigureManager.show)
    def show(self, fig: Figure | Axes | None = None) -> None:
        return self.figure.show(fig)

    @wraps(FigureManager.save)
    def save(self, fig: Figure | Axes, path: str | Path, *, dpi: int | None = None, transparent: bool = False, close: bool = False) -> Path:
        return self.figure.save(fig, path, dpi=dpi, transparent=transparent, close=close)

    @wraps(FigureManager.close)
    def close(self, fig: Figure | Axes | str | None = None) -> None:
        return self.figure.close(fig)

    # Elementos (`fp.elements.*`)
    @wraps(Elements.board_header)
    def board_header(self, *args: Any, **kwargs: Any) -> None:
        return self.elements.board_header(*args, **kwargs)

    @wraps(Elements.header)
    def header(self, *args: Any, **kwargs: Any) -> Axes:
        return self.elements.header(*args, **kwargs)

    @wraps(Elements.footer)
    def footer(self, *args: Any, **kwargs: Any) -> None:
        return self.elements.footer(*args, **kwargs)

    @wraps(Elements.grid)
    def grid(self, *args: Any, **kwargs: Any) -> Axes:
        return self.elements.grid(*args, **kwargs)

    @wraps(Elements.format)
    def format(self, *args: Any, **kwargs: Any) -> Axes | str:
        return self.elements.format(*args, **kwargs)

    @wraps(Elements.labels)
    def labels(self, *args: Any, **kwargs: Any) -> Axes:
        return self.elements.labels(*args, **kwargs)

    @wraps(Elements.limits)
    def limits(self, *args: Any, **kwargs: Any) -> Axes:
        return self.elements.limits(*args, **kwargs)

    @wraps(Elements.ticks)
    def ticks(self, *args: Any, **kwargs: Any) -> Axes:
        return self.elements.ticks(*args, **kwargs)

    @wraps(Elements.scale)
    def scale(self, *args: Any, **kwargs: Any) -> Axes:
        return self.elements.scale(*args, **kwargs)

    @wraps(Elements.invert)
    def invert(self, *args: Any, **kwargs: Any) -> Axes:
        return self.elements.invert(*args, **kwargs)

    @wraps(Elements.legend)
    def legend(self, *args: Any, **kwargs: Any) -> Axes:
        return self.elements.legend(*args, **kwargs)

    @wraps(Elements.line)
    def line(self, *args: Any, **kwargs: Any) -> Axes:
        return self.elements.line(*args, **kwargs)

    @wraps(Elements.emphasis)
    def emphasis(self, *args: Any, **kwargs: Any) -> Axes:
        return self.elements.emphasis(*args, **kwargs)

    @wraps(Elements.interval)
    def interval(self, *args: Any, **kwargs: Any) -> Axes | tuple[Axes, dict[str, np.ndarray]]:
        return self.elements.interval(*args, **kwargs)

    # Graficos (`fp.plots.*`)
    @wraps(Plots.bar)
    def bar(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.bar(*args, **kwargs)

    @wraps(Plots.lollipop)
    def lollipop(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.lollipop(*args, **kwargs)

    @wraps(Plots.hist)
    def hist(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.hist(*args, **kwargs)

    @wraps(Plots.kdeplot)
    def kdeplot(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.kdeplot(*args, **kwargs)

    @wraps(Plots.boxplot)
    def boxplot(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.boxplot(*args, **kwargs)

    @wraps(Plots.violinplot)
    def violinplot(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.violinplot(*args, **kwargs)

    @wraps(Plots.scatterplot)
    def scatterplot(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.scatterplot(*args, **kwargs)

    @wraps(Plots.lineplot)
    def lineplot(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.lineplot(*args, **kwargs)

    @wraps(Plots.area)
    def area(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.area(*args, **kwargs)

    @wraps(Plots.ridgeline)
    def ridgeline(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.ridgeline(*args, **kwargs)

    @wraps(Plots.swarmplot)
    def swarmplot(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.swarmplot(*args, **kwargs)

    @wraps(Plots.dumbbell)
    def dumbbell(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.dumbbell(*args, **kwargs)

    @wraps(Plots.gantt)
    def gantt(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.gantt(*args, **kwargs)

    @wraps(Plots.radar)
    def radar(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.radar(*args, **kwargs)

    @wraps(Plots.heatmap)
    def heatmap(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.heatmap(*args, **kwargs)

    @wraps(Plots.donut)
    def donut(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.donut(*args, **kwargs)

    @wraps(Plots.treemap)
    def treemap(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.treemap(*args, **kwargs)

    @wraps(Plots.contour)
    def contour(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.contour(*args, **kwargs)

    @wraps(Plots.surface)
    def surface(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.surface(*args, **kwargs)

    @wraps(Plots.card)
    def card(self, *args: Any, **kwargs: Any) -> Axes:
        return self.plots.card(*args, **kwargs)
