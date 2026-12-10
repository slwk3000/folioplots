"""core.py - Classe principal FolioPlots com hierarquia visual editorial, cards e bordas arredondadas."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter
from scipy.interpolate import PchipInterpolator

from .layout import create_board, create_single_figure, normalize_orient
from .theme import (
    build_colormaps,
    build_fonts,
    build_palette,
    build_rc_params,
    relative_luminance,
)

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
        self._set_gc_clip(gc)

        fc = self.get_facecolor() if self.get_fill() else None
        rgb_face = fc if (fc is not None and fc[3] > 0) else None
        renderer.draw_path(gc, path, mtransforms.IdentityTransform(), rgb_face)
        gc.restore()
        renderer.close_group("patch")


class FolioPlots:
    """Biblioteca editorial em alta resolucao para criacao rapida de graficos e boards.

    Vem pre-configurada com paleta editorial, tipografia, espacamento amplo e hierarquia
    visual de UI/UX (titulo -> destaque -> comparacao -> contexto -> grade/eixos -> rodape).
    Qualquer cor ou fonte pode ser alterada opcionalmente na instanciacao da classe.

    Padrao consistente de retorno:
    - Criacao: `figure` -> `(fig, ax)`; `board` -> `(fig, axes)`
    - Nivel de figura (aceitam `fig` ou `ax`): `board_header`, `footer`, `show`, `close` -> `None`; `save` -> `Path`
    - Nivel de eixo: todos os graficos, cards, anotacoes e formatacoes -> `ax`
    """

    def __init__(
        self,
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
        font: str | Sequence[str] | None = None,
        font_title: str | Sequence[str] | None = None,
        font_subtitle: str | Sequence[str] | None = None,
        font_legend: str | Sequence[str] | None = None,
        font_axis: str | Sequence[str] | None = None,
        rounded: bool = False,
        radius: float = 10.0,
        pt_br: bool = False,
        dpi: int = 300,
        save_dpi: int = 300,
    ) -> None:
        if int(dpi) < 72 or int(save_dpi) < 72:
            raise ValueError("`dpi` e `save_dpi` devem ser maiores ou iguais a 72.")
        if float(radius) < 0:
            raise ValueError("`radius` deve ser maior ou igual a 0.")

        self.pt_br = bool(pt_br)
        self.dpi = int(dpi)
        self.save_dpi = int(save_dpi)
        self.rounded = bool(rounded)
        self.radius = float(radius)

        palette, self._line_customized = build_palette(
            main=main,
            second=second,
            base=base,
            line=line,
            back=back,
            card=card,
            neutral=neutral,
            text=text,
            label=label,
        )
        fonts = build_fonts(
            font=font,
            font_title=font_title,
            font_subtitle=font_subtitle,
            font_legend=font_legend,
            font_axis=font_axis,
        )

        self.colors: dict[str, str] = dict(palette)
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

        self.BG = self.BACK
        self.GRID = self.LINE
        self.TITLE = self.TEXT

        self.FONT_TITLE = self.fonts["title"]
        self.FONT_SUBTITLE = self.fonts["subtitle"]
        self.FONT_LEGEND = self.fonts["legend"]
        self.FONT_AXIS = self.fonts["axis"]

        self._colormaps = build_colormaps(self.colors)
        self._rc_params = build_rc_params(self.colors, self.fonts, dpi=self.dpi, save_dpi=self.save_dpi)
        self.apply_theme()

    def apply_theme(self) -> FolioPlots:
        """Aplica os parametros visuais desta instancia ao matplotlib global."""
        plt.rcParams.update(self._rc_params)
        return self

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------

    def _pt(self, fig: Figure, dx: float = 0.0, dy: float = 0.0) -> mtransforms.ScaledTranslation:
        return mtransforms.ScaledTranslation(dx / 72.0, dy / 72.0, fig.dpi_scale_trans)

    def _inch_trans(self, fig: Figure) -> mtransforms.Transform:
        """Coordenadas em polegadas fisicas (1:1 circulares) ancoradas a `fig.transFigure`."""
        return (
            mtransforms.Affine2D().scale(1.0 / fig.get_figwidth(), 1.0 / fig.get_figheight())
            + fig.transFigure
        )

    def _surface_bg(self, ax: Axes) -> str:
        """Retorna a cor de superficie efetiva atras do eixo (CARD em paineis arredondados, BACK no padrao)."""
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
            }
            return lookup.get(color.strip().lower(), color)
        return color

    def _default_ref_line_color(self) -> str:
        return self.LABEL

    def _zero_line_color(self) -> tuple[str, float]:
        return (self.LINE, 0.80) if self._line_customized else (self.LABEL, 0.45)

    def _is_datetime(self, series: Any) -> bool:
        s = pd.Series(series)
        return bool(pd.api.types.is_datetime64_any_dtype(s))

    def _is_cat(self, series: Any) -> bool:
        s = pd.Series(series)
        return bool(
            pd.api.types.is_bool_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(s)
            or pd.api.types.is_string_dtype(s)
            or pd.api.types.is_datetime64_any_dtype(s)
        )

    def _palette_map(
        self,
        items: Sequence[Any],
        main: Any = None,
        second: Any = None,
        auto_cycle: bool = False,
    ) -> dict[Any, str]:
        cats = list(dict.fromkeys(items))
        if main is None and second is None and auto_cycle:
            ciclo = [self.MAIN, self.SECOND, self.BASE, self.LABEL]
            return {k: ciclo[i] if i < len(ciclo) else self.BASE for i, k in enumerate(cats)}
        scalar_types = (str, int, float, bool, np.number, np.bool_)
        m = {main} if isinstance(main, scalar_types) else set(main or [])
        s = {second} if isinstance(second, scalar_types) else set(second or [])
        m_str = {str(v) for v in m}
        s_str = {str(v) for v in s}

        def _pick(k: Any) -> str:
            if k in m or str(k) in m_str:
                return self.MAIN
            if k in s or str(k) in s_str:
                return self.SECOND
            return self.BASE

        return {k: _pick(k) for k in cats}

    def _color_role(self, col: str) -> str:
        if col == self.MAIN:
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
        """Converte rotulos de texto ou datas para a coordenada numerica do eixo."""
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
        """Converte vetor de X (numerico, datetime ou categorico) para coordenadas numericas."""
        s = pd.Series(raw_x)
        if self._is_datetime(s):
            return np.asarray(mdates.date2num(s.to_list()), dtype=float)
        arr = list(raw_x)
        if not self._is_cat(arr):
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

    def _convert_bars_to_rounded(
        self,
        ax: Axes,
        start_idx: int,
        *,
        orient: str = "v",
        radius_pt: float = 5.0,
        stacked: bool = False,
    ) -> None:
        """Substitui barras retangulares recem-criadas por `_RoundedBar` com cantos circulares."""
        new_rects = [p for p in ax.patches[start_idx:] if isinstance(p, Rectangle) and not isinstance(p, _RoundedBar)]
        if not new_rects:
            return

        outer_ids: set[int] = set()
        if stacked:
            # Em barras empilhadas, arredonda apenas o segmento mais externo de cada coluna/linha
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
                zorder=rect.get_zorder(),
                label=rect.get_label(),
            )
            rect.remove()
            ax.add_patch(rb)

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
                0 if cmap_str.get(str(t[1])) == self.MAIN else (1 if cmap_str.get(str(t[1])) == self.SECOND else 2)
            ),
        )
        self._style_hue_legend(
            ax,
            handles=[p[0] for p in pares],
            labels=[p[1] for p in pares],
            title=title,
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
    ) -> None:
        df_pts = pd.DataFrame({"val": pd.Series(vals).values, "hue": pd.Series(hue_vals).values}).dropna()
        hues = list(dict.fromkeys(df_pts["hue"]))
        cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
        ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 0))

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
                xs,
                ys,
                color=col,
                s=34 if role == "main" else (26 if role == "second" else 15),
                alpha=0.90 if role == "main" else (0.78 if role == "second" else 0.30),
                edgecolors=bg,
                linewidths=0.85 if role != "base" else 0.4,
                label=str(h),
                zorder=6 + i,
            )
            handles.append(sc)
            labels.append(str(h))

        cmap_str = {str(k): v for k, v in cmap.items()}
        pares = sorted(
            zip(handles, labels),
            key=lambda t: (
                0 if cmap_str.get(str(t[1])) == self.MAIN else (1 if cmap_str.get(str(t[1])) == self.SECOND else 2)
            ),
        )
        self._style_hue_legend(ax, handles=[p[0] for p in pares], labels=[p[1] for p in pares])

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

    def _refresh_board_chrome(self, fig: Figure) -> None:
        """Reposiciona cabecalhos, cards arredondados de painel, cabecalho geral e rodape."""
        for ax in fig.axes:
            h_spec = getattr(ax, "_ep_header_spec", None)
            if h_spec is not None:
                self._draw_axis_header(ax, **h_spec)
            c_spec = getattr(ax, "_ep_card_spec", None)
            if c_spec is not None:
                self._draw_metric_card(ax, **c_spec)

        if getattr(fig, "_ep_panel_cards", False):
            self._draw_panel_cards(fig)

        bh_spec = getattr(fig, "_ep_board_header_spec", None)
        if bh_spec is not None:
            self._draw_board_header(fig, **bh_spec)
        ft_spec = getattr(fig, "_ep_footer_spec", None)
        if ft_spec is not None:
            self._draw_footer(fig, **ft_spec)

    def _draw_panel_cards(self, fig: Figure) -> None:
        """Envolve cada painel grafico em um card moderno com cantos circularmente arredondados."""
        old = getattr(fig, "_ep_panel_card_artists", [])
        self._remove_artists(old)
        fig._ep_panel_card_artists = []

        plot_axes = [
            ax
            for ax in fig.axes
            if ax.get_visible()
            and getattr(ax, "_ep_panel_rounded", False)
            and not getattr(ax, "_ep_is_card_panel", False)
        ]
        if not plot_axes:
            return

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        dpi = fig.dpi
        pad_x = 18.0 * (dpi / 72.0)
        pad_top = 16.0 * (dpi / 72.0)
        pad_bot = 18.0 * (dpi / 72.0)

        raw_boxes: dict[Axes, list[float]] = {}
        for ax in plot_axes:
            tb = ax.get_tightbbox(renderer)
            ab = ax.get_window_extent(renderer)
            # Garante largura simetrica pelo slot completo do GridSpec (mesmo em donut/heatmap com aspect='equal')
            slot_x0, slot_x1 = ab.x0, ab.x1
            if hasattr(ax, "get_subplotspec") and ax.get_subplotspec() is not None:
                s_pos = ax.get_subplotspec().get_position(fig)
                s_p0 = fig.transFigure.transform((s_pos.x0, s_pos.y0))
                s_p1 = fig.transFigure.transform((s_pos.x1, s_pos.y1))
                slot_x0, slot_x1 = float(s_p0[0]), float(s_p1[0])
            x0 = min(tb.x0, ab.x0, slot_x0)
            x1 = max(tb.x1, ab.x1, slot_x1)
            y0 = min(tb.y0, ab.y0)
            y1 = max(tb.y1, ab.y1)
            for txt in getattr(ax, "_ep_header_texts", []):
                hb = txt.get_window_extent(renderer)
                x0 = min(x0, hb.x0)
                x1 = max(x1, hb.x1)
                y1 = max(y1, hb.y1)
            raw_boxes[ax] = [x0 - pad_x, y0 - pad_bot, x1 + pad_x, y1 + pad_top]

        # Alinha altura (y0 e y1) de cards na mesma linha horizontal para simetria de grid UI
        rows: list[list[Axes]] = []
        for ax in plot_axes:
            pos = ax.get_subplotspec().get_position(fig) if (hasattr(ax, "get_subplotspec") and ax.get_subplotspec() is not None) else ax.get_position()
            placed = False
            for grp in rows:
                p0 = grp[0].get_subplotspec().get_position(fig) if (hasattr(grp[0], "get_subplotspec") and grp[0].get_subplotspec() is not None) else grp[0].get_position()
                if abs(pos.y0 - p0.y0) < 0.015 and abs(pos.y1 - p0.y1) < 0.015:
                    grp.append(ax)
                    placed = True
                    break
            if not placed:
                rows.append([ax])

        min_gutter = 16.0 * (dpi / 72.0)
        for grp in rows:
            grp.sort(key=lambda a: a.get_position().x0)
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

        artists: list[Any] = []
        radius_pt = float(getattr(fig, "_ep_panel_radius", self.radius))
        radius_in = radius_pt / 72.0
        inch_trans = self._inch_trans(fig)
        for ax in plot_axes:
            x0_px, y0_px, x1_px, y1_px = raw_boxes[ax]
            x0_in = x0_px / dpi
            y0_in = y0_px / dpi
            w_in = max((x1_px - x0_px) / dpi, 0.2)
            h_in = max((y1_px - y0_px) / dpi, 0.2)
            r_eff = min(radius_in, w_in * 0.22, h_in * 0.22)
            patch = FancyBboxPatch(
                (x0_in, y0_in),
                w_in,
                h_in,
                boxstyle=f"round,pad=0.0,rounding_size={r_eff}",
                transform=inch_trans,
                facecolor=self.CARD,
                edgecolor=self.LINE,
                linewidth=1.0,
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
    ) -> None:
        fig = ax.figure
        old = getattr(ax, "_ep_header_texts", [])
        self._remove_artists(old)
        ax._ep_header_texts = []

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_box = ax.get_window_extent(renderer)
        ax_pos = ax.get_position()

        # Alinha cabecalhos na mesma coluna vertical pela borda esquerda real compartilhada
        same_col_axes = [
            other
            for other in fig.axes
            if other.get_visible()
            and not getattr(other, "_ep_is_card_panel", False)
            and abs(other.get_position().x0 - ax_pos.x0) < 0.015
        ]
        x0_candidates = [other.get_tightbbox(renderer).x0 for other in (same_col_axes or [ax])]
        if getattr(ax, "_ep_panel_rounded", False) and hasattr(ax, "get_subplotspec") and ax.get_subplotspec() is not None:
            s_pos = ax.get_subplotspec().get_position(fig)
            slot_x0 = float(fig.transFigure.transform((s_pos.x0, s_pos.y0))[0])
            x0_candidates.append(slot_x0)
        x0_px = min(x0_candidates)

        fig_w_px = fig.get_window_extent(renderer).width or 1.0
        x_fig, y_fig = fig.transFigure.inverted().transform((x0_px, ax_box.y1))

        if titlesize is None:
            rel_w = ax_box.width / fig_w_px
            tsize = 13.0 if rel_w < 0.42 else (13.8 if rel_w < 0.62 else 15.8)
        else:
            tsize = float(titlesize)

        y_tit = pad + (17.5 if subtitle else 2.0)
        created: list[Any] = []

        if kicker:
            created.append(
                fig.text(
                    x_fig,
                    y_fig,
                    kicker.upper(),
                    transform=fig.transFigure + self._pt(fig, 0, y_tit + tsize * 1.42),
                    fontfamily=self.FONT_SUBTITLE,
                    fontsize=7.9 if tsize < 14.5 else 8.2,
                    fontweight="bold",
                    color=self.MAIN,
                    va="bottom",
                    ha="left",
                    parse_math=False,
                )
            )
        created.append(
            fig.text(
                x_fig,
                y_fig,
                title,
                transform=fig.transFigure + self._pt(fig, 0, y_tit),
                fontfamily=self.FONT_TITLE,
                fontsize=tsize,
                fontweight="bold",
                color=self.TEXT,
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
                    transform=fig.transFigure + self._pt(fig, 0, pad),
                    fontfamily=self.FONT_SUBTITLE,
                    fontsize=9.0 if tsize < 14.5 else 9.6,
                    color=self.LABEL,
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
    ) -> None:
        old = getattr(fig, "_ep_board_header_artists", [])
        self._remove_artists(old)
        fig._ep_board_header_artists = []

        if not (title or subtitle or kicker):
            return

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        vis_axes = [ax for ax in fig.axes if ax.get_visible()]
        if not vis_axes:
            return

        tight_boxes = [ax.get_tightbbox(renderer) for ax in vis_axes]
        ax_boxes = [ax.get_window_extent(renderer) for ax in vis_axes]
        header_boxes = [
            t.get_window_extent(renderer)
            for ax in vis_axes
            for t in getattr(ax, "_ep_header_texts", [])
        ]
        card_boxes = list(getattr(fig, "_ep_panel_card_boxes_px", {}).values())

        x0_candidates = [b.x0 for b in tight_boxes] + [cb[0] for cb in card_boxes]
        x1_candidates = [b.x1 for b in ax_boxes] + [cb[2] for cb in card_boxes]
        y1_candidates = [b.y1 for b in ax_boxes] + [b.y1 for b in header_boxes] + [cb[3] for cb in card_boxes]

        x0_px = min(x0_candidates)
        x1_px = max(x1_candidates)
        y_top_px = max(y1_candidates)

        x0_fig, y_fig = fig.transFigure.inverted().transform((x0_px, y_top_px))
        x1_fig, _ = fig.transFigure.inverted().transform((x1_px, y_top_px))

        artists: list[Any] = []
        base_pt = pad

        if divider:
            rule = Line2D(
                [x0_fig, x1_fig],
                [y_fig, y_fig],
                transform=fig.transFigure + self._pt(fig, 0, base_pt),
                color=self.LINE,
                linewidth=1.1,
                clip_on=False,
            )
            accent_w = min(0.085, max(0.035, (x1_fig - x0_fig) * 0.08))
            accent = Line2D(
                [x0_fig, x0_fig + accent_w],
                [y_fig, y_fig],
                transform=fig.transFigure + self._pt(fig, 0, base_pt),
                color=self.MAIN,
                linewidth=3.0,
                solid_capstyle="butt",
                clip_on=False,
            )
            fig.add_artist(rule)
            fig.add_artist(accent)
            artists.extend([rule, accent])
            base_pt += 12.0

        y_tit = base_pt + (19.0 if subtitle else 2.0)

        if subtitle:
            t_sub = fig.text(
                x0_fig,
                y_fig,
                subtitle,
                transform=fig.transFigure + self._pt(fig, 0, base_pt),
                fontfamily=self.FONT_SUBTITLE,
                fontsize=10.4,
                color=self.LABEL,
                va="bottom",
                ha="left",
                parse_math=False,
            )
            artists.append(t_sub)

        if title:
            t_tit = fig.text(
                x0_fig,
                y_fig,
                title,
                transform=fig.transFigure + self._pt(fig, 0, y_tit),
                fontfamily=self.FONT_TITLE,
                fontsize=float(titlesize),
                fontweight="bold",
                color=self.TEXT,
                va="bottom",
                ha="left",
                parse_math=False,
            )
            artists.append(t_tit)

        if kicker:
            y_kick = y_tit + float(titlesize) * 1.38 if title else base_pt + 16.0
            t_kick = fig.text(
                x0_fig,
                y_fig,
                kicker.upper(),
                transform=fig.transFigure + self._pt(fig, 0, y_kick),
                fontfamily=self.FONT_SUBTITLE,
                fontsize=8.6,
                fontweight="bold",
                color=self.MAIN,
                va="bottom",
                ha="left",
                parse_math=False,
            )
            artists.append(t_kick)

        fig._ep_board_header_artists = artists

    def _draw_footer(
        self,
        fig: Figure,
        *,
        source: str = "",
        note: str = "",
        pad: float = 18.0,
    ) -> None:
        old = getattr(fig, "_ep_footer_artists", [])
        self._remove_artists(old)
        fig._ep_footer_artists = []

        if not source and not note:
            return

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        vis_axes = [ax for ax in fig.axes if ax.get_visible()]
        if not vis_axes:
            return

        boxes = [ax.get_tightbbox(renderer) for ax in vis_axes]
        card_boxes = list(getattr(fig, "_ep_panel_card_boxes_px", {}).values())
        x0_px = min([b.x0 for b in boxes] + [cb[0] for cb in card_boxes])
        y0_px = min([b.y0 for b in boxes] + [cb[1] for cb in card_boxes])
        x_fig, y_fig = fig.transFigure.inverted().transform((x0_px, y0_px))

        parts = []
        if note:
            parts.append(str(note))
        if source:
            src_str = str(source)
            parts.append(src_str if src_str.lower().startswith("fonte:") else f"Fonte: {src_str}")
        text_full = "  |  ".join(parts)

        txt = fig.text(
            x_fig,
            y_fig,
            text_full,
            transform=fig.transFigure + self._pt(fig, 0, -pad),
            fontfamily=self.FONT_SUBTITLE,
            fontsize=8.0,
            color=self.LABEL,
            alpha=0.82,
            ha="left",
            va="top",
            parse_math=False,
        )
        fig._ep_footer_artists = [txt]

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
        old = getattr(ax, "_ep_metric_card_artists", [])
        self._remove_artists(old)
        ax._ep_metric_card_artists = []

        accent = self._resolve_color(color, self.MAIN)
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
        inch_trans = self._inch_trans(fig)
        x0_in = ab.x0 / dpi
        y0_in = ab.y0 / dpi
        w_in = max(ab.width / dpi, 0.4)
        h_in = max(ab.height / dpi, 0.4)
        r_in = min((float(radius) / 72.0) if rounded else 0.0, w_in * 0.22, h_in * 0.22)

        artists: list[Any] = []
        boxstyle = f"round,pad=0.0,rounding_size={r_in}" if r_in > 0 else "square,pad=0.0"
        bg_patch = FancyBboxPatch(
            (x0_in, y0_in),
            w_in,
            h_in,
            boxstyle=boxstyle,
            transform=inch_trans,
            facecolor=self.CARD,
            edgecolor=self.LINE,
            linewidth=1.05,
            zorder=1,
            clip_on=False,
        )
        fig.add_artist(bg_patch)
        artists.append(bg_patch)

        # Barra superior fina de destaque editorial (em polegadas fisicas)
        pad_in = 0.20
        bar_w = min(0.75, w_in * 0.24)
        bar_h = 0.052
        bar_patch = Rectangle(
            (x0_in + pad_in, y0_in + h_in - 0.14),
            bar_w,
            bar_h,
            transform=inch_trans,
            facecolor=accent,
            edgecolor="none",
            zorder=2,
            clip_on=False,
        )
        fig.add_artist(bar_patch)
        artists.append(bar_patch)

        if label:
            artists.append(
                fig.text(
                    x0_in + pad_in,
                    y0_in + h_in - 0.34,
                    label.upper(),
                    transform=inch_trans,
                    ha="left",
                    va="center",
                    fontfamily=self.FONT_SUBTITLE,
                    fontsize=8.4,
                    fontweight="bold",
                    color=self.LABEL,
                    zorder=3,
                    parse_math=False,
                )
            )

        if kind is not None and isinstance(value, (int, float, np.number)):
            val_str = self._fmt_num(float(value), kind=kind, decimals=decimals)
        else:
            val_str = str(value)

        artists.append(
            fig.text(
                x0_in + pad_in,
                y0_in + h_in * 0.46,
                val_str,
                transform=inch_trans,
                ha="left",
                va="center",
                fontfamily=self.FONT_TITLE,
                fontsize=24.5 if len(val_str) <= 10 else 19.5,
                fontweight="bold",
                color=self.TEXT,
                zorder=3,
                parse_math=False,
            )
        )

        if delta or subtitle:
            if delta_color is not None:
                d_col = self._resolve_color(delta_color, accent)
            elif isinstance(delta, str) and delta.strip().startswith("-"):
                d_col = self.MAIN
            elif isinstance(delta, str) and delta.strip().startswith("+"):
                d_col = self.SECOND
            else:
                d_col = accent

            y_bot = y0_in + 0.24
            x_sub_in = x0_in + pad_in
            if delta:
                t_delta = fig.text(
                    x0_in + pad_in,
                    y_bot,
                    str(delta),
                    transform=inch_trans,
                    ha="left",
                    va="center",
                    fontfamily=self.FONT_LEGEND,
                    fontsize=9.4,
                    fontweight="bold",
                    color=d_col,
                    zorder=3,
                    parse_math=False,
                )
                artists.append(t_delta)
                fig.canvas.draw()
                d_box = t_delta.get_window_extent(fig.canvas.get_renderer())
                x_sub_in = (d_box.x1 / dpi) + 0.12
            if subtitle:
                artists.append(
                    fig.text(
                        x_sub_in,
                        y_bot,
                        str(subtitle),
                        transform=inch_trans,
                        ha="left",
                        va="center",
                        fontfamily=self.FONT_SUBTITLE,
                        fontsize=8.5,
                        color=self.LABEL,
                        zorder=3,
                        parse_math=False,
                    )
                )

        ax._ep_metric_card_artists = artists

    # ------------------------------------------------------------------
    # 1. Figura Unica, Boards Multi-Painel e Ciclo de Vida
    # ------------------------------------------------------------------

    def figure(
        self,
        figsize: tuple[float, float] | None = None,
        *,
        rounded: bool | None = None,
        radius: float | None = None,
        dpi: int | None = None,
    ) -> tuple[Figure, Axes]:
        """Cria uma figura editorial para 1 grafico (para multiplos graficos, use `board`).

        Passe `rounded=True` para envolver o grafico em um card moderno de bordas arredondadas.
        """
        use_rounded = self.rounded if rounded is None else bool(rounded)
        use_radius = self.radius if radius is None else float(radius)
        return create_single_figure(
            figsize=figsize,
            rounded=use_rounded,
            radius=use_radius,
            dpi=int(dpi) if dpi is not None else self.dpi,
            colors=self.colors,
            rc_params=self._rc_params,
        )

    def board(
        self,
        layout: int | tuple[int, int] | Sequence[int] | Sequence[Sequence[str]] | str = 2,
        *,
        orient: str | None = None,
        figsize: tuple[float, float] | None = None,
        width_ratios: Sequence[float] | None = None,
        height_ratios: Sequence[float] | None = None,
        wspace: float | None = None,
        hspace: float | None = None,
        title: str = "",
        subtitle: str = "",
        kicker: str = "",
        divider: bool = True,
        rounded: bool | None = None,
        radius: float | None = None,
        sharex: bool | str = False,
        sharey: bool | str = False,
        dpi: int | None = None,
    ) -> tuple[Figure, Axes | np.ndarray | dict[str, Axes]]:
        """Monta boards editoriais com multiplos graficos e espacamento amplo padrao.

        Exemplos:
            fig, axes = fp.board(3, orient="h", title="Visao Horizontal")
            fig, axes = fp.board(3, orient="v", title="Visao Vertical")
            fig, axes = fp.board((2, 2), rounded=True, title="Painel Moderno 2x2")
            fig, axes = fp.board([3, 1, 2], height_ratios=[0.42, 1.1, 1.0], rounded=True)
            fig, axes = fp.board([["hero", "hero"], ["esq", "dir"]], title="Mosaico")
        """
        use_rounded = self.rounded if rounded is None else bool(rounded)
        use_radius = self.radius if radius is None else float(radius)
        has_bh = bool(title or subtitle or kicker)
        fig, axes = create_board(
            layout=layout,
            orient=orient,
            figsize=figsize,
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            wspace=wspace,
            hspace=hspace,
            has_board_header=has_bh,
            has_board_subtitle=bool(subtitle),
            rounded=use_rounded,
            radius=use_radius,
            sharex=sharex,
            sharey=sharey,
            dpi=int(dpi) if dpi is not None else self.dpi,
            colors=self.colors,
            rc_params=self._rc_params,
        )
        if has_bh:
            self.board_header(fig, title=title, subtitle=subtitle, kicker=kicker, divider=divider)
        return fig, axes

    def _resolve_figure(self, target: Figure | Axes) -> Figure:
        return target.figure if isinstance(target, Axes) else target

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
        """Adiciona cabecalho editorial geral para um board multi-painel (aceita `fig` ou `ax`)."""
        target_fig = self._resolve_figure(fig)
        spec = dict(
            title=title,
            subtitle=subtitle,
            kicker=kicker,
            divider=divider,
            pad=pad,
            titlesize=titlesize,
        )
        target_fig._ep_board_header_spec = spec
        self._draw_board_header(target_fig, **spec)

    def show(self, fig: Figure | Axes | None = None) -> None:
        """Finaliza o alinhamento editorial (cards, cabecalhos e rodape) e exibe a figura."""
        target = self._resolve_figure(fig) if fig is not None else (plt.gcf() if plt.get_fignums() else None)
        if target is not None:
            self._refresh_board_chrome(target)
        plt.show()

    def save(
        self,
        fig: Figure | Axes,
        path: str | Path,
        *,
        dpi: int | None = None,
        transparent: bool = False,
        close: bool = False,
    ) -> Path:
        """Exporta a figura em resolucao maxima com alinhamento e margens perfeitamente ajustadas."""
        target_fig = self._resolve_figure(fig)
        out_path = Path(path)
        if out_path.parent and str(out_path.parent) not in ("", "."):
            out_path.parent.mkdir(parents=True, exist_ok=True)
        self._refresh_board_chrome(target_fig)
        target_fig.savefig(
            out_path,
            dpi=int(dpi) if dpi is not None else self.save_dpi,
            bbox_inches="tight",
            pad_inches=0.28,
            facecolor="none" if transparent else self.BACK,
            transparent=transparent,
        )
        if close:
            plt.close(target_fig)
        return out_path

    def close(self, fig: Figure | Axes | str | None = None) -> None:
        """Fecha uma figura especifica (`fig` ou `ax`) ou todas as figuras abertas (`'all'` ou `None`)."""
        if fig is None or fig == "all":
            plt.close("all")
        else:
            plt.close(self._resolve_figure(fig))

    # ------------------------------------------------------------------
    # 2. Acabamento Editorial, Eixos e Formatacao (sempre retorna `ax` / `fig`)
    # ------------------------------------------------------------------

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
        """Cabecalho editorial alinhado a borda esquerda real do grafico (inclui eixo Y)."""
        spec = dict(title=title, subtitle=subtitle, kicker=kicker, pad=pad, titlesize=titlesize)
        ax._ep_header_spec = spec
        self._draw_axis_header(ax, **spec)
        fig = ax.figure
        if getattr(fig, "_ep_panel_cards", False):
            self._draw_panel_cards(fig)
        if getattr(fig, "_ep_board_header_spec", None) is not None:
            self._draw_board_header(fig, **fig._ep_board_header_spec)
        return ax

    def footer(
        self,
        fig: Figure | Axes,
        source: str = "",
        *,
        note: str = "",
        pad: float = 18.0,
    ) -> None:
        """Rodape alinhado a esquerda real abaixo dos eixos/cards (aceita `fig` ou `ax`)."""
        target_fig = self._resolve_figure(fig)
        spec = dict(source=source, note=note, pad=pad)
        target_fig._ep_footer_spec = spec
        self._refresh_board_chrome(target_fig)

    def grid(self, ax: Axes, axis: str | bool | None = "y") -> Axes:
        """Adiciona (ou remove com False/None) grade tracejada sutil ('y', 'x', 'both')."""
        ax.grid(False)
        ax._ep_grid_axes = set()
        if not axis:
            return ax
        ax.set_axisbelow(True)
        if axis in ("y", "both"):
            ax.yaxis.grid(True, linestyle="--", linewidth=0.72, color=self.LINE, alpha=0.85, zorder=0)
            ax._ep_grid_axes.add("y")
        if axis in ("x", "both"):
            ax.xaxis.grid(True, linestyle="--", linewidth=0.72, color=self.LINE, alpha=0.85, zorder=0)
            ax._ep_grid_axes.add("x")
        return ax

    def format(
        self,
        target: Axes | float | int,
        axis: str = "y",
        kind: str = "num",
        decimals: int = 2,
    ) -> Axes | str:
        """Formata numeros do eixo (`fp.format(ax, 'y', 'moeda', 0)`) ou um numero isolado."""
        if isinstance(target, Axes):
            f = FuncFormatter(lambda v, _: self._fmt_num(v, kind=kind, decimals=decimals))
            if axis in ("y", "both"):
                target.yaxis.set_major_formatter(f)
            if axis in ("x", "both"):
                target.xaxis.set_major_formatter(f)
            return target
        if axis in ("num", "pct", "pct_prop", "moeda", "currency", "compacto", "compact"):
            if isinstance(kind, (int, np.integer)):
                decimals = int(kind)
            kind = axis
        return self._fmt_num(float(target), kind=kind, decimals=decimals)

    def labels(self, ax: Axes, x: str | None = None, y: str | None = None) -> Axes:
        """Define os rotulos dos eixos X e/ou Y no padrao editorial."""
        if x is not None:
            ax.set_xlabel(x, fontfamily=self.FONT_AXIS, fontsize=9.2, color=self.LABEL, labelpad=11)
        if y is not None:
            ax.set_ylabel(y, fontfamily=self.FONT_AXIS, fontsize=9.2, color=self.LABEL, labelpad=11)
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
        if hide_x:
            ax.set_xticks([])
        else:
            if x is not None:
                ax.set_xticks(list(x))
            if x_labels is not None:
                if x is None:
                    ax.set_xticks(np.arange(len(x_labels)))
                ax.set_xticklabels([str(lbl) for lbl in x_labels], fontfamily=self.FONT_AXIS, fontsize=8.8, color=self.LABEL)
            if x_rotation is not None:
                ha = "right" if x_rotation and (x_rotation % 360) not in (0, 90, 270) else "center"
                for tick in ax.get_xticklabels():
                    tick.set_rotation(x_rotation)
                    tick.set_ha(ha)
                    tick.set_fontfamily(self.FONT_AXIS)

        if hide_y:
            ax.set_yticks([])
        else:
            if y is not None:
                ax.set_yticks(list(y))
            if y_labels is not None:
                if y is None:
                    ax.set_yticks(np.arange(len(y_labels)))
                ax.set_yticklabels([str(lbl) for lbl in y_labels], fontfamily=self.FONT_AXIS, fontsize=8.8, color=self.LABEL)
            if y_rotation is not None:
                for tick in ax.get_yticklabels():
                    tick.set_rotation(y_rotation)
                    tick.set_fontfamily(self.FONT_AXIS)

        return ax

    def scale(self, ax: Axes, x: str | None = None, y: str | None = None) -> Axes:
        """Altera a escala dos eixos (ex.: `'linear'`, `'log'`, `'symlog'`)."""
        if x is not None:
            ax.set_xscale(x)
        if y is not None:
            ax.set_yscale(y)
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
        if loc is not None or title is not None or ncol is not None:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                self._style_hue_legend(
                    ax,
                    handles=handles,
                    labels=labels,
                    title=title or "",
                    loc=loc or "upper right",
                    ncol=ncol,
                )
                return ax

        # Suporte direto a rotulos de valor em lollipop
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
                col_t = self.LABEL if is_base else col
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
                    px, py, self._fmt_num(val, kind, decimals),
                    transform=ax.transData + self._pt(ax.figure, dx, dy),
                    ha=ha, va=va, fontfamily=self.FONT_LEGEND,
                    fontsize=fs, fontweight=wt, color=col_t, alpha=alpha_t, zorder=7,
                )
            if ori_l == "h":
                ax.set_xlim(min(x_lo, min_neg - x_span * 0.14) if min_neg < 0 else x_lo,
                            max(x_hi, max_pos + x_span * 0.16) if max_pos > 0 else x_hi)
            else:
                ax.set_ylim(min(y_lo, min_neg - y_span * 0.14) if min_neg < 0 else y_lo,
                            max(y_hi, max_pos + y_span * 0.14) if max_pos > 0 else y_hi)
            return ax

        bars = [p for p in ax.patches if isinstance(p, Rectangle)]
        if not bars:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                self._style_hue_legend(ax, handles=handles, labels=labels)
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
            is_base = np.allclose(fc[:3], to_rgb(self.BASE), atol=0.06)

            if is_stacked:
                frac = abs(h) / y_span if ori == "v" else abs(w) / x_span
                if frac < 0.065:
                    continue
                bg_rgb = to_rgb(self._surface_bg(ax))
                a_fc = float(fc[3]) if len(fc) == 4 else 1.0
                eff_rgb = tuple(fc[i] * a_fc + bg_rgb[i] * (1.0 - a_fc) for i in range(3))
                lum = relative_luminance(eff_rgb)
                col_t = "#FFFFFF" if lum < 0.42 else self.TEXT
                ax.text(
                    x + w / 2.0,
                    y + h / 2.0,
                    self._fmt_num(val, kind, decimals),
                    ha="center",
                    va="center",
                    fontfamily=self.FONT_LEGEND,
                    fontsize=8.3 if is_base else 8.8,
                    fontweight="normal" if is_base else "bold",
                    color=col_t,
                    zorder=6,
                )
            else:
                col_t = self.LABEL if is_base else fc[:3]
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
                    self._fmt_num(val, kind, decimals),
                    transform=ax.transData + self._pt(ax.figure, dx, dy),
                    ha=ha,
                    va=va,
                    fontfamily=self.FONT_LEGEND,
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
        col = self._resolve_color(color, self._default_ref_line_color())
        val = self._resolve_coord(ax, value, axis=axis)
        pill = dict(facecolor=self._surface_bg(ax), edgecolor="none", pad=1.8, alpha=0.92)
        if axis == "y":
            ax.axhline(val, color=col, linestyle=":", linewidth=1.6, zorder=4)
            if label:
                x_axes, dx, ha = (1.0, -4, "right") if align == "right" else (0.0, 4, "left")
                ax.text(
                    x_axes,
                    val,
                    label,
                    transform=ax.get_yaxis_transform() + self._pt(ax.figure, dx, 5),
                    va="bottom",
                    ha=ha,
                    fontfamily=self.FONT_LEGEND,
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
                    transform=ax.get_xaxis_transform() + self._pt(ax.figure, dx, -4),
                    va="top",
                    ha=ha,
                    fontfamily=self.FONT_LEGEND,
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
        lbl = text if (text is not None and not label) else label
        col = self._resolve_color(color, self.MAIN)
        x_is_range = isinstance(x, (tuple, list)) and len(x) == 2
        y_is_range = isinstance(y, (tuple, list)) and len(y) == 2
        bg = self._surface_bg(ax)

        if x_is_range and y_is_range:
            x0, x1 = self._resolve_coord(ax, x[0], "x"), self._resolve_coord(ax, x[1], "x")
            y0, y1 = self._resolve_coord(ax, y[0], "y"), self._resolve_coord(ax, y[1], "y")
            box = FancyBboxPatch(
                (min(x0, x1), min(y0, y1)),
                abs(x1 - x0),
                abs(y1 - y0),
                boxstyle="round,pad=0,rounding_size=0",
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
                    transform=ax.transData + self._pt(ax.figure, 0, 5),
                    ha="center",
                    va="bottom",
                    fontfamily=self.FONT_LEGEND,
                    fontsize=8.8,
                    fontweight="bold",
                    color=col,
                    zorder=7,
                )
            return ax

        if x_is_range:
            x0, x1 = self._resolve_coord(ax, x[0], "x"), self._resolve_coord(ax, x[1], "x")
            ax.axvspan(x0, x1, color=col, alpha=0.11, zorder=1)
            if lbl:
                ax.text(
                    (x0 + x1) / 2.0,
                    1.0,
                    lbl,
                    transform=ax.get_xaxis_transform() + self._pt(ax.figure, 0, -5),
                    ha="center",
                    va="top",
                    fontfamily=self.FONT_LEGEND,
                    fontsize=8.8,
                    fontweight="bold",
                    color=col,
                    zorder=7,
                )
            return ax

        if y_is_range:
            y0, y1 = self._resolve_coord(ax, y[0], "y"), self._resolve_coord(ax, y[1], "y")
            ax.axhspan(y0, y1, color=col, alpha=0.11, zorder=1)
            if lbl:
                ax.text(
                    1.0,
                    (y0 + y1) / 2.0,
                    lbl,
                    transform=ax.get_yaxis_transform() + self._pt(ax.figure, -6, 0),
                    ha="right",
                    va="center",
                    fontfamily=self.FONT_LEGEND,
                    fontsize=8.8,
                    fontweight="bold",
                    color=col,
                    zorder=7,
                )
            return ax

        if x is not None and y is not None:
            px, py = self._resolve_coord(ax, x, "x"), self._resolve_coord(ax, y, "y")
            ax.scatter([px], [py], color=col, s=86, edgecolors=bg, linewidths=2.0, zorder=8)
            if lbl:
                pill = dict(facecolor=bg, edgecolor="none", pad=1.8, alpha=0.90)
                if arrow is True:
                    x_lo, x_hi = ax.get_xlim()
                    y_lo, y_hi = ax.get_ylim()
                    near_right = (px - x_lo) / max(x_hi - x_lo, 1e-9) > 0.72
                    near_top = (py - y_lo) / max(y_hi - y_lo, 1e-9) > 0.78
                    dx = -34 if near_right else 30
                    dy = 6 if (near_right and near_top) else (-24 if near_top else 24)
                    ha = "right" if near_right else "left"
                    rad = -0.14 if (near_right and near_top) else (0.15 if near_right else -0.15)
                    ax.annotate(
                        lbl,
                        xy=(px, py),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        fontfamily=self.FONT_LEGEND,
                        fontsize=9.0,
                        fontweight="bold",
                        color=col,
                        va="center",
                        ha=ha,
                        bbox=pill,
                        arrowprops=dict(
                            arrowstyle="->",
                            color=col,
                            lw=1.4,
                            connectionstyle=f"arc3,rad={rad}",
                        ),
                        zorder=9,
                    )
                elif isinstance(arrow, (tuple, list)) and len(arrow) == 2:
                    ax_t = self._resolve_coord(ax, arrow[0], "x")
                    ay_t = self._resolve_coord(ax, arrow[1], "y")
                    ax.annotate(
                        lbl,
                        xy=(px, py),
                        xytext=(ax_t, ay_t),
                        fontfamily=self.FONT_LEGEND,
                        fontsize=9.0,
                        fontweight="bold",
                        color=col,
                        va="center",
                        bbox=pill,
                        arrowprops=dict(
                            arrowstyle="->",
                            color=col,
                            lw=1.4,
                            connectionstyle="arc3,rad=-0.15",
                        ),
                        zorder=9,
                    )
                else:
                    ax.text(
                        px,
                        py,
                        lbl,
                        transform=ax.transData + self._pt(ax.figure, 0, 10),
                        ha="center",
                        va="bottom",
                        fontfamily=self.FONT_LEGEND,
                        fontsize=9.0,
                        fontweight="bold",
                        color=col,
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
        col_band = self._resolve_color(color, self.BASE)
        rolling_center_mode = (
            center if (mode == "rolling" and isinstance(center, str) and center in ("mean", "median")) else None
        )
        center_arg = None if rolling_center_mode is not None else center

        y_arr: np.ndarray | None = None
        if isinstance(data, pd.DataFrame):
            if x is None or y is None:
                raise ValueError("Quando `data` e um DataFrame, informe `x` e `y`.")
            cols = [c for c in [x, y, low, high, center_arg] if isinstance(c, str)]
            df_i = data[cols].dropna(subset=[x, y]).copy()
            x_arr = self._resolve_x_array(ax, df_i[x])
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
                x_arr = self._resolve_x_array(ax, x)
                y_arr = np.asarray(y, dtype=float)
            elif data is not None and x is not None and y is None:
                x_arr = self._resolve_x_array(ax, data)
                y_arr = np.asarray(x, dtype=float)
            elif data is not None and y is not None:
                x_arr = self._resolve_x_array(ax, data)
                y_arr = np.asarray(y, dtype=float)
            elif data is not None and x is None and y is None:
                if low is not None and high is not None:
                    x_arr = self._resolve_x_array(ax, data)
                else:
                    y_arr = np.asarray(data, dtype=float)
                    x_arr = np.arange(len(y_arr), dtype=float)
            else:
                last_xy = getattr(ax, "_ep_last_xy", None)
                if last_xy is not None and low is None and high is None:
                    x_arr = self._resolve_x_array(ax, last_xy[0])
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

        bg = self._surface_bg(ax)
        ax.fill_between(x_s, lo_s, hi_s, color=col_band, alpha=0.20, edgecolor="none", zorder=1.5)
        ax.plot(x_s, lo_s, color=col_band, linewidth=0.95, alpha=0.52, linestyle="--", zorder=2.0)
        ax.plot(x_s, hi_s, color=col_band, linewidth=0.95, alpha=0.52, linestyle="--", zorder=2.0)

        if show_center:
            ax.plot(x_s, ct_s, color=self.LABEL, linewidth=1.4, linestyle=":", alpha=0.85, zorder=2.5)

        if label:
            pill = dict(facecolor=bg, edgecolor="none", pad=1.6, alpha=0.90)
            lado = label_align
            if lado == "auto":
                dir_ocupada = y_ord is not None and len(y_ord) > 0 and y_ord[-1] >= hi[-1] * 0.96
                lado = "left" if dir_ocupada else "right"
            if lado == "left":
                ax.text(
                    x_s[0],
                    hi_s[0],
                    label,
                    transform=ax.transData + self._pt(ax.figure, 4, 5),
                    ha="left",
                    va="bottom",
                    fontfamily=self.FONT_LEGEND,
                    fontsize=8.3,
                    fontweight="bold",
                    color=self.LABEL,
                    bbox=pill,
                    zorder=6,
                )
            else:
                ax.text(
                    x_s[-1],
                    hi_s[-1],
                    label,
                    transform=ax.transData + self._pt(ax.figure, -4, 5),
                    ha="right",
                    va="bottom",
                    fontfamily=self.FONT_LEGEND,
                    fontsize=8.3,
                    fontweight="bold",
                    color=self.LABEL,
                    bbox=pill,
                    zorder=6,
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
                        x_s, hi_s, y_s, where=(y_s > hi_s), interpolate=True, color=self.MAIN, alpha=0.24, zorder=3.5
                    )
                if np.any(y_s < lo_s):
                    ax.fill_between(
                        x_s, y_s, lo_s, where=(y_s < lo_s), interpolate=True, color=self.SECOND, alpha=0.24, zorder=3.5
                    )

            if hl_mode in ("points", "both"):
                if np.any(above_ord):
                    ax.scatter(
                        x_ord[above_ord],
                        y_ord[above_ord],
                        color=self.MAIN,
                        s=82,
                        edgecolors=bg,
                        linewidths=1.8,
                        zorder=7,
                    )
                if np.any(below_ord):
                    ax.scatter(
                        x_ord[below_ord],
                        y_ord[below_ord],
                        color=self.SECOND,
                        s=82,
                        edgecolors=bg,
                        linewidths=1.8,
                        zorder=7,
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

    # ------------------------------------------------------------------
    # 3. Graficos e Cards (hierarquia UI/UX padronizada; sempre retorna `ax`)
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
    ) -> Axes:
        """Barras editoriais com hierarquia de destaque, suporte a empilhamento e cantos arredondados."""
        ori_explicit = normalize_orient(orient) if orient is not None else None
        use_rounded = self.rounded if rounded is None else bool(rounded)
        bar_radius = min(float(radius) if radius is not None else self.radius, 7.0)
        bg = self._surface_bg(ax)

        if data is None:
            if x is None and y is None:
                raise ValueError("Informe `data` ou `x`/`y` para `bar`.")
            if x is not None and y is not None:
                return self.bar(
                    ax, x, y, order=order, main=main, second=second,
                    orient=ori_explicit, width=width, rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis,
                )
            s_only = pd.Series(x if x is not None else y)
            ori_auto = ori_explicit or ("v" if x is not None else "h")
            return self.bar(
                ax, s_only, order=order, main=main, second=second,
                orient=ori_auto, width=width, rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis,
            )

        if isinstance(data, pd.Series) and x is None and y is None:
            counts = data.value_counts()
            cats = list(order) if order is not None else list(counts.index)
            return self.bar(
                ax, cats, [counts.get(k, 0) for k in cats],
                main=main, second=second, orient=ori_explicit or "v",
                width=width, rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis,
            )

        if not isinstance(data, pd.DataFrame):
            ori = ori_explicit or "v"
            ax._ep_bar_orient = ori
            ax._ep_bar_stacked = False
            raw_cats = list(data)
            raw_vals = np.asarray(x if x is not None else y, dtype=float)
            if order is not None:
                val_map = dict(zip(raw_cats, raw_vals))
                cats = list(order)
                vals = np.asarray([val_map.get(k, 0.0) for k in cats], dtype=float)
            else:
                cats = raw_cats
                vals = raw_vals

            cmap = self._palette_map(cats, main=main, second=second)
            pos = np.arange(len(cats), dtype=float)
            grid_axes = getattr(ax, "_ep_grid_axes", set())
            z_col, z_alpha = self._zero_line_color()
            n_before = len(ax.patches)

            # Hierarquia UI/UX: destaque opaco na frente, contexto mais suave atras
            for i, (cat, val) in enumerate(zip(cats, vals)):
                col = cmap[cat]
                role = self._color_role(col)
                al = 0.96 if role != "base" else 0.72
                zo = 4 if role == "main" else (3.5 if role == "second" else 3)
                if ori == "v":
                    ax.bar([pos[i]], [val], color=col, alpha=al, width=width, zorder=zo)
                else:
                    ax.barh([pos[i]], [val], color=col, alpha=al, height=width, zorder=zo)

            if use_rounded:
                self._convert_bars_to_rounded(ax, n_before, orient=ori, radius_pt=bar_radius)

            if ori == "v":
                ax.axhline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
                ax.set_xticks(pos)
                ax.set_xticklabels([str(c) for c in cats])
                ax._ep_x_cat_map = {str(c): float(i) for i, c in enumerate(cats)}
                hide_ticks = ("y" not in grid_axes) if clean_axis is None else bool(clean_axis)
                if hide_ticks:
                    ax.set_yticks([])
            else:
                ax.axvline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
                ax.set_yticks(pos)
                ax.set_yticklabels([str(c) for c in cats])
                ax._ep_y_cat_map = {str(c): float(i) for i, c in enumerate(cats)}
                hide_ticks = ("x" not in grid_axes) if clean_axis is None else bool(clean_axis)
                if hide_ticks:
                    ax.set_xticks([])
            self._style_axis_fonts(ax)
            return ax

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
                    rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis,
                )
            elif stacked:
                self._plot_stacked_bar(
                    ax, data, cat_col=cat_col, num_col=None, hue=hue, cats=cats,
                    main=main, second=second, orient=ori, width=width, agg="count",
                    normalize=normalize, rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis,
                )
            else:
                ax._ep_bar_stacked = False
                hues = list(dict.fromkeys(data[hue].dropna()))
                cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
                cx, cy = (cat_col, None) if ori == "v" else (None, cat_col)
                n_before = len(ax.patches)
                sns.countplot(
                    data=data, x=cx, y=cy, hue=hue, order=cats, hue_order=hues,
                    palette=cmap, edgecolor=bg, linewidth=1.2, ax=ax, zorder=3,
                )
                if use_rounded:
                    self._convert_bars_to_rounded(ax, n_before, orient=ori, radius_pt=bar_radius)
                if ori == "v":
                    self._expand_ylim_top(ax, 0.22)
                self._sort_hue_legend(ax, cmap)
            ax.set_xlabel("") if ori == "v" else ax.set_ylabel("")
            self._style_axis_fonts(ax)
            return ax

        y_cat = self._is_cat(data[y]) and not self._is_cat(data[x])
        cat_col, num_col = (y, x) if y_cat else (x, y)
        ori = ori_explicit or ("h" if y_cat else "v")
        ax._ep_bar_orient = ori
        cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))

        if hue is None:
            agg_df = data.groupby(cat_col, observed=False)[num_col].agg(agg)
            self.bar(
                ax, cats, [agg_df.get(k, 0) for k in cats],
                main=main, second=second, orient=ori, width=width,
                rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis,
            )
        elif stacked:
            self._plot_stacked_bar(
                ax, data, cat_col=cat_col, num_col=num_col, hue=hue, cats=cats,
                main=main, second=second, orient=ori, width=width, agg=agg,
                normalize=normalize, rounded=use_rounded, radius=bar_radius, clean_axis=clean_axis,
            )
        else:
            ax._ep_bar_stacked = False
            hues = list(dict.fromkeys(data[hue].dropna()))
            cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
            bx, by = (cat_col, num_col) if ori == "v" else (num_col, cat_col)
            n_before = len(ax.patches)
            sns.barplot(
                data=data, x=bx, y=by, hue=hue, order=cats, hue_order=hues,
                estimator=agg, errorbar=None, palette=cmap,
                edgecolor=bg, linewidth=1.2, ax=ax, zorder=3,
            )
            if use_rounded:
                self._convert_bars_to_rounded(ax, n_before, orient=ori, radius_pt=bar_radius)
            z_col, z_alpha = self._zero_line_color()
            if ori == "h":
                ax.axvline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
                ax.set_ylabel("")
            else:
                ax.axhline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
                self._expand_ylim_top(ax, 0.22)
                ax.set_xlabel("")
            self._sort_hue_legend(ax, cmap)

        self._style_axis_fonts(ax)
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
    ) -> None:
        ax._ep_bar_orient = orient
        ax._ep_bar_stacked = True
        hues = list(dict.fromkeys(data[hue].dropna()))
        cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
        bg = self._surface_bg(ax)

        if num_col is None:
            piv = pd.crosstab(data[cat_col], data[hue]).reindex(index=cats, columns=hues, fill_value=0).astype(float)
        else:
            piv = (
                data.pivot_table(index=cat_col, columns=hue, values=num_col, aggfunc=agg, observed=False)
                .reindex(index=cats, columns=hues)
                .fillna(0.0)
                .astype(float)
            )

        if normalize:
            row_sums = piv.abs().sum(axis=1).replace(0, np.nan)
            piv = piv.div(row_sums, axis=0).fillna(0.0) * 100.0

        # Ordena empilhamento para que `main` fique na base (ancoragem mais facil de ler em UI/UX)
        hues_stack = sorted(hues, key=lambda h: 0 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 2))

        pos = np.arange(len(cats), dtype=float)
        base_pos = np.zeros(len(cats), dtype=float)
        base_neg = np.zeros(len(cats), dtype=float)
        n_before = len(ax.patches)

        for h in hues_stack:
            vals = piv[h].to_numpy(dtype=float)
            starts = np.where(vals >= 0, base_pos, base_neg)
            col = cmap[h]
            al = 0.96 if self._color_role(col) != "base" else 0.72
            if orient == "v":
                ax.bar(
                    pos, vals, bottom=starts, width=width,
                    color=col, alpha=al, edgecolor=bg, linewidth=1.2, label=str(h), zorder=3,
                )
            else:
                ax.barh(
                    pos, vals, left=starts, height=width,
                    color=col, alpha=al, edgecolor=bg, linewidth=1.2, label=str(h), zorder=3,
                )
            base_pos = np.where(vals >= 0, base_pos + vals, base_pos)
            base_neg = np.where(vals < 0, base_neg + vals, base_neg)

        if rounded:
            self._convert_bars_to_rounded(ax, n_before, orient=orient, radius_pt=radius, stacked=True)

        z_col, z_alpha = self._zero_line_color()
        grid_axes = getattr(ax, "_ep_grid_axes", set())
        if orient == "v":
            ax.axhline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
            ax.set_xticks(pos)
            ax.set_xticklabels([str(c) for c in cats])
            ax._ep_x_cat_map = {str(c): float(i) for i, c in enumerate(cats)}
            self._expand_ylim_top(ax, 0.22)
            hide_ticks = ("y" not in grid_axes) if clean_axis is None else bool(clean_axis)
            if hide_ticks and not normalize:
                ax.set_yticks([])
            if normalize:
                ax.set_ylim(0, 118)
                ax.set_yticks([0, 20, 40, 60, 80, 100])
                self.format(ax, "y", "pct", 0)
        else:
            ax.axvline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=5)
            ax.set_yticks(pos)
            ax.set_yticklabels([str(c) for c in cats])
            ax._ep_y_cat_map = {str(c): float(i) for i, c in enumerate(cats)}
            self._expand_ylim_top(ax, 0.16)
            hide_ticks = ("x" not in grid_axes) if clean_axis is None else bool(clean_axis)
            if hide_ticks and not normalize:
                ax.set_xticks([])
            if normalize:
                ax.set_xlim(0, 108)
                ax.set_xticks([0, 20, 40, 60, 80, 100])
                self.format(ax, "x", "pct", 0)
        self._sort_hue_legend(ax, cmap)

    def lollipop(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        order: Sequence[Any] | None = None,
        main: Any = None,
        second: Any = None,
        orient: str | None = None,
        agg: str = "mean",
        marker_size: float = 95.0,
        clean_axis: bool | None = None,
    ) -> Axes:
        """Grafico lollipop editorial com contraste claro entre destaque (main/second) e contexto (base)."""
        ori_explicit = normalize_orient(orient) if orient is not None else None
        bg = self._surface_bg(ax)

        if data is None:
            if x is None or y is None:
                raise ValueError("Informe `data` ou `x` e `y` para `lollipop`.")
            cats = list(x)
            vals = np.asarray(y, dtype=float)
            ori = ori_explicit or "h"
        elif isinstance(data, pd.Series) and x is None and y is None:
            counts = data.value_counts()
            cats = list(order) if order is not None else list(counts.index)
            vals = np.asarray([counts.get(k, 0) for k in cats], dtype=float)
            ori = ori_explicit or "h"
        elif isinstance(data, pd.DataFrame):
            if x is None or y is None:
                cat_col = x if x is not None else y
                counts = data[cat_col].value_counts()
                cats = list(order) if order is not None else list(counts.index)
                vals = np.asarray([counts.get(k, 0) for k in cats], dtype=float)
                ori = ori_explicit or ("v" if x is not None else "h")
            else:
                y_cat = self._is_cat(data[y]) and not self._is_cat(data[x])
                cat_col, num_col = (y, x) if y_cat else (x, y)
                ori = ori_explicit or ("h" if y_cat else "v")
                cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))
                agg_df = data.groupby(cat_col, observed=False)[num_col].agg(agg)
                vals = np.asarray([agg_df.get(k, 0) for k in cats], dtype=float)
        else:
            raw_cats = list(data)
            raw_vals = np.asarray(x if x is not None else y, dtype=float)
            if order is not None:
                val_map = dict(zip(raw_cats, raw_vals))
                cats = list(order)
                vals = np.asarray([val_map.get(k, 0.0) for k in cats], dtype=float)
            else:
                cats = raw_cats
                vals = raw_vals
            ori = ori_explicit or "h"

        cmap = self._palette_map(cats, main=main, second=second)
        pos = np.arange(len(cats), dtype=float)
        z_col, z_alpha = self._zero_line_color()
        grid_axes = getattr(ax, "_ep_grid_axes", set())
        lolli_pts: list[tuple[float, float, float, str, bool, str]] = []

        if ori == "h":
            ax.axvline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=2)
            for i, (cat, val) in enumerate(zip(cats, vals)):
                col = cmap[cat]
                role = self._color_role(col)
                lw = 3.0 if role == "main" else (2.3 if role == "second" else 1.5)
                al = 0.98 if role == "main" else (0.90 if role == "second" else 0.62)
                sz = marker_size * (1.25 if role == "main" else (1.0 if role == "second" else 0.65))
                zo = 5 if role == "main" else (4 if role == "second" else 3)
                ax.hlines(i, 0, val, color=col, linewidth=lw, alpha=al, zorder=zo)
                ax.scatter([val], [i], color=col, s=sz, alpha=al, edgecolors=bg, linewidths=1.5, zorder=zo + 0.5)
                lolli_pts.append((float(val), float(i), float(val), col, role == "base", "h"))
            ax.set_yticks(pos)
            ax.set_yticklabels([str(c) for c in cats])
            ax._ep_y_cat_map = {str(c): float(i) for i, c in enumerate(cats)}
            if clean_axis is True or (clean_axis is None and "x" not in grid_axes):
                ax.set_xlim(min(0.0, float(vals.min())) * 1.08, max(0.0, float(vals.max())) * 1.15)
        else:
            ax.axhline(0, color=z_col, linewidth=0.9, alpha=z_alpha, zorder=2)
            for i, (cat, val) in enumerate(zip(cats, vals)):
                col = cmap[cat]
                role = self._color_role(col)
                lw = 3.0 if role == "main" else (2.3 if role == "second" else 1.5)
                al = 0.98 if role == "main" else (0.90 if role == "second" else 0.62)
                sz = marker_size * (1.25 if role == "main" else (1.0 if role == "second" else 0.65))
                zo = 5 if role == "main" else (4 if role == "second" else 3)
                ax.vlines(i, 0, val, color=col, linewidth=lw, alpha=al, zorder=zo)
                ax.scatter([i], [val], color=col, s=sz, alpha=al, edgecolors=bg, linewidths=1.5, zorder=zo + 0.5)
                lolli_pts.append((float(i), float(val), float(val), col, role == "base", "v"))
            ax.set_xticks(pos)
            ax.set_xticklabels([str(c) for c in cats])
            ax._ep_x_cat_map = {str(c): float(i) for i, c in enumerate(cats)}
            if clean_axis is True or (clean_axis is None and "y" not in grid_axes):
                ax.set_ylim(min(0.0, float(vals.min())) * 1.08, max(0.0, float(vals.max())) * 1.15)

        ax._ep_lollipop_points = lolli_pts
        self._style_axis_fonts(ax)
        return ax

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
    ) -> Axes:
        """Histograma univariado (`main='max'` destaca o bin modal) ou segmentado (`hue`)."""
        if data is None and x is not None:
            data, x = x, None

        use_rounded = self.rounded if rounded is None else bool(rounded)
        bar_radius = min(float(radius) if radius is not None else self.radius, 5.0)
        bg = self._surface_bg(ax)

        if hue is None:
            vals = data[x].dropna() if (isinstance(data, pd.DataFrame) and x is not None) else pd.Series(data).dropna()
            is_modal = isinstance(main, str) and main.lower() == "max"
            col_bar = self.BASE if is_modal else (self.MAIN if main else (self.SECOND if second else self.BASE))
            col_kde = self.TEXT if (main and not is_modal) else self.MAIN
            n_before = len(ax.patches)
            sns.histplot(
                vals, bins=bins, stat="density" if kde else "count",
                color=col_bar, alpha=0.64 if is_modal else (0.90 if (main or second) else 0.72),
                edgecolor=bg, linewidth=1.4, ax=ax, zorder=3,
            )
            if is_modal:
                new_bars = [p for p in ax.patches[n_before:] if isinstance(p, Rectangle)]
                if new_bars:
                    max_h = max(p.get_height() for p in new_bars)
                    for p in new_bars:
                        if np.isclose(p.get_height(), max_h):
                            p.set_facecolor(self.MAIN)
                            p.set_alpha(0.95)
            if use_rounded:
                self._convert_bars_to_rounded(ax, n_before, orient="v", radius_pt=bar_radius)
            if kde and vals.nunique() > 1:
                sns.kdeplot(vals, color=col_kde, linewidth=2.7, bw_adjust=1.15, ax=ax, zorder=5)
                ax.set_yticks([])
                ax.set_ylabel("")
        else:
            df_h = (
                data[[x, hue]].dropna()
                if isinstance(data, pd.DataFrame)
                else pd.DataFrame({"x": pd.Series(data).values, "hue": pd.Series(hue).values}).dropna()
            )
            x_col, h_col = (x, hue) if isinstance(data, pd.DataFrame) else ("x", "hue")
            hues = list(dict.fromkeys(df_h[h_col]))
            cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
            bin_edges = np.histogram_bin_edges(df_h[x_col], bins=bins)
            ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 0))

            for i, h in enumerate(ordem_plot):
                sub = df_h.loc[df_h[h_col] == h, x_col]
                col = cmap[h]
                role = self._color_role(col)
                alpha_bar = 0.28 if role == "main" else (0.22 if role == "second" else 0.12)
                lw_kde = 2.8 if role == "main" else (2.2 if role == "second" else 1.4)
                al_kde = 0.96 if role == "main" else (0.88 if role == "second" else 0.55)
                n_before = len(ax.patches)
                sns.histplot(
                    sub, bins=bin_edges, stat="density" if kde else "count",
                    color=col, alpha=alpha_bar, edgecolor=bg,
                    linewidth=0.8, label=str(h), ax=ax, zorder=3 + i,
                )
                if use_rounded:
                    self._convert_bars_to_rounded(ax, n_before, orient="v", radius_pt=min(bar_radius, 4.0))
                if kde and sub.nunique() > 1:
                    sns.kdeplot(
                        sub, color=col, linewidth=lw_kde, alpha=al_kde, bw_adjust=1.15, ax=ax, zorder=6 + i,
                    )
            if kde:
                ax.set_yticks([])
                ax.set_ylabel("")
            self._sort_hue_legend(ax, cmap)

        self._expand_ylim_top(ax, 0.18)
        self._style_axis_fonts(ax)
        return ax

    def kdeplot(
        self,
        ax: Axes,
        data: Any = None,
        x: Any = None,
        hue: Any = None,
        main: Any = None,
        second: Any = None,
    ) -> Axes:
        """Curva de densidade KDE com contraste claro de espessura e transparencia."""
        if data is None and x is not None:
            data, x = x, None

        if hue is None:
            vals = data[x].dropna() if (isinstance(data, pd.DataFrame) and x is not None) else pd.Series(data).dropna()
            col = self.MAIN if main else (self.SECOND if second else self.BASE)
            sns.kdeplot(vals, fill=True, color=col, alpha=0.28, linewidth=2.8, bw_adjust=1.15, ax=ax, zorder=3)
        else:
            df_k = (
                data[[x, hue]].dropna()
                if isinstance(data, pd.DataFrame)
                else pd.DataFrame({"x": pd.Series(data).values, "hue": pd.Series(hue).values}).dropna()
            )
            x_col, h_col = (x, hue) if isinstance(data, pd.DataFrame) else ("x", "hue")
            hues = list(dict.fromkeys(df_k[h_col]))
            cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
            ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 0))

            for i, h in enumerate(ordem_plot):
                sub = df_k.loc[df_k[h_col] == h, x_col]
                col = cmap[h]
                role = self._color_role(col)
                fill_al = 0.26 if role == "main" else (0.18 if role == "second" else 0.09)
                lw = 2.8 if role == "main" else (2.2 if role == "second" else 1.5)
                sns.kdeplot(
                    sub, fill=True, color=col, alpha=fill_al, linewidth=lw,
                    bw_adjust=1.15, label=str(h), ax=ax, zorder=3 + i,
                )
            self._sort_hue_legend(ax, cmap)
        ax.set_yticks([])
        ax.set_ylabel("")
        self._expand_ylim_top(ax, 0.20)
        self._style_axis_fonts(ax)
        return ax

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
    ) -> Axes:
        """Boxplot translucido com hierarquia visual de opacidade entre destaque e contexto."""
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

        bg = self._surface_bg(ax)
        box_kw = dict(
            width=0.46 if hue is None else 0.62,
            showfliers=False,
            zorder=3,
            ax=ax,
            boxprops={"alpha": 0.78, "edgecolor": bg, "linewidth": 1.4},
            whiskerprops={"color": self.LABEL, "linewidth": 1.2},
            capprops={"color": self.LABEL, "linewidth": 1.2},
            medianprops={"color": bg, "linewidth": 2.4},
        )
        strip_kw = dict(size=3.6, alpha=0.32, jitter=0.18, ax=ax, zorder=2)

        if x is None or y is None:
            if hue is not None:
                if x is None and y is None:
                    vals, hue_vals, orient_h = pd.Series(data), pd.Series(hue), True
                else:
                    col_num = x if x is not None else y
                    vals, hue_vals, orient_h = data[col_num], data[hue], (x is not None)
                box_uni = {**box_kw, "width": 0.42, "boxprops": {"alpha": 0.46, "edgecolor": bg, "linewidth": 1.4}}
                if orient_h:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="vert: bool was deprecated", module="seaborn")
                        sns.boxplot(x=vals.dropna(), color=self.BASE, **box_uni)
                    ax.set_ylim(-0.62, 0.72)
                    ax.set_yticks([])
                else:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="vert: bool was deprecated", module="seaborn")
                        sns.boxplot(y=vals.dropna(), color=self.BASE, **box_uni)
                    ax.set_xlim(-0.62, 0.72)
                    ax.set_xticks([])
                if points:
                    self._scatter_univariate_hue(ax, vals, hue_vals, orient_h=orient_h, main=main, second=second)
                self._style_axis_fonts(ax)
                return ax

            col = self.MAIN if main else (self.SECOND if second else self.BASE)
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
            self._style_axis_fonts(ax)
            return ax

        y_cat = self._is_cat(data[y]) and not self._is_cat(data[x])
        cat_col = y if y_cat else x
        cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))
        n_patches_before = len(ax.patches)

        if hue is None:
            cmap = self._palette_map(cats, main=main, second=second)
            if points:
                sns.stripplot(data=data, x=x, y=y, hue=cat_col, order=cats, palette=cmap, dodge=False, **strip_kw)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="vert: bool was deprecated", module="seaborn")
                sns.boxplot(data=data, x=x, y=y, hue=cat_col, order=cats, palette=cmap, dodge=False, **box_kw)
            # Aplica hierarquia de opacidade: destaque forte vs base discreta
            base_rgb = to_rgb(self.BASE)
            for p in ax.patches[n_patches_before:]:
                fc = p.get_facecolor()
                if np.allclose(fc[:3], base_rgb, atol=0.06):
                    p.set_alpha(0.48)
                else:
                    p.set_alpha(0.86)
            if ax.get_legend():
                ax.get_legend().remove()
        else:
            hues = list(dict.fromkeys(data[hue].dropna()))
            cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
            if points:
                sns.stripplot(
                    data=data, x=x, y=y, hue=hue, order=cats, hue_order=hues, palette=cmap, dodge=True, **strip_kw
                )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="vert: bool was deprecated", module="seaborn")
                sns.boxplot(
                    data=data, x=x, y=y, hue=hue, order=cats, hue_order=hues, palette=cmap, dodge=True, **box_kw
                )
            base_rgb = to_rgb(self.BASE)
            for p in ax.patches[n_patches_before:]:
                fc = p.get_facecolor()
                p.set_alpha(0.48 if np.allclose(fc[:3], base_rgb, atol=0.06) else 0.86)
            if not y_cat:
                self._expand_ylim_top(ax, 0.16)
            handles, labels = ax.get_legend_handles_labels()
            n_h = len(hues)
            self._style_hue_legend(ax, handles=handles[-n_h:], labels=labels[-n_h:])

        ax.set_ylabel("") if y_cat else ax.set_xlabel("")
        self._style_axis_fonts(ax)
        return ax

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
    ) -> Axes:
        """Violin plot translucido com espessura e opacidade escalonadas por papel visual."""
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
        bg = self._surface_bg(ax)

        if x is None or y is None:
            if hue is not None:
                if x is None and y is None:
                    vals, hue_vals, orient_h = pd.Series(data), pd.Series(hue), True
                else:
                    col_num = x if x is not None else y
                    vals, hue_vals, orient_h = data[col_num], data[hue], (x is not None)
                col_v = self.BASE
            else:
                if x is None and y is None:
                    vals, orient_h = pd.Series(data), True
                else:
                    col_num = x if x is not None else y
                    vals, orient_h = data[col_num], (x is not None)
                hue_vals = None
                col_v = self.MAIN if main else (self.SECOND if second else self.BASE)

            vals_clean = vals.dropna()
            vals_p = vals_clean[vals_clean <= vals_clean.quantile(clip_q)] if clip_q is not None else vals_clean
            n_col_before = len(ax.collections)
            sns.violinplot(
                x=vals_p if orient_h else None,
                y=None if orient_h else vals_p,
                color=col_v,
                inner=None,
                width=0.55,
                bw_adjust=1.2,
                cut=cut,
                linewidth=0,
                ax=ax,
                zorder=2,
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
                    self._scatter_univariate_hue(ax, vals, hue_vals, orient_h=orient_h, main=main, second=second)
                else:
                    sns.stripplot(
                        x=vals_clean if orient_h else None,
                        y=None if orient_h else vals_clean,
                        color=col_v,
                        size=3.5,
                        alpha=0.38,
                        jitter=0.14,
                        ax=ax,
                        zorder=6,
                    )
            self._style_axis_fonts(ax)
            return ax

        y_cat = self._is_cat(data[y]) and not self._is_cat(data[x])
        cat_col, num_col = (y, x) if y_cat else (x, y)
        cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))

        grp_cols = [cat_col, hue] if hue is not None else [cat_col]
        df_p = data[grp_cols + [num_col]].dropna().copy()
        if clip_q is not None:
            lim = df_p.groupby(grp_cols, observed=False)[num_col].transform(lambda s: s.quantile(clip_q))
            df_p = df_p[df_p[num_col] <= lim]

        if hue is None:
            cmap = self._palette_map(cats, main=main, second=second)
            n_col_before = len(ax.collections)
            sns.violinplot(
                data=df_p, x=x, y=y, hue=cat_col, order=cats, palette=cmap,
                inner=None, dodge=False, width=0.72, bw_adjust=1.2, cut=cut, linewidth=0, ax=ax, zorder=2,
            )
            if ax.get_legend():
                ax.get_legend().remove()

            cats_validos = [c for c in cats if len(df_p[df_p[cat_col] == c]) > 0]
            for poly, cat in zip(ax.collections[n_col_before:], cats_validos):
                col = cmap[cat]
                role = self._color_role(col)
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
                role = self._color_role(col)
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
            cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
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
                self._expand_ylim_top(ax, 0.16)
            handles, labels = ax.get_legend_handles_labels()
            n_h = len(hues)
            self._style_hue_legend(ax, handles=handles[:n_h], labels=labels[:n_h])

        ax.set_ylabel("") if y_cat else ax.set_xlabel("")
        self._style_axis_fonts(ax)
        return ax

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
    ) -> Axes:
        """Scatter com foco imediato no ponto/grupo destacado (tamanho, opacidade e ordem Z)."""
        bg = self._surface_bg(ax)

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
            if hue is not None:
                df_tmp["_hue"] = pd.Series(hue).values
                hue_col = "_hue"
            if size is not None:
                df_tmp["_size"] = pd.Series(size).values
                size_col = "_size"
            data = df_tmp
            x, y, hue, size, highlight = x_col, y_col, hue_col, size_col, hl_col
            hide_auto_labels = True
        else:
            hide_auto_labels = False

        subset = [c for c in [x, y, size] if c is not None]
        df_c = data.dropna(subset=subset)
        ax._ep_last_xy = (df_c[x].to_numpy(), df_c[y].to_numpy())

        if highlight is not None:
            mask = (
                df_c[highlight].astype(bool)
                if isinstance(highlight, str)
                else pd.Series(highlight, index=data.index).loc[df_c.index].astype(bool)
            )
            base_df, hi_df = df_c[~mask], df_c[mask]
            if trend and len(base_df) > 1:
                sns.regplot(
                    data=base_df, x=x, y=y, scatter=False, ci=None,
                    color=self.SECOND, line_kws={"linewidth": 1.9, "linestyle": "--", "alpha": 0.85}, ax=ax,
                )
            sns.scatterplot(
                data=base_df, x=x, y=y, size=size, color=self.BASE, s=40 if size is None else None,
                alpha=0.52, edgecolor=bg, linewidth=0.6, legend=False, ax=ax, zorder=3,
            )
            if len(hi_df):
                sns.scatterplot(
                    data=hi_df, x=x, y=y, size=size, color=self.MAIN, s=92 if size is None else None,
                    alpha=0.96, edgecolor=bg, linewidth=1.2, legend=False, ax=ax, zorder=6,
                )
            if hide_auto_labels:
                ax.set_xlabel("")
                ax.set_ylabel("")
            self._style_axis_fonts(ax)
            return ax

        if hue is None:
            if trend and len(df_c) > 1:
                sns.regplot(
                    data=df_c, x=x, y=y, scatter=False, ci=None,
                    color=self.SECOND, line_kws={"linewidth": 1.9, "linestyle": "--", "alpha": 0.85}, ax=ax,
                )
            col = self.MAIN if main else (self.SECOND if second else self.BASE)
            sns.scatterplot(
                data=df_c, x=x, y=y, size=size, color=col, s=56 if size is None else None,
                alpha=0.80, edgecolor=bg, linewidth=0.75, legend=bool(size), ax=ax, zorder=3,
            )
            if size:
                self._expand_ylim_top(ax, 0.16)
                self._style_hue_legend(ax, title="" if size == "_size" else str(size))
            if hide_auto_labels:
                ax.set_xlabel("")
                ax.set_ylabel("")
            self._style_axis_fonts(ax)
            return ax

        if not self._is_cat(df_c[hue]):
            if trend and len(df_c) > 1:
                sns.regplot(
                    data=df_c, x=x, y=y, scatter=False, ci=None,
                    color=self.LABEL, line_kws={"linewidth": 1.8, "linestyle": "--", "alpha": 0.78}, ax=ax,
                )
            sz_max = float(df_c[size].max()) if size and float(df_c[size].max()) > 0 else 1.0
            sz = (df_c[size] / sz_max * 170 + 25) if size else 62
            sc = ax.scatter(
                df_c[x], df_c[y], c=df_c[hue], s=sz, cmap=self._cmap("sequential"),
                alpha=0.90, edgecolors=bg, linewidths=0.75, zorder=4,
            )
            cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.04, pad=0.03)
            cbar.outline.set_visible(False)
            cbar.ax.tick_params(length=0, labelsize=8.5, colors=self.LABEL)
            if hue != "_hue":
                cbar.set_label(str(hue), fontsize=8.8, color=self.LABEL, fontfamily=self.FONT_AXIS)
            if not hide_auto_labels:
                ax.set_xlabel(x)
                ax.set_ylabel(y)
            self._style_axis_fonts(ax)
            return ax

        hues = list(dict.fromkeys(df_c[hue].dropna()))
        cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
        ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 0))

        if trend and len(df_c) > 1:
            sns.regplot(
                data=df_c, x=x, y=y, scatter=False, ci=None,
                color=self.LABEL, line_kws={"linewidth": 1.8, "linestyle": "--", "alpha": 0.72}, ax=ax,
            )

        sz_max = float(df_c[size].max()) if size and float(df_c[size].max()) > 0 else 1.0
        for i, h in enumerate(ordem_plot):
            sub = df_c[df_c[hue] == h]
            col = cmap[h]
            role = self._color_role(col)
            default_sz = 90 if role == "main" else (68 if role == "second" else 40)
            sz = (sub[size] / sz_max * 170 + 25) if size else default_sz
            al = 0.95 if role == "main" else (0.88 if role == "second" else 0.50)
            ax.scatter(
                sub[x], sub[y], color=col, s=sz, alpha=al,
                edgecolors=bg, linewidths=1.1 if role == "main" else 0.7, label=str(h), zorder=3 + i,
            )
        self._expand_ylim_top(ax, 0.16)
        if not hide_auto_labels:
            ax.set_xlabel(x)
            ax.set_ylabel(y)
        self._sort_hue_legend(ax, cmap)
        self._style_axis_fonts(ax)
        return ax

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
    ) -> Axes:
        """Curva editorial com hierarquia de espessura (main 3.2pt > second 2.3pt > base 1.6pt) e rotulos diretos."""
        bg = self._surface_bg(ax)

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
            if x is None or y is None:
                raise ValueError("Quando `data` e um DataFrame, informe `x` e `y`.")
            x_is_dt = self._is_datetime(data[x])
            x_is_cat = (not x_is_dt) and self._is_cat(data[x])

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
                r = (
                    "main"
                    if main is True
                    else ("base" if main is False else ("second" if second is True else (role or "main")))
                )
                self.lineplot(
                    ax, xs, serie.values, role=r, smooth=smooth, area=area,
                    base_area=base_area, label=label, label_dy=label_dy,
                )
            else:
                hues = list(dict.fromkeys(df_l[hue].dropna()))
                cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
                ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 0))
                piv = df_l.pivot_table(
                    index=x, columns=hue, values=y, aggfunc=agg, sort=(not x_is_cat), observed=False
                ).reindex(x_vals)

                piv_vals = piv.to_numpy(dtype=float)
                piv_floor = float(np.nanmin(piv_vals)) if np.any(np.isfinite(piv_vals)) else 0.0
                eff_base_area = base_area if base_area is not None else piv_floor

                finais: list[tuple[float, float, str, str, str]] = []
                for h in ordem_plot:
                    if h not in piv.columns:
                        continue
                    ys = piv[h].dropna()
                    if len(ys) == 0:
                        continue
                    xs_h = np.arange(len(x_vals))[piv[h].notna()] if x_is_cat else ys.index.to_numpy()
                    col = cmap[h]
                    r = "main" if col == self.MAIN else ("second" if col == self.SECOND else "base")
                    self.lineplot(
                        ax, xs_h, ys.values, role=r, smooth=smooth,
                        area=(area and r == "main"), base_area=eff_base_area, label="",
                    )
                    x_end_num = float(mdates.date2num(pd.Timestamp(xs_h[-1]))) if x_is_dt else float(xs_h[-1])
                    dot_s = 50 if r == "main" else (36 if r == "second" else 24)
                    ax.scatter([x_end_num], [ys.values[-1]], color=col, s=dot_s, edgecolors=bg, linewidths=1.2, zorder=6)
                    finais.append((float(ys.values[-1]), x_end_num, str(h), col, r))

                finais.sort(key=lambda t: t[0])
                y_span = (ax.get_ylim()[1] - ax.get_ylim()[0]) or 1.0
                min_gap = y_span * 0.068
                y_pos: list[float] = []
                for y_end, x_end, txt, col, r in finais:
                    y_adj = y_end if not y_pos else max(y_end, y_pos[-1] + min_gap)
                    y_pos.append(y_adj)
                    ax.text(
                        x_end,
                        y_adj,
                        txt,
                        transform=ax.transData + self._pt(ax.figure, 8, 0),
                        fontfamily=self.FONT_LEGEND,
                        color=self.LABEL if r == "base" else col,
                        fontsize=8.3 if r == "base" else 9.0,
                        fontweight="normal" if r == "base" else "bold",
                        alpha=0.82 if r == "base" else 1.0,
                        va="center",
                    )

                self._expand_xlim_right(ax, 0.22)

            if x_is_cat:
                ax.set_xticks(np.arange(len(x_vals)))
                ax.set_xticklabels([str(v) for v in x_vals])
                ax._ep_x_cat_map = {str(v): float(i) for i, v in enumerate(x_vals)}
            ax.set_ylabel(y)
            self._style_axis_fonts(ax)
            return ax

        if x is None:
            y_arr = np.asarray(data, dtype=float)
            x_raw: Any = list(range(len(y_arr)))
        else:
            x_raw = data
            y_arr = np.asarray(x, dtype=float)

        x_is_dt = self._is_datetime(x_raw)
        x_is_cat = (not x_is_dt) and self._is_cat(x_raw)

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
        elif main is True:
            eff_role = "main"
        elif main is False:
            eff_role = "base"
        elif second is True:
            eff_role = "second"
        else:
            eff_role = "main"

        lws = {"main": 3.2, "second": 2.3, "base": 1.6}
        alphas = {"main": 0.98, "second": 0.90, "base": 0.68}
        zorders = {"main": 5, "second": 4, "base": 3}
        col = self._resolve_color(eff_role, self.MAIN)
        lw = lws.get(eff_role, 2.4)
        al = alphas.get(eff_role, 0.92)
        zo = zorders.get(eff_role, 4)

        can_pchip = smooth and len(xa) >= 3 and np.all(np.diff(xa) > 0)
        if can_pchip:
            xs = np.linspace(xa.min(), xa.max(), 300)
            ys = PchipInterpolator(xa, y_arr)(xs)
        else:
            xs, ys = xa, y_arr

        ax.plot(xs, ys, color=col, linewidth=lw, alpha=al, solid_capstyle="round", zorder=zo)
        if area:
            ax.fill_between(
                xs, base_area if base_area is not None else float(y_arr.min()), ys,
                color=col, alpha=0.10, zorder=2,
            )
        if label:
            dot_s = 48 if eff_role == "main" else (34 if eff_role == "second" else 24)
            ax.scatter([xa[-1]], [y_arr[-1]], color=col, s=dot_s, edgecolors=bg, linewidths=1.2, zorder=6)
            ax.text(
                xa[-1],
                y_arr[-1],
                label,
                transform=ax.transData + self._pt(ax.figure, 8, label_dy),
                fontfamily=self.FONT_LEGEND,
                color=self.LABEL if eff_role == "base" else col,
                fontsize=8.3 if eff_role == "base" else 9.0,
                fontweight="normal" if eff_role == "base" else "bold",
                alpha=0.82 if eff_role == "base" else 1.0,
                va="center",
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

        self._style_axis_fonts(ax)
        return ax

    def heatmap(
        self,
        ax: Axes,
        data: Any,
        x: str | None = None,
        y: str | None = None,
        values: str | None = None,
        agg: str = "mean",
        triangular: bool | None = None,
        kind: str = "num",
        decimals: int = 2,
        cmap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        center: float | None = None,
    ) -> Axes:
        """Heatmap editorial com separacao limpa entre celulas e leitura imediata dos extremos."""
        bg = self._surface_bg(ax)

        if x is not None and y is not None and isinstance(data, pd.DataFrame):
            if values is None:
                df_mat = pd.crosstab(data[y], data[x])
                decimals = 0 if decimals == 2 else decimals
            else:
                df_mat = data.pivot_table(index=y, columns=x, values=values, aggfunc=agg, observed=False)
        elif isinstance(data, pd.DataFrame):
            df_mat = data
        else:
            df_mat = pd.DataFrame(np.asarray(data, dtype=float))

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

        if kind == "num" and not self.pt_br:
            d = max(0, min(int(decimals), 6))
            annot_arg: Any = True
            fmt_arg = f".{d}f"
            max_len = max(len(f"{v:.{d}f}") for v in finite) if finite.size else 4
        else:
            fixed_fmt = kind == "num"
            map_fn = getattr(df_mat, "map", None) or df_mat.applymap
            annot_arg = map_fn(lambda v: self._fmt_num(float(v), kind=kind, decimals=decimals, fixed=fixed_fmt))
            fmt_arg = ""
            max_len = max(len(str(v)) for v in annot_arg.to_numpy().ravel()) if annot_arg.size else 4

        hm_size = 9.4 if max_len <= 5 else (8.2 if max_len <= 7 else 6.8)
        use_square = max_len <= 6

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The set_bad function will be deprecated", module="seaborn")
            sns.heatmap(
                df_mat,
                mask=mask,
                annot=annot_arg,
                fmt=fmt_arg,
                cmap=self._cmap(cm_kind),
                vmin=vmin,
                vmax=vmax,
                center=center,
                square=use_square,
                linewidths=3.2,
                linecolor=bg,
                cbar=False,
                annot_kws={"size": hm_size, "weight": "bold", "family": self.FONT_LEGEND},
                ax=ax,
            )
        ax.set_aspect("equal" if use_square else "auto", anchor="W")
        ax.set_xticklabels([str(c) for c in df_mat.columns], rotation=25, ha="right", color=self.TEXT, fontsize=8.8, fontfamily=self.FONT_AXIS)
        ax.set_yticklabels([str(r) for r in df_mat.index], rotation=0, color=self.TEXT, fontsize=8.8, fontfamily=self.FONT_AXIS)
        ax.set_xlabel("")
        ax.set_ylabel("")
        return ax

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
        center_text: str = "",
        center_sub: str = "",
        kind: str = "pct",
        decimals: int = 1,
        width: float = 0.36,
    ) -> Axes:
        """Grafico de rosca editorial com destaque de opacidade, rotulos diretos e numero central."""
        bg = self._surface_bg(ax)

        if data is None:
            if x is not None and y is not None:
                cats, vals = list(x), np.asarray(y, dtype=float)
            elif x is not None:
                counts = pd.Series(x).value_counts()
                cats, vals = list(counts.index), counts.to_numpy(dtype=float)
            else:
                raise ValueError("Informe `data` ou `x`/`y` para `donut`.")
        elif isinstance(data, pd.Series) and x is None and y is None:
            counts = data.value_counts()
            cats = list(order) if order is not None else list(counts.index)
            vals = np.asarray([counts.get(k, 0) for k in cats], dtype=float)
        elif isinstance(data, pd.DataFrame):
            if x is None:
                raise ValueError("Quando `data` e um DataFrame, informe `x` (e opcionalmente `y`).")
            if y is None:
                counts = data[x].value_counts()
                cats = list(order) if order is not None else list(counts.index)
                vals = np.asarray([counts.get(k, 0) for k in cats], dtype=float)
            else:
                grp = data.groupby(x, observed=False)[y].sum()
                cats = list(order) if order is not None else list(grp.index)
                vals = np.asarray([grp.get(k, 0) for k in cats], dtype=float)
        else:
            cats = list(data)
            vals = np.asarray(x if x is not None else y, dtype=float)

        if order is not None and not isinstance(data, (pd.DataFrame, pd.Series)):
            val_map = dict(zip(cats, vals))
            cats = list(order)
            vals = np.asarray([val_map.get(k, 0.0) for k in cats], dtype=float)

        vals = np.maximum(vals, 0.0)
        total = float(vals.sum())
        if total <= 0:
            raise ValueError("Os valores para `donut` devem ter soma positiva.")

        cmap = self._palette_map(cats, main=main, second=second, auto_cycle=True)
        cols = [cmap[c] for c in cats]

        wedges, _ = ax.pie(
            vals,
            colors=cols,
            startangle=90,
            counterclock=False,
            wedgeprops={"width": width, "edgecolor": bg, "linewidth": 2.6},
            radius=1.0,
        )

        # Hierarquia visual nas fatias: destaque solido, base mais leve
        for wedge, col in zip(wedges, cols):
            role = self._color_role(col)
            wedge.set_alpha(0.98 if role == "main" else (0.90 if role == "second" else 0.60))

        for wedge, cat, val, col in zip(wedges, cats, vals, cols):
            pct = (val / total) * 100.0
            if pct < 2.0:
                continue
            ang = 0.5 * (wedge.theta1 + wedge.theta2)
            rad = np.deg2rad(ang)
            x_edge, y_edge = np.cos(rad), np.sin(rad)
            x_lbl, y_lbl = 1.19 * x_edge, 1.19 * y_edge
            ha = "left" if x_edge >= 0 else "right"
            role = self._color_role(col)
            is_hi = role != "base"
            val_str = self._fmt_num(pct if kind == "pct" else val, kind=kind, decimals=decimals)
            ax.annotate(
                f"{cat}\n{val_str}",
                xy=(0.98 * x_edge, 0.98 * y_edge),
                xytext=(x_lbl, y_lbl),
                ha=ha,
                va="center",
                fontfamily=self.FONT_LEGEND,
                fontsize=9.1 if is_hi else 8.2,
                fontweight="bold" if is_hi else "normal",
                color=col if is_hi else self.LABEL,
                alpha=1.0 if is_hi else 0.85,
                arrowprops=dict(arrowstyle="-", color=self.LINE, lw=1.0),
            )

        if center_text:
            y_c = 0.08 if center_sub else 0.0
            ax.text(
                0, y_c, str(center_text),
                ha="center", va="center",
                fontfamily=self.FONT_TITLE, fontsize=16.5, fontweight="bold", color=self.TEXT,
            )
        if center_sub:
            ax.text(
                0, -0.16, str(center_sub),
                ha="center", va="center",
                fontfamily=self.FONT_SUBTITLE, fontsize=8.4, color=self.LABEL,
            )

        ax.set_aspect("equal")
        ax.set_xlim(-1.58, 1.58)
        ax.set_ylim(-1.35, 1.35)
        ax.set_xticks([])
        ax.set_yticks([])
        return ax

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
        kind: str | None = None,
        decimals: int = 2,
        rounded: bool = True,
        radius: float | None = None,
    ) -> Axes:
        """Cria um card editorial de metrica (Big Number + rotulo + variacao) para boards."""
        ax._ep_is_card_panel = True
        spec = dict(
            value=value,
            label=label,
            delta=delta,
            delta_color=delta_color,
            subtitle=subtitle,
            color=color,
            kind=kind,
            decimals=decimals,
            rounded=bool(rounded),
            radius=self.radius if radius is None else float(radius),
        )
        ax._ep_card_spec = spec
        self._draw_metric_card(ax, **spec)
        return ax
