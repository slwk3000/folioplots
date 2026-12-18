"""figure.py - Classe `FigureManager` (`fp.figure`): configuracoes da instancia, criacao de figuras/boards e exportacao."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .layout import create_board, create_single_figure

if TYPE_CHECKING:
    from .core import FolioPlots


class FigureManager:
    """Gerencia configuracoes visuais da instancia, criacao de `figure`/`board` e ciclo de vida (`show`/`save`/`close`).

    Pode ser chamada diretamente (`fig, ax = fp.figure()`) ou usada como namespace organizado:
    - `fp.figure()` / `fp.figure.single()` -> cria figura unica `(fig, ax)`
    - `fp.figure.board(...)` -> cria board multi-painel `(fig, axes)`
    - `fp.figure.header(fig, ...)` -> cabecalho geral do board
    - `fp.figure.save(fig, path)` / `fp.figure.show(fig)` / `fp.figure.close(fig)`
    - `fp.figure.config` -> resumo das configuracoes ativas (preset, cores, fontes, dpi, textura, bordas)
    """

    def __init__(self, ctx: FolioPlots) -> None:
        self._ctx = ctx

    def __repr__(self) -> str:
        return (
            f"FigureManager(preset={self.preset!r}, dpi={self.dpi}, "
            f"rounded={self.rounded}, texture={self.texture}, pt_br={self.pt_br})"
        )

    # ------------------------------------------------------------------
    # Propriedades de configuracao da instancia
    # ------------------------------------------------------------------

    @property
    def preset(self) -> str:
        return self._ctx.preset

    @property
    def colors(self) -> dict[str, str]:
        return dict(self._ctx.colors)

    @property
    def fonts(self) -> dict[str, str]:
        return dict(self._ctx.fonts)

    @property
    def style(self) -> dict[str, Any]:
        return dict(self._ctx.style)

    @property
    def dpi(self) -> int:
        return self._ctx.dpi

    @property
    def save_dpi(self) -> int:
        return self._ctx.save_dpi

    @property
    def rounded(self) -> bool:
        return self._ctx.rounded

    @property
    def radius(self) -> float:
        return self._ctx.radius

    @property
    def texture(self) -> bool:
        return self._ctx.texture

    @property
    def pt_br(self) -> bool:
        return self._ctx.pt_br

    @property
    def config(self) -> dict[str, Any]:
        """Retorna um dicionario completo com a configuracao atual desta instancia."""
        return {
            "preset": self._ctx.preset,
            "colors": dict(self._ctx.colors),
            "series": list(self._ctx.series),
            "fonts": dict(self._ctx.fonts),
            "style": dict(self._ctx.style),
            "rounded": self._ctx.rounded,
            "radius": self._ctx.radius,
            "texture": self._ctx.texture,
            "pt_br": self._ctx.pt_br,
            "dpi": self._ctx.dpi,
            "save_dpi": self._ctx.save_dpi,
        }

    def apply_theme(self) -> FolioPlots:
        """Aplica os parametros visuais desta instancia ao matplotlib global."""
        plt.rcParams.update(self._ctx._rc_params)
        return self._ctx

    # ------------------------------------------------------------------
    # Criacao de figuras e boards
    # ------------------------------------------------------------------

    def __call__(
        self,
        figsize: tuple[float, float] | None = None,
        *,
        rounded: bool | None = None,
        radius: float | None = None,
        dpi: int | None = None,
    ) -> tuple[Figure, Axes]:
        """Atalho direto: `fig, ax = fp.figure(...)` cria uma figura unica."""
        return self.single(figsize=figsize, rounded=rounded, radius=radius, dpi=dpi)

    def single(
        self,
        figsize: tuple[float, float] | None = None,
        *,
        rounded: bool | None = None,
        radius: float | None = None,
        dpi: int | None = None,
    ) -> tuple[Figure, Axes]:
        """Cria uma figura unica estilizada conforme o preset (para varios paineis, use `board`)."""
        use_rounded = self._ctx.rounded if rounded is None else bool(rounded)
        use_radius = self._ctx.radius if radius is None else float(radius)
        fig, ax = create_single_figure(
            figsize=figsize,
            rounded=use_rounded,
            radius=use_radius,
            dpi=int(dpi) if dpi is not None else self._ctx.dpi,
            colors=self._ctx.colors,
            rc_params=self._ctx._rc_params,
            style=self._ctx.style,
            texture=self._ctx.texture,
        )
        if use_rounded or (self._ctx.texture and self._ctx.style.get("paper_texture")):
            self._ctx.elements._mark_chrome_dirty(fig)
        return fig, ax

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
        """Monta boards multi-painel com espacamento amplo padrao."""
        use_rounded = self._ctx.rounded if rounded is None else bool(rounded)
        use_radius = self._ctx.radius if radius is None else float(radius)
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
            dpi=int(dpi) if dpi is not None else self._ctx.dpi,
            colors=self._ctx.colors,
            rc_params=self._ctx._rc_params,
            style=self._ctx.style,
            texture=self._ctx.texture,
        )
        if has_bh:
            self.header(fig, title=title, subtitle=subtitle, kicker=kicker, divider=divider)
        elif use_rounded or (self._ctx.texture and self._ctx.style.get("paper_texture")):
            self._ctx.elements._mark_chrome_dirty(fig)
        return fig, axes

    def header(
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
        self._ctx.elements.board_header(
            fig, title=title, subtitle=subtitle, kicker=kicker,
            divider=divider, pad=pad, titlesize=titlesize,
        )

    # ------------------------------------------------------------------
    # Ciclo de vida: exibir, exportar, fechar
    # ------------------------------------------------------------------

    def show(self, fig: Figure | Axes | None = None) -> None:
        """Finaliza alinhamento de cards, cabecalhos, textura e rodape e exibe a figura."""
        target = (
            self._ctx._resolve_figure(fig)
            if fig is not None
            else (plt.gcf() if plt.get_fignums() else None)
        )
        if target is not None and getattr(target, "_ep_chrome_dirty", True):
            self._ctx.elements._refresh_board_chrome(target)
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
        """Exporta a figura em resolucao maxima com alinhamento e margens ajustadas."""
        target_fig = self._ctx._resolve_figure(fig)
        out_path = Path(path)
        if out_path.parent and str(out_path.parent) not in ("", "."):
            out_path.parent.mkdir(parents=True, exist_ok=True)
        if getattr(target_fig, "_ep_chrome_dirty", True):
            self._ctx.elements._refresh_board_chrome(target_fig)
        target_fig.savefig(
            out_path,
            dpi=int(dpi) if dpi is not None else self._ctx.save_dpi,
            bbox_inches="tight",
            pad_inches=0.28,
            facecolor="none" if transparent else self._ctx.BACK,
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
            plt.close(self._ctx._resolve_figure(fig))
