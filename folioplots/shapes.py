"""shapes.py - Geometria de cantos continuos estilo Apple (G2 squircle) e proporcoes harmonicas de design."""

from __future__ import annotations

import math
from typing import Any

import matplotlib.transforms as mtransforms
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

# Padrao Apple HIG / iOS CALayerCornerCurve.continuous (~60% corner smoothing)
APPLE_SMOOTHING = 0.60
_CIRCULAR_K = 0.5522847498


def proportional_radius(
    target: float,
    width: float,
    height: float,
    *,
    role: str = "card",
) -> float:
    """Calcula raio proporcional harmonico respeitando as dimensoes fisicas do elemento.

    Garante que barras finas nao virem pilulas exageradas e cards/paineis mantenham
    hierarquia concentrica consistente (painel > card > tile/caixa > barra > pilula).
    """
    short_side = min(width, height)
    long_side = max(width, height)
    if target <= 0.0 or short_side <= 0.0:
        return 0.0

    r = float(target)
    if role == "panel":
        return min(r, short_side * 0.16)
    if role == "card":
        return min(r, short_side * 0.20)
    if role == "bar":
        return min(r, short_side * 0.34, long_side * 0.44)
    if role == "gantt":
        return min(r, short_side * 0.38, long_side * 0.42)
    if role == "tile":
        return min(r, short_side * 0.18)
    if role == "pill":
        return short_side * 0.50
    if role == "box":
        return min(r, short_side * 0.22)
    return min(r, short_side * 0.48)


def _corner_reach_factor(smooth: float) -> float:
    """Retorna p/r para canto G2 continuo em funcao do fator `smooth` em [0, 1]."""
    if smooth <= 0.015:
        return 1.0
    phi = (math.pi * 0.25) * smooth
    half_phi = phi * 0.5
    sin_p = math.sin(phi)
    cos_p = math.cos(phi)
    tan_hp = math.tan(half_phi)
    x_int = 1.0 - sin_p + tan_hp * cos_p
    # L2 = tan(phi/2); d1 = 3 * L2^2 / (2 * sin(phi)) garante k(1) == 1/r exato
    d1 = 1.5 * (tan_hp * tan_hp) / max(sin_p, 1e-9)
    return x_int + 4.0 * d1


def _solve_smooth_for_avail(r: float, avail: float, max_smooth: float) -> float:
    """Ajusta `smooth` suavemente para baixo quando o lado disponivel e menor que `p`."""
    if max_smooth <= 0.015 or r <= 0.0:
        return 0.0
    max_ratio = avail / r
    if max_ratio <= 1.02:
        return 0.0
    if _corner_reach_factor(max_smooth) <= max_ratio:
        return max_smooth
    # Busca binaria rapida (8 iteracoes -> precisao < 0.003)
    lo, hi = 0.0, max_smooth
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        if _corner_reach_factor(mid) <= max_ratio:
            lo = mid
        else:
            hi = mid
    return lo if lo > 0.02 else 0.0


def _append_corner(
    verts: list[tuple[float, float]],
    codes: list[int],
    *,
    vx: float,
    vy: float,
    ex: float,
    ey: float,
    ox: float,
    oy: float,
    r: float,
    avail_in: float,
    avail_out: float,
    smoothing: float,
) -> tuple[float, float]:
    """Adiciona um canto G2 continuo estilo Apple ao path.

    Parametros:
    - `(vx, vy)`: vertice da quina do retangulo.
    - `(ex, ey)`: vetor unitario apontando DO vertice PARA a aresta de entrada (de onde viemos).
    - `(ox, oy)`: vetor unitario apontando DO vertice PARA a aresta de saida (para onde vamos).
    """
    if r <= 1e-6:
        verts.append((vx, vy))
        codes.append(MplPath.LINETO)
        return (vx, vy)

    s_eff = _solve_smooth_for_avail(r, min(avail_in, avail_out), smoothing)

    def _pt(u: float, v: float) -> tuple[float, float]:
        return (vx + u * ex + v * ox, vy + u * ey + v * oy)

    if s_eff <= 0.02:
        # Limite circular puro (ex.: pilulas/capsulas onde r == altura/2)
        k = _CIRCULAR_K
        verts.append(_pt(r, 0.0))
        codes.append(MplPath.LINETO)
        verts.extend([
            _pt(r * (1.0 - k), 0.0),
            _pt(0.0, r * (1.0 - k)),
            _pt(0.0, r),
        ])
        codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
        return _pt(0.0, r)

    phi = (math.pi * 0.25) * s_eff
    sin_p = math.sin(phi)
    cos_p = math.cos(phi)
    tan_hp = math.tan(phi * 0.5)

    # Ponto A (inicio do arco circular central) e B (fim do arco, espelho de A)
    ax_l = r * (1.0 - sin_p)
    ay_l = r * (1.0 - cos_p)
    bx_l = ay_l
    by_l = ax_l

    # Intersecao da tangente em A com a aresta de entrada (v = 0)
    x_int = r * (1.0 - sin_p + tan_hp * cos_p)
    d1 = r * 1.5 * (tan_hp * tan_hp) / max(sin_p, 1e-9)
    p = min(x_int + 4.0 * d1, avail_in, avail_out)
    p_mid = min(x_int + d1, p)

    # Arco circular central cobrindo angulo delta = pi/2 - 2*phi
    delta = (math.pi * 0.5) - 2.0 * phi
    k_arc = (4.0 / 3.0) * math.tan(delta * 0.25) * r

    # 1. Ponto inicial da curva na aresta de entrada
    verts.append(_pt(p, 0.0))
    codes.append(MplPath.LINETO)

    # 2. Curva cubica de entrada (k=0 na reta -> k=1/r exato no encontro com o arco)
    verts.extend([
        _pt(p_mid, 0.0),
        _pt(x_int, 0.0),
        _pt(ax_l, ay_l),
    ])
    codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])

    # 3. Arco circular central de curvatura constante 1/r
    verts.extend([
        _pt(ax_l - k_arc * cos_p, ay_l + k_arc * sin_p),
        _pt(bx_l + k_arc * sin_p, by_l - k_arc * cos_p),
        _pt(bx_l, by_l),
    ])
    codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])

    # 4. Curva cubica de saida (k=1/r -> k=0 na reta de saida)
    verts.extend([
        _pt(0.0, x_int),
        _pt(0.0, p_mid),
        _pt(0.0, p),
    ])
    codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    return _pt(0.0, p)


def build_continuous_rounded_path(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radii: float | tuple[float, float, float, float],
    *,
    smoothing: float = APPLE_SMOOTHING,
) -> MplPath:
    """Constroi `matplotlib.path.Path` com cantos continuos estilo Apple (G2 squircle).

    Coordenadas `(x0, y0, x1, y1)` devem estar em espaco isotropico (pixels ou polegadas)
    para garantir simetria perfeita sem achatamento.
    `radii`: escalar ou tupla `(r_bl, r_br, r_tr, r_tl)`.
    """
    pw = x1 - x0
    ph = y1 - y0
    if pw <= 0.0 or ph <= 0.0:
        verts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
        return MplPath(verts, codes)

    if isinstance(radii, (int, float)):
        rv = max(0.0, float(radii))
        r_bl = r_br = r_tr = r_tl = rv
    else:
        r_bl, r_br, r_tr, r_tl = (max(0.0, float(v)) for v in radii)

    # Normaliza raios para nunca excederem os comprimentos das arestas compartilhadas
    def _cap_pair(ra: float, rb: float, length: float) -> tuple[float, float]:
        s = ra + rb
        if s > length and s > 0.0:
            scale = length / s
            return ra * scale, rb * scale
        return ra, rb

    r_bl, r_br = _cap_pair(r_bl, r_br, pw)
    r_tl, r_tr = _cap_pair(r_tl, r_tr, pw)
    r_bl, r_tl = _cap_pair(r_bl, r_tl, ph)
    r_br, r_tr = _cap_pair(r_br, r_tr, ph)

    if max(r_bl, r_br, r_tr, r_tl) <= 1e-6:
        verts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
        return MplPath(verts, codes)

    # Espaco disponivel em cada aresta para o alcance estendido `p` de cada canto
    def _avail(r_self: float, r_other: float, length: float) -> float:
        if r_self <= 0.0:
            return 0.0
        if r_other <= 0.0:
            return length
        return length * (r_self / (r_self + r_other))

    bot_bl = _avail(r_bl, r_br, pw)
    bot_br = _avail(r_br, r_bl, pw)
    top_tl = _avail(r_tl, r_tr, pw)
    top_tr = _avail(r_tr, r_tl, pw)
    left_bl = _avail(r_bl, r_tl, ph)
    left_tl = _avail(r_tl, r_bl, ph)
    right_br = _avail(r_br, r_tr, ph)
    right_tr = _avail(r_tr, r_br, ph)

    # Ponto seguro na aresta inferior entre o fim do canto BL e o inicio do canto BR
    if r_bl > 0.0 and r_br > 0.0:
        start_x = x0 + pw * (r_bl / (r_bl + r_br))
    elif r_bl > 0.0:
        start_x = x1
    elif r_br > 0.0:
        start_x = x0
    else:
        start_x = x0 + pw * 0.5

    verts: list[tuple[float, float]] = [(start_x, y0)]
    codes: list[int] = [MplPath.MOVETO]

    # Sentido anti-horario: BR -> TR -> TL -> BL
    _append_corner(
        verts, codes,
        vx=x1, vy=y0, ex=-1.0, ey=0.0, ox=0.0, oy=1.0,
        r=r_br, avail_in=bot_br, avail_out=right_br, smoothing=smoothing,
    )
    _append_corner(
        verts, codes,
        vx=x1, vy=y1, ex=0.0, ey=-1.0, ox=-1.0, oy=0.0,
        r=r_tr, avail_in=right_tr, avail_out=top_tr, smoothing=smoothing,
    )
    _append_corner(
        verts, codes,
        vx=x0, vy=y1, ex=1.0, ey=0.0, ox=0.0, oy=-1.0,
        r=r_tl, avail_in=top_tl, avail_out=left_tl, smoothing=smoothing,
    )
    _append_corner(
        verts, codes,
        vx=x0, vy=y0, ex=0.0, ey=1.0, ox=1.0, oy=0.0,
        r=r_bl, avail_in=left_bl, avail_out=bot_bl, smoothing=smoothing,
    )

    verts.append((start_x, y0))
    codes.append(MplPath.CLOSEPOLY)
    return MplPath(verts, codes)


def make_inch_squircle_patch(
    x0_in: float,
    y0_in: float,
    w_in: float,
    h_in: float,
    radius_pt: float,
    *,
    role: str = "card",
    smoothing: float = APPLE_SMOOTHING,
    **patch_kwargs: Any,
) -> PathPatch:
    """Cria `PathPatch` em polegadas fisicas com cantos continuos estilo Apple."""
    r_in = proportional_radius(float(radius_pt) / 72.0, w_in, h_in, role=role)
    path = build_continuous_rounded_path(
        x0_in, y0_in, x0_in + w_in, y0_in + h_in, r_in, smoothing=smoothing,
    )
    return PathPatch(path, **patch_kwargs)


class ContinuousRoundedRect(Rectangle):
    """Retangulo em coordenadas de dados cujos cantos sao desenhados em pixels fisicos (Apple G2 squircle).

    Por calcular o path em display pixels no momento do `draw()`, os cantos permanecem
    100% simetricos e proporcionais em qualquer proporcao de tela, zoom ou DPI — sem distorcao.
    """

    def __init__(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        *,
        orient: str = "v",
        radius_pt: float = 5.0,
        round_all: bool = False,
        role: str = "bar",
        smoothing: float = APPLE_SMOOTHING,
        **kwargs: Any,
    ) -> None:
        super().__init__(xy, width, height, **kwargs)
        self._ep_orient = orient
        self._ep_radius_pt = max(0.0, float(radius_pt))
        self._ep_round_all = bool(round_all)
        self._ep_role = str(role)
        self._ep_smoothing = float(smoothing)

    def _build_display_path(self, x0: float, y0: float, x1: float, y1: float, r_px: float) -> MplPath:
        pw = x1 - x0
        ph = y1 - y0
        r = proportional_radius(r_px, pw, ph, role=self._ep_role)
        if r <= 0.35:
            verts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
            codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
            return MplPath(verts, codes)

        if self._ep_round_all:
            radii: tuple[float, float, float, float] = (r, r, r, r)
        elif self._ep_orient == "v":
            if self.get_height() >= 0:
                radii = (0.0, 0.0, r, r)
            else:
                radii = (r, r, 0.0, 0.0)
        else:
            if self.get_width() >= 0:
                radii = (0.0, r, r, 0.0)
            else:
                radii = (r, 0.0, 0.0, r)

        return build_continuous_rounded_path(x0, y0, x1, y1, radii, smoothing=self._ep_smoothing)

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
        ls = self.get_linestyle()
        if ls not in ("solid", "-", "None", "none", None):
            gc.set_dashes(*self._dash_pattern)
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
