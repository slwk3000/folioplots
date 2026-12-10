"""theme.py - Padrao visual editorial embutido, cores/fontes opcionais e alta resolucao."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import matplotlib.font_manager as fm
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

DEFAULT_COLORS: dict[str, str] = {
    "main": "#DA3D2F",     # Destaque principal (vermelho editorial)
    "second": "#3580AC",   # Destaque secundario (azul editorial)
    "base": "#B8B1A3",     # Serie neutra / contexto
    "line": "#DFD6C3",     # Grades, divisores e bordas sutis
    "back": "#EEE5D3",     # Fundo principal
    "card": "#F5EFE4",     # Fundo de cards e paineis arredondados
    "neutral": "#DDD8CD",  # Ponto neutro / zero no heatmap
    "text": "#2E2B28",     # Titulos e texto de alto contraste
    "label": "#605C57",    # Subtitulos, eixos, legendas e rodape
}

DEFAULT_FONTS: dict[str, list[str]] = {
    "title": ["Georgia", "DejaVu Serif", "Times New Roman", "serif"],
    "subtitle": ["Lato", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans", "sans-serif"],
    "legend": ["Lato", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans", "sans-serif"],
    "axis": ["Lato", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans", "sans-serif"],
}

_GENERIC_FAMILIES = {"serif", "sans-serif", "monospace", "cursive", "fantasy"}
_AVAILABLE_FONTS_CACHE: dict[str, str] | None = None


def _get_available_fonts() -> dict[str, str]:
    """Mapeia nomes de fontes instaladas em minusculas para o nome oficial."""
    global _AVAILABLE_FONTS_CACHE
    if _AVAILABLE_FONTS_CACHE is None:
        font_map: dict[str, str] = {}
        for entry in fm.fontManager.ttflist:
            key = entry.name.strip().lower()
            if key and key not in font_map:
                font_map[key] = entry.name
        _AVAILABLE_FONTS_CACHE = font_map
    return _AVAILABLE_FONTS_CACHE


def resolve_font(spec: str | Sequence[str] | None, fallback: str = "DejaVu Sans") -> str:
    """Resolve uma fonte (ou lista de fallbacks) para uma fonte instalada sem gerar warnings."""
    if spec is None:
        return fallback
    candidates = [spec] if isinstance(spec, str) else list(spec)
    installed = _get_available_fonts()
    for raw in candidates:
        if not isinstance(raw, str):
            continue
        name = raw.strip()
        if not name:
            continue
        low = name.lower()
        if low in _GENERIC_FAMILIES:
            return low
        if low in installed:
            return installed[low]
    return fallback


def build_font_fallback_list(primary: str, defaults: Sequence[str]) -> list[str]:
    """Cria lista ordenada e sem duplicatas para rcParams."""
    result: list[str] = []
    for item in [primary, *defaults]:
        if item and item not in result:
            result.append(item)
    return result


def validate_color(value: Any, name: str) -> str:
    """Valida e normaliza uma cor matplotlib para hexadecimal."""
    try:
        return to_hex(value, keep_alpha=False).upper()
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Cor invalida para `{name}`: {value!r}") from exc


def relative_luminance(color: Any) -> float:
    """Calcula a luminancia relativa perceptual (0 = preto, 1 = branco)."""
    r, g, b = to_rgb(color)

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def blend_colors(color_a: str, color_b: str, weight_a: float = 0.5) -> str:
    """Interpola linearmente duas cores em RGB."""
    ra, ga, ba = to_rgb(color_a)
    rb, gb, bb = to_rgb(color_b)
    w = max(0.0, min(1.0, float(weight_a)))
    rgb = (ra * w + rb * (1.0 - w), ga * w + gb * (1.0 - w), ba * w + bb * (1.0 - w))
    return to_hex(rgb, keep_alpha=False).upper()


def build_palette(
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
) -> tuple[dict[str, str], bool]:
    """Parte exatamente das cores padrao e substitui apenas o que o usuario passar."""
    palette = dict(DEFAULT_COLORS)
    overrides = {
        "main": main,
        "second": second,
        "base": base,
        "line": line,
        "back": back,
        "card": card,
        "neutral": neutral,
        "text": text,
        "label": label,
    }
    for key, val in overrides.items():
        if val is not None:
            palette[key] = validate_color(val, key)

    return palette, (line is not None)


def build_fonts(
    *,
    font: str | Sequence[str] | None = None,
    font_title: str | Sequence[str] | None = None,
    font_subtitle: str | Sequence[str] | None = None,
    font_legend: str | Sequence[str] | None = None,
    font_axis: str | Sequence[str] | None = None,
) -> dict[str, str]:
    """Resolve as fontes de cada elemento editorial."""
    base_sans = resolve_font(font if font is not None else DEFAULT_FONTS["axis"], fallback="DejaVu Sans")
    base_title = resolve_font(font if font is not None else DEFAULT_FONTS["title"], fallback="DejaVu Serif")

    return {
        "title": resolve_font(font_title, fallback=base_title) if font_title is not None else base_title,
        "subtitle": resolve_font(font_subtitle, fallback=base_sans) if font_subtitle is not None else base_sans,
        "legend": resolve_font(font_legend, fallback=base_sans) if font_legend is not None else base_sans,
        "axis": resolve_font(font_axis, fallback=base_sans) if font_axis is not None else base_sans,
    }


def build_colormaps(colors: Mapping[str, str]) -> dict[str, LinearSegmentedColormap]:
    """Cria colormaps sequencial e divergente usando main, second e neutral atuais."""
    neutral = colors["neutral"]
    main = colors["main"]
    second = colors["second"]

    mid_main = blend_colors(neutral, main, 0.50)
    mid_second = blend_colors(neutral, second, 0.50)

    return {
        "sequential": LinearSegmentedColormap.from_list("ep_seq", [neutral, mid_main, main]),
        "diverging": LinearSegmentedColormap.from_list("ep_div", [second, mid_second, neutral, mid_main, main]),
    }


def build_rc_params(colors: Mapping[str, str], fonts: Mapping[str, str], dpi: int, save_dpi: int) -> dict[str, Any]:
    """Monta o dicionario completo de rcParams editoriais em resolucao maxima."""
    sans_list = build_font_fallback_list(fonts["axis"], ["Lato", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"])
    serif_list = build_font_fallback_list(fonts["title"], ["Georgia", "DejaVu Serif", "Times New Roman"])

    return {
        "figure.dpi": int(dpi),
        "savefig.dpi": int(save_dpi),
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.28,
        "savefig.facecolor": colors["back"],
        "figure.facecolor": colors["back"],
        "axes.facecolor": colors["back"],
        "text.color": colors["text"],
        "text.parse_math": False,
        "axes.labelcolor": colors["label"],
        "xtick.color": colors["label"],
        "ytick.color": colors["label"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "grid.color": colors["line"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.72,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 9,
        "ytick.major.pad": 9,
        "font.family": "sans-serif",
        "font.sans-serif": sans_list,
        "font.serif": serif_list,
        "axes.titlesize": 16.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 16,
        "axes.labelsize": 9.2,
        "axes.labelpad": 11,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 2.4,
        "lines.antialiased": True,
        "patch.antialiased": True,
        "text.antialiased": True,
        "path.simplify": False,
        "axes.prop_cycle": cycler("color", [colors["base"], colors["main"], colors["second"], colors["label"]]),
    }
