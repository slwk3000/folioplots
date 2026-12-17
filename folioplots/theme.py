"""theme.py - Presets visuais (times, blue, ml, amil, amil-dark), cores/fontes opcionais e alta resolucao."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import matplotlib.font_manager as fm
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

DEFAULT_PRESET: str = "times"

PRESETS: dict[str, dict[str, Any]] = {
    "times": {
        "description": "Editorial de jornal em papel quente, tipografia serifada elegante e hierarquia de tinta.",
        "colors": {
            "main": "#C83E2B",     # Vermelho editorial classico (destaque principal)
            "second": "#2A5C8A",   # Azul tinta editorial (comparacao secundaria)
            "base": "#ABA396",     # Pedra quente de jornal (contexto silencioso)
            "line": "#DDD5C7",     # Fios de grade e divisorias finas
            "back": "#F4EFE6",     # Papel jornal creme quente
            "card": "#FAF7F1",     # Superficie clara de cartoes editoriais
            "neutral": "#E8E1D5",  # Centro neutro para heatmaps divergentes
            "text": "#1D1B18",     # Tinta preta editorial de alto contraste
            "label": "#5E5951",    # Cinza grafite quente para eixos, subtitulos e rodape
            "pos": "#2E7D5B",      # Verde editorial para subida / variacao positiva
            "neg": "#C83E2B",      # Vermelho editorial para queda / variacao negativa
        },
        "series": [
            "#C83E2B",  # Vermelho editorial
            "#2A5C8A",  # Azul tinta
            "#D4812A",  # Ocre queimado
            "#528265",  # Verde salvia
            "#7B6891",  # Ameixa suave
            "#826D5E",  # Sepia quente
        ],
        "fonts": {
            "title": ["Georgia", "Charter", "PT Serif", "Times New Roman", "DejaVu Serif", "serif"],
            "subtitle": ["Georgia", "PT Serif", "Charter", "Times New Roman", "DejaVu Serif", "serif"],
            "legend": ["PT Serif", "Georgia", "Charter", "Times New Roman", "DejaVu Serif", "serif"],
            "axis": ["PT Serif", "Georgia", "Charter", "Times New Roman", "DejaVu Serif", "serif"],
        },
        "style": {
            "preset": "times",
            "is_dark": False,
            "spines": ("bottom",),
            "spine_color_key": "label",
            "spine_alpha": 0.55,
            "spine_linewidth": 0.85,
            "tick_length": 3.0,
            "tick_width": 0.75,
            "grid_linestyle": "-",
            "grid_linewidth": 0.58,
            "grid_alpha": 0.78,
            "minor_grid": False,
            "sheet_frame": False,
            "paper_texture": "newsprint",
            "bar_style": "editorial",
            "line_glow": False,
            "line_marker_style": "dot",
            "header_style": "editorial",
            "subtitle_italic": True,
            "card_style": "editorial",
            "card_rounded_default": True,
            "kicker_uppercase": True,
            "footer_rule": True,
        },
    },
    "blue": {
        "description": "Papel de engenharia (blueprint cianotipo) com fundo azul tecnico, grade milimetrada e elementos em branco.",
        "colors": {
            "main": "#FFFFFF",     # Branco tecnico puro de desenho
            "second": "#8AD8FF",   # Ciano gelo de cota secundaria
            "base": "#6C9EE0",     # Azul aco tecnico para contexto
            "line": "#3D73CC",     # Grade milimetrada cianotipo
            "back": "#1448A8",     # Azul blueprint classico de engenharia
            "card": "#1952B8",     # Painel tecnico levemente elevado
            "neutral": "#275DB8",  # Ponto medio cianotipo
            "text": "#FFFFFF",     # Titulos e numeros em branco puro
            "label": "#C8E0FF",    # Branco azulado suave para eixos e notas tecnicas
            "pos": "#6EE7B7",      # Menta tecnica para subida / variacao positiva
            "neg": "#FF8A8A",      # Coral tecnico para queda / variacao negativa
        },
        "series": [
            "#FFFFFF",  # Branco puro
            "#8AD8FF",  # Ciano gelo
            "#CBEAFF",  # Azul gelo claro
            "#6BB4F0",  # Azul tecnico medio
            "#E6F4FF",  # Branco azulado
            "#6C9EE0",  # Azul aco
        ],
        "fonts": {
            "title": ["Avenir Next", "Futura", "Helvetica Neue", "Arial", "DejaVu Sans", "sans-serif"],
            "subtitle": ["PT Mono", "Menlo", "JetBrainsMono NF", "Courier New", "DejaVu Sans Mono", "monospace"],
            "legend": ["PT Mono", "Menlo", "JetBrainsMono NF", "Courier New", "DejaVu Sans Mono", "monospace"],
            "axis": ["PT Mono", "Menlo", "JetBrainsMono NF", "Courier New", "DejaVu Sans Mono", "monospace"],
        },
        "style": {
            "preset": "blue",
            "is_dark": True,
            "spines": ("bottom", "left"),
            "spine_color_key": "text",
            "spine_alpha": 0.78,
            "spine_linewidth": 1.0,
            "tick_length": 4.2,
            "tick_width": 0.9,
            "grid_linestyle": "-",
            "grid_linewidth": 0.65,
            "grid_alpha": 0.55,
            "minor_grid": True,
            "sheet_frame": True,
            "paper_texture": "blueprint_grid",
            "bar_style": "blueprint",
            "line_glow": False,
            "line_marker_style": "hollow",
            "header_style": "blueprint",
            "subtitle_italic": False,
            "card_style": "titleblock",
            "card_rounded_default": False,
            "kicker_uppercase": True,
            "footer_rule": True,
        },
    },
    "ml": {
        "description": "Estilo cientifico 3Blue1Brown e Welch Labs: quadro negro matematico, curvas luminosas e mapas Viridis.",
        "colors": {
            "main": "#58C4DD",     # Manim Blue (3Blue1Brown classico)
            "second": "#F5C242",   # Manim Gold luminoso
            "base": "#616D82",     # Ardosia fosca (contexto discreto no quadro negro)
            "line": "#283142",     # Grade matematica sutil de quadro negro
            "back": "#12151C",     # Quadro negro obsidiana fosco
            "card": "#191E29",     # Painel escuro elevado
            "neutral": "#1F2633",  # Neutro escuro para heatmaps divergentes
            "text": "#F2EFE6",     # Giz creme claro (capa Welch Labs)
            "label": "#9DA9BC",    # Cinza giz suave para eixos e subtitulos
            "pos": "#56D99C",      # Esmeralda luminoso para subida / variacao positiva
            "neg": "#FC6255",      # Coral Welch Labs para queda / variacao negativa
        },
        "series": [
            "#58C4DD",  # Manim Blue
            "#F5C242",  # Manim Gold
            "#FC6255",  # Welch Coral-Red
            "#56D99C",  # Esmeralda luminoso
            "#B47AEA",  # Violeta matematico
            "#FF9F43",  # Ambar cientifico
        ],
        "fonts": {
            "title": ["Avenir Next", "Helvetica Neue", "Inter", "Lato", "DejaVu Sans", "sans-serif"],
            "subtitle": ["Georgia", "Charter", "STIX Two Text", "DejaVu Serif", "serif"],
            "legend": ["Avenir Next", "Helvetica Neue", "Inter", "Lato", "DejaVu Sans", "sans-serif"],
            "axis": ["Avenir Next", "Helvetica Neue", "Inter", "Lato", "DejaVu Sans", "sans-serif"],
        },
        "style": {
            "preset": "ml",
            "is_dark": True,
            "spines": ("bottom", "left"),
            "spine_color_key": "label",
            "spine_alpha": 0.48,
            "spine_linewidth": 0.9,
            "tick_length": 3.5,
            "tick_width": 0.8,
            "grid_linestyle": "-",
            "grid_linewidth": 0.60,
            "grid_alpha": 0.72,
            "minor_grid": False,
            "sheet_frame": False,
            "paper_texture": "math_grid",
            "bar_style": "glow",
            "line_glow": True,
            "line_marker_style": "glow",
            "header_style": "scientific",
            "subtitle_italic": True,
            "card_style": "dark_glow",
            "card_rounded_default": True,
            "kicker_uppercase": True,
            "footer_rule": True,
        },
    },
    "amil": {
        "description": "Padrao corporativo Amil: fundo branco limpo, indigo eletrico (#461BFF), ciano (#00ADFF), esmeralda (#00D694) e marinho profundo (#0F0D59).",
        "colors": {
            "main": "#461BFF",     # Indigo eletrico Amil (destaque principal, kickers e foco)
            "second": "#00ADFF",   # Ciano vibrante Amil (comparacao secundaria)
            "base": "#C4C7D9",     # Cinza-lavanda suave (contexto silencioso sobre branco)
            "line": "#E3E5F2",     # Grades sutis, bordas finas e divisorias corporativas
            "back": "#FFFFFF",     # Fundo branco puro de slide corporativo
            "card": "#F4F5FB",     # Superficie leve para paineis opcionais ou callouts
            "neutral": "#ECEEF8",  # Centro neutro frio para heatmaps divergentes e faixas
            "text": "#0F0D59",     # Azul marinho profundo Amil para titulos e texto principal
            "label": "#6B6B85",    # Cinza-violeta corporativo para subtitulos, eixos e rodape
            "pos": "#00D694",      # Verde esmeralda Amil para subida / variacao positiva
            "neg": "#E2344A",      # Coral-vermelho Amil para queda / variacao negativa
        },
        "series": [
            "#461BFF",  # Indigo eletrico Amil
            "#00ADFF",  # Ciano vibrante Amil
            "#00D694",  # Verde esmeralda Amil (automacao / positivo)
            "#0F0D59",  # Marinho profundo Amil
            "#FFBE00",  # Ambar Amil (atencao / revisao prioritaria)
            "#E2344A",  # Coral-vermelho (alerta / glosa / risco)
        ],
        "fonts": {
            "title": ["Amil Typeface", "Avenir Next", "Verdana", "Arial", "DejaVu Sans", "sans-serif"],
            "subtitle": ["Avenir Next", "Verdana", "Arial", "DejaVu Sans", "sans-serif"],
            "legend": ["Avenir Next", "Verdana", "Arial", "DejaVu Sans", "sans-serif"],
            "axis": ["Avenir Next", "Verdana", "Arial", "DejaVu Sans", "sans-serif"],
        },
        "style": {
            "preset": "amil",
            "is_dark": False,
            "spines": ("bottom",),
            "spine_color_key": "line",
            "spine_alpha": 1.0,
            "spine_linewidth": 1.05,
            "tick_length": 0.0,
            "tick_width": 0.75,
            "grid_linestyle": "-",
            "grid_linewidth": 0.72,
            "grid_alpha": 0.90,
            "minor_grid": False,
            "sheet_frame": False,
            "paper_texture": None,
            "bar_style": "clean",
            "line_glow": False,
            "line_marker_style": "dot",
            "header_style": "amil",
            "subtitle_italic": False,
            "card_style": "amil",
            "card_rounded_default": True,
            "kicker_uppercase": True,
            "footer_rule": True,
        },
    },
    "amil-dark": {
        "description": "Padrao corporativo Amil em fundo azul marinho profundo (#0F0D59), ciano vibrante (#00ADFF), indigo luminoso (#7A5CFF) e esmeralda (#00D694).",
        "colors": {
            "main": "#00ADFF",     # Ciano vibrante Amil (destaque principal de alto contraste sobre marinho)
            "second": "#7A5CFF",   # Indigo eletrico luminoso Amil (comparacao secundaria)
            "base": "#4E4C9A",     # Indigo acinzentado discreto para contexto silencioso
            "line": "#2E2C86",     # Grades sutis, bordas e divisorias dos slides escuros Amil
            "back": "#0F0D59",     # Azul marinho profundo oficial Amil (dk1)
            "card": "#1B1968",     # Superficie elevada de cards dos slides escuros Amil
            "neutral": "#232175",  # Centro neutro escuro para heatmaps divergentes e faixas
            "text": "#FFFFFF",     # Titulos e valores em branco puro
            "label": "#CADCFC",    # Azul-lavanda claro oficial dos slides escuros Amil
            "pos": "#00D694",      # Verde esmeralda Amil para subida / variacao positiva
            "neg": "#FF5A6E",      # Coral luminoso para queda / variacao negativa
        },
        "series": [
            "#00ADFF",  # Ciano vibrante Amil
            "#7A5CFF",  # Indigo eletrico luminoso
            "#00D694",  # Verde esmeralda Amil
            "#FFBE00",  # Ambar Amil
            "#FF5A6E",  # Coral luminoso
            "#CADCFC",  # Lavanda claro
        ],
        "fonts": {
            "title": ["Amil Typeface", "Avenir Next", "Verdana", "Arial", "DejaVu Sans", "sans-serif"],
            "subtitle": ["Avenir Next", "Verdana", "Arial", "DejaVu Sans", "sans-serif"],
            "legend": ["Avenir Next", "Verdana", "Arial", "DejaVu Sans", "sans-serif"],
            "axis": ["Avenir Next", "Verdana", "Arial", "DejaVu Sans", "sans-serif"],
        },
        "style": {
            "preset": "amil-dark",
            "is_dark": True,
            "spines": ("bottom",),
            "spine_color_key": "line",
            "spine_alpha": 1.0,
            "spine_linewidth": 1.05,
            "tick_length": 0.0,
            "tick_width": 0.75,
            "grid_linestyle": "-",
            "grid_linewidth": 0.70,
            "grid_alpha": 0.80,
            "minor_grid": False,
            "sheet_frame": False,
            "paper_texture": None,
            "bar_style": "clean",
            "line_glow": False,
            "line_marker_style": "dot",
            "header_style": "amil",
            "subtitle_italic": False,
            "card_style": "amil_dark",
            "card_rounded_default": True,
            "kicker_uppercase": True,
            "footer_rule": True,
        },
    },
}

DEFAULT_COLORS: dict[str, str] = dict(PRESETS[DEFAULT_PRESET]["colors"])
DEFAULT_FONTS: dict[str, list[str]] = {k: list(v) for k, v in PRESETS[DEFAULT_PRESET]["fonts"].items()}

_GENERIC_FAMILIES = {"serif", "sans-serif", "monospace", "cursive", "fantasy"}
_AVAILABLE_FONTS_CACHE: dict[str, str] | None = None


def normalize_preset(preset: str | None) -> str:
    """Valida e normaliza o nome do preset ('times', 'blue', 'ml', 'amil' ou 'amil-dark')."""
    if preset is None:
        return DEFAULT_PRESET
    if not isinstance(preset, str):
        valid = ", ".join(f"'{k}'" for k in PRESETS)
        raise ValueError(f"Preset invalido: {preset!r}. Use {valid}.")
    key = preset.strip().lower().replace("_", "-")
    if key not in PRESETS:
        valid = ", ".join(f"'{k}'" for k in PRESETS)
        raise ValueError(f"Preset invalido: {preset!r}. Opcoes disponiveis: {valid}.")
    return key


def get_preset_spec(preset: str | None = DEFAULT_PRESET) -> dict[str, Any]:
    """Retorna uma copia da especificacao completa do preset."""
    key = normalize_preset(preset)
    spec = PRESETS[key]
    return {
        "name": key,
        "description": spec["description"],
        "colors": dict(spec["colors"]),
        "series": list(spec["series"]),
        "fonts": {k: list(v) for k, v in spec["fonts"].items()},
        "style": dict(spec["style"]),
    }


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


def contrast_text_color(bg_color: Any, light: str = "#FFFFFF", dark: str = "#1D1B18") -> str:
    """Escolhe automaticamente cor de texto com alto contraste sobre `bg_color`."""
    return light if relative_luminance(bg_color) < 0.42 else dark


def build_palette(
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
) -> tuple[dict[str, str], list[str], bool]:
    """Parte exatamente das cores do preset escolhido e substitui apenas o que o usuario passar."""
    spec = get_preset_spec(preset)
    palette = dict(spec["colors"])
    series = list(spec["series"])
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
        "pos": pos,
        "neg": neg,
    }
    for key, val in overrides.items():
        if val is not None:
            palette[key] = validate_color(val, key)

    if main is not None and series:
        series[0] = palette["main"]
    if second is not None and len(series) > 1:
        series[1] = palette["second"]

    return palette, series, (line is not None)


def build_fonts(
    preset: str = DEFAULT_PRESET,
    *,
    font: str | Sequence[str] | None = None,
    font_title: str | Sequence[str] | None = None,
    font_subtitle: str | Sequence[str] | None = None,
    font_legend: str | Sequence[str] | None = None,
    font_axis: str | Sequence[str] | None = None,
) -> dict[str, str]:
    """Resolve as fontes de cada elemento conforme o preset (ou overrides do usuario)."""
    spec = get_preset_spec(preset)
    p_fonts = spec["fonts"]

    def _default_fb(role: str) -> str:
        cands = p_fonts[role]
        if any("mono" in c.lower() for c in cands):
            return "DejaVu Sans Mono"
        if any("serif" in c.lower() for c in cands):
            return "DejaVu Serif"
        return "DejaVu Sans"

    if font is not None:
        base_all = resolve_font(font, fallback="DejaVu Sans")
        base_title = base_all
        base_sub = base_all
        base_leg = base_all
        base_ax = base_all
    else:
        base_title = resolve_font(p_fonts["title"], fallback=_default_fb("title"))
        base_sub = resolve_font(p_fonts["subtitle"], fallback=_default_fb("subtitle"))
        base_leg = resolve_font(p_fonts["legend"], fallback=_default_fb("legend"))
        base_ax = resolve_font(p_fonts["axis"], fallback=_default_fb("axis"))

    return {
        "title": resolve_font(font_title, fallback=base_title) if font_title is not None else base_title,
        "subtitle": resolve_font(font_subtitle, fallback=base_sub) if font_subtitle is not None else base_sub,
        "legend": resolve_font(font_legend, fallback=base_leg) if font_legend is not None else base_leg,
        "axis": resolve_font(font_axis, fallback=base_ax) if font_axis is not None else base_ax,
    }


def build_colormaps(
    colors: Mapping[str, str],
    preset: str = DEFAULT_PRESET,
    *,
    custom_main: bool = False,
    custom_second: bool = False,
) -> dict[str, LinearSegmentedColormap]:
    """Cria colormaps sequencial, divergente e topografico alinhados ao preset."""
    key = normalize_preset(preset)
    neutral = colors["neutral"]
    main = colors["main"]
    second = colors["second"]

    if key == "ml" and not custom_main:
        # Escala Viridis / Welch Labs loss landscape (indigo profundo -> teal -> esmeralda -> amarelo luminoso)
        seq = LinearSegmentedColormap.from_list(
            "fp_ml_seq",
            ["#1A1446", "#2B467F", "#1F8A8C", "#4BC26C", "#EAEF48"],
        )
    elif key == "blue" and not custom_main:
        # Escala cianotipo de engenharia (azul profundo -> blueprint -> ciano -> branco puro)
        seq = LinearSegmentedColormap.from_list(
            "fp_blue_seq",
            ["#0D337A", "#1A56B6", "#4B93E6", "#9CD8FF", "#FFFFFF"],
        )
    elif key == "amil" and not custom_main:
        # Escala corporativa Amil (lavanda gelo -> ciano -> indigo eletrico -> marinho profundo)
        seq = LinearSegmentedColormap.from_list(
            "fp_amil_seq",
            ["#ECEEF8", "#7AD4FF", "#00ADFF", "#461BFF", "#0F0D59"],
        )
    elif key == "amil-dark" and not custom_main:
        # Escala corporativa Amil Dark (marinho profundo -> indigo -> ciano -> esmeralda)
        seq = LinearSegmentedColormap.from_list(
            "fp_amil_dark_seq",
            ["#1B1968", "#461BFF", "#00ADFF", "#00D694"],
        )
    else:
        mid_main = blend_colors(neutral, main, 0.50)
        seq = LinearSegmentedColormap.from_list("fp_seq", [neutral, mid_main, main])

    if key == "ml" and not (custom_main or custom_second):
        div = LinearSegmentedColormap.from_list(
            "fp_ml_div",
            ["#58C4DD", "#2D6A80", neutral, "#9B3D3D", "#FC6255"],
        )
    elif key == "blue" and not (custom_main or custom_second):
        div = LinearSegmentedColormap.from_list(
            "fp_blue_div",
            ["#0A2963", "#1C52B0", "#5A9BE8", "#B8E3FF", "#FFFFFF"],
        )
    elif key == "amil" and not (custom_main or custom_second):
        # Divergente Amil: azul claro (ciano) <-> neutro lavanda <-> roxo/indigo eletrico
        div = LinearSegmentedColormap.from_list(
            "fp_amil_div",
            ["#00ADFF", "#87D9FF", "#F4F5FB", "#947DFF", "#461BFF"],
        )
    elif key == "amil-dark" and not (custom_main or custom_second):
        # Divergente Amil Dark: ciano luminoso <-> neutro marinho <-> indigo eletrico luminoso
        div = LinearSegmentedColormap.from_list(
            "fp_amil_dark_div",
            ["#00ADFF", "#0E67A8", "#232175", "#4D34C9", "#7A5CFF"],
        )
    else:
        mid_main = blend_colors(neutral, main, 0.50)
        mid_second = blend_colors(neutral, second, 0.50)
        div = LinearSegmentedColormap.from_list(
            "fp_div",
            [second, mid_second, neutral, mid_main, main],
        )

    # Mapa de superficie/contorno rico (usado em `contour` e `surface`)
    if key == "ml":
        terrain = seq
    elif key == "blue":
        terrain = LinearSegmentedColormap.from_list(
            "fp_blue_topo",
            ["#0B2C6B", "#1448A8", "#2668CF", "#5DA6F0", "#BFE4FF", "#FFFFFF"],
        )
    elif key in ("amil", "amil-dark"):
        terrain = LinearSegmentedColormap.from_list(
            "fp_amil_topo",
            ["#0F0D59", "#461BFF", "#00ADFF", "#00D694"],
        )
    else:
        terrain = LinearSegmentedColormap.from_list(
            "fp_times_topo",
            ["#F4EFE6", "#E5D6C0", "#D79E7B", "#C83E2B", "#6F1D1B"],
        )

    return {
        "sequential": seq,
        "diverging": div,
        "terrain": terrain,
    }


def build_rc_params(
    colors: Mapping[str, str],
    fonts: Mapping[str, str],
    style: Mapping[str, Any],
    dpi: int,
    save_dpi: int,
) -> dict[str, Any]:
    """Monta o dicionario completo de rcParams do preset em resolucao maxima."""
    sans_list = build_font_fallback_list(fonts["axis"], ["Avenir Next", "Helvetica Neue", "Lato", "Arial", "DejaVu Sans"])
    serif_list = build_font_fallback_list(fonts["title"], ["Georgia", "PT Serif", "Charter", "Times New Roman", "DejaVu Serif"])
    mono_list = build_font_fallback_list(fonts["axis"], ["PT Mono", "Menlo", "Courier New", "DejaVu Sans Mono"])

    axis_font_low = fonts["axis"].lower()
    if any(k in axis_font_low for k in ("mono", "courier", "menlo")):
        default_family = "monospace"
    elif any(k in axis_font_low for k in ("serif", "georgia", "charter", "times", "baskerville", "palatino")):
        default_family = "serif"
    else:
        default_family = "sans-serif"

    spines = set(style.get("spines", ()))
    spine_color = colors.get(str(style.get("spine_color_key", "label")), colors["label"])
    tick_len = float(style.get("tick_length", 0.0))

    return {
        "figure.dpi": int(dpi),
        "savefig.dpi": int(save_dpi),
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.28,
        "savefig.facecolor": colors["back"],
        "figure.facecolor": colors["back"],
        "axes.facecolor": colors["back"],
        "axes.edgecolor": spine_color,
        "axes.linewidth": float(style.get("spine_linewidth", 0.85)),
        "text.color": colors["text"],
        "text.parse_math": False,
        "axes.labelcolor": colors["label"],
        "xtick.color": colors["label"],
        "ytick.color": colors["label"],
        "axes.spines.top": "top" in spines,
        "axes.spines.right": "right" in spines,
        "axes.spines.left": "left" in spines,
        "axes.spines.bottom": "bottom" in spines,
        "axes.grid": False,
        "axes.axisbelow": True,
        "grid.color": colors["line"],
        "grid.linestyle": str(style.get("grid_linestyle", "-")),
        "grid.linewidth": float(style.get("grid_linewidth", 0.6)),
        "grid.alpha": float(style.get("grid_alpha", 0.78)),
        "xtick.major.size": tick_len,
        "ytick.major.size": tick_len if "left" in spines else 0.0,
        "xtick.major.width": float(style.get("tick_width", 0.75)),
        "ytick.major.width": float(style.get("tick_width", 0.75)),
        "xtick.major.pad": 7.5,
        "ytick.major.pad": 7.5,
        "font.family": default_family,
        "font.sans-serif": sans_list,
        "font.serif": serif_list,
        "font.monospace": mono_list,
        "axes.titlesize": 16.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 16,
        "axes.labelsize": 9.2,
        "axes.labelpad": 10,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 2.4,
        "lines.antialiased": True,
        "patch.antialiased": True,
        "text.antialiased": True,
        "path.simplify": False,
        "axes.prop_cycle": cycler("color", [colors["base"], colors["main"], colors["second"], colors["label"]]),
    }
