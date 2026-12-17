"""Testes de cores padrao, substituicoes individuais (sem derivacao automatica), fontes e DPI."""

import warnings

import matplotlib.pyplot as plt
import pytest

from folioplots import DEFAULT_COLORS, DEFAULT_PRESET, PRESETS, FolioPlots


def test_default_editorial_colors_and_high_dpi():
    ep = FolioPlots()
    for key, hex_val in DEFAULT_COLORS.items():
        assert ep.colors[key] == hex_val
    assert ep.MAIN == DEFAULT_COLORS["main"]
    assert ep.SECOND == DEFAULT_COLORS["second"]
    assert ep.BASE == DEFAULT_COLORS["base"]
    assert ep.LINE == DEFAULT_COLORS["line"]
    assert ep.BACK == DEFAULT_COLORS["back"]
    assert ep.CARD == DEFAULT_COLORS["card"]
    assert ep.TEXT == DEFAULT_COLORS["text"]
    assert ep.LABEL == DEFAULT_COLORS["label"]
    assert ep.rounded is False
    assert ep.dpi == 300
    assert ep.save_dpi == 300
    assert plt.rcParams["figure.dpi"] == 300
    assert plt.rcParams["savefig.dpi"] == 300
    assert plt.rcParams["path.simplify"] is False


def test_changing_single_color_does_not_alter_other_defaults():
    ep = FolioPlots(back="#111827")
    assert ep.BACK == "#111827"
    # Nenhuma outra cor deve ser alterada automaticamente
    assert ep.MAIN == DEFAULT_COLORS["main"]
    assert ep.SECOND == DEFAULT_COLORS["second"]
    assert ep.TEXT == DEFAULT_COLORS["text"]
    assert ep.LABEL == DEFAULT_COLORS["label"]
    assert ep.LINE == DEFAULT_COLORS["line"]
    assert ep.BASE == DEFAULT_COLORS["base"]
    assert ep.CARD == DEFAULT_COLORS["card"]
    assert ep.NEUTRAL == DEFAULT_COLORS["neutral"]


def test_custom_colors_fonts_and_rounded_option():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ep = FolioPlots(
            main="#1D4ED8",
            second="#0F766E",
            line="#CBD5E1",
            back="#FFFFFF",
            card="#F8FAFC",
            text="#111827",
            label="#4B5563",
            font_title="DejaVu Serif",
            font_subtitle="DejaVu Sans",
            font_legend="DejaVu Sans",
            font_axis="DejaVu Sans",
            rounded=True,
            radius=12.0,
        )
    assert ep.MAIN == "#1D4ED8"
    assert ep.SECOND == "#0F766E"
    assert ep.LINE == "#CBD5E1"
    assert ep.BACK == "#FFFFFF"
    assert ep.CARD == "#F8FAFC"
    assert ep.TEXT == "#111827"
    assert ep.LABEL == "#4B5563"
    assert ep.FONT_TITLE == "DejaVu Serif"
    assert ep.FONT_SUBTITLE == "DejaVu Sans"
    assert ep.FONT_LEGEND == "DejaVu Sans"
    assert ep.FONT_AXIS == "DejaVu Sans"
    assert ep.rounded is True
    assert ep.radius == 12.0
    assert len(caught) == 0


def test_nonexistent_font_falls_back_silently():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ep = FolioPlots(
            font_title="FonteInexistenteXYZ",
            font_subtitle="OutraInexistente",
            font_legend="TerceiraInexistente",
        )
        fig, ax = ep.figure()
        ep.bar(ax, ["A", "B"], [10, 20], main="B")
        ep.header(ax, "Titulo", "Subtitulo", kicker="KICKER")
        fig.canvas.draw()
    font_warns = [w for w in caught if "findfont" in str(w.message).lower()]
    assert len(font_warns) == 0


def test_theme_isolation_between_instances():
    ep_a = FolioPlots(back="#EEE5D3")
    ep_b = FolioPlots(back="#14181F", text="#F1F5F9")

    fig_a, ax_a = ep_a.figure()
    fig_b, ax_b = ep_b.figure()

    assert fig_a.get_facecolor()[:3] != fig_b.get_facecolor()[:3]
    assert ax_a.get_facecolor()[:3] != ax_b.get_facecolor()[:3]


def test_presets_times_blue_ml_and_amil_and_overrides():
    assert set(PRESETS.keys()) == {"times", "blue", "ml", "amil", "amil-dark"}
    assert DEFAULT_PRESET == "times"

    for name in ("times", "blue", "ml", "amil", "amil-dark"):
        fp_pos = FolioPlots(name)
        fp_kw = FolioPlots(preset=name.upper())
        assert fp_pos.preset == name
        assert fp_kw.preset == name
        assert fp_pos.colors == PRESETS[name]["colors"]
        assert fp_kw.colors == PRESETS[name]["colors"]
        assert fp_pos.rounded is False
        assert fp_pos.POS == PRESETS[name]["colors"]["pos"]
        assert fp_pos.NEG == PRESETS[name]["colors"]["neg"]
        fig_s, ax_s = fp_pos.figure()
        assert ax_s._ep_panel_rounded is False
        assert fig_s._ep_panel_cards is False
        fp_pos.figure.close(fig_s)

    # Alias com underscore aceito para amil-dark
    fp_dark_alias = FolioPlots("amil_dark")
    assert fp_dark_alias.preset == "amil-dark"
    assert fp_dark_alias.BACK == "#0F0D59"
    assert fp_dark_alias.MAIN == "#00ADFF"
    assert fp_dark_alias.SECOND == "#7A5CFF"
    assert fp_dark_alias.TEXT == "#FFFFFF"
    assert fp_dark_alias.LABEL == "#CADCFC"

    # Override pontual sobre preset nao altera as demais cores do preset
    fp_blue_custom = FolioPlots("blue", second="#FFD166", texture=False)
    assert fp_blue_custom.preset == "blue"
    assert fp_blue_custom.SECOND == "#FFD166"
    assert fp_blue_custom.BACK == PRESETS["blue"]["colors"]["back"]
    assert fp_blue_custom.MAIN == PRESETS["blue"]["colors"]["main"]
    assert fp_blue_custom.texture is False

    fp_ml_custom = FolioPlots("ml", main="#FF6B6B")
    assert fp_ml_custom.preset == "ml"
    assert fp_ml_custom.MAIN == "#FF6B6B"
    assert fp_ml_custom.BACK == PRESETS["ml"]["colors"]["back"]
    assert fp_ml_custom.SECOND == PRESETS["ml"]["colors"]["second"]

    fp_amil = FolioPlots("amil")
    assert fp_amil.BACK == "#FFFFFF"
    assert fp_amil.MAIN == "#461BFF"
    assert fp_amil.SECOND == "#00ADFF"
    assert fp_amil.TEXT == "#0F0D59"
    assert fp_amil.LABEL == "#6B6B85"
    assert fp_amil.LINE == "#E3E5F2"
    assert fp_amil.POS == "#00D694"
    assert fp_amil.NEG == "#E2344A"


def test_invalid_parameters_raise_clear_errors():
    with pytest.raises(ValueError, match="Preset invalido"):
        FolioPlots(preset="editorial")
    with pytest.raises(ValueError, match="Preset invalido"):
        FolioPlots("inexistente")
    with pytest.raises(ValueError, match="Cor invalida"):
        FolioPlots(main="cor_invalida_xyz")
    with pytest.raises(ValueError, match="dpi"):
        FolioPlots(dpi=30)
    with pytest.raises(ValueError, match="radius"):
        FolioPlots(radius=-2.0)
