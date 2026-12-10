# folioplots

Biblioteca Python com identidade visual **editorial** embutida, hierarquia de UI/UX pré-configurada e exportação em **alta resolução (300 DPI)** para criar gráficos e boards bonitos sem precisar chamar funções de outras bibliotecas por fora.

## Instalação

```bash
pip install folioplots
```

Para desenvolvimento local:

```bash
pip install -e ".[dev]"
```

## Uso rápido

```python
import pandas as pd
from folioplots import FolioPlots

fp = FolioPlots(pt_br=True)

df = pd.DataFrame({
    "mes": ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun"],
    "vendas": [120, 145, 138, 172, 195, 230],
})

fig, ax = fp.figure()
fp.bar(ax, df, x="mes", y="vendas", main="Jun")
fp.legend(ax, kind="moeda", decimals=0)
fp.line(ax, df["vendas"].mean(), label="Média")
fp.header(ax, "Vendas mensais aceleram no 2º trimestre", "Junho bate recorde do semestre", kicker="COMERCIAL")
fp.footer(fig, source="ERP Interno")
fp.save(fig, "vendas.png", close=True)
```

## Cores, fontes e bordas arredondadas (tudo opcional)

A classe já vem pronta com o padrão editorial embutido. Se quiser mudar alguma cor, fonte ou ativar o visual moderno com cantos arredondados (`rounded=True`), basta passar os parâmetros desejados na criação da classe — somente o que você informar é alterado:

```python
fp = FolioPlots(
    # Cores opcionais
    main="#0F766E",       # destaque principal
    second="#D97706",     # destaque secundário
    line="#CBD5E1",       # grades, divisores e bordas sutis
    back="#FFFFFF",       # fundo principal
    base="#B8B1A3",       # dados neutros / contexto
    card="#F8FAFC",       # fundo dos cards
    neutral="#E2E8F0",    # ponto zero do heatmap
    text="#111827",       # títulos e números principais
    label="#4B5563",      # subtítulos, eixos, legendas e rodapé

    # Fontes opcionais (aceita string ou lista de fallback)
    font_title="Georgia",
    font_subtitle="Helvetica Neue",
    font_legend="Helvetica Neue",
    font_axis="Helvetica Neue",  # ou atalho geral `font="Arial"`

    # Visual moderno arredondado (painéis + barras + cards)
    rounded=True,
    radius=10.0,

    # Formatação e resolução máxima
    pt_br=True,
    dpi=300,
    save_dpi=300,
)
```

## `figure` (1 gráfico) vs `board` (múltiplos gráficos) vs `card` (indicador)

- **`fp.figure()`**: cria 1 gráfico único (`fig, ax = fp.figure(rounded=True)`).
- **`fp.board()`**: monta painéis com múltiplos gráficos já com **espaçamento amplo padrão** entre eles (para nunca ficarem grudados):
  ```python
  # 3 gráficos lado a lado (horizontal) com cantos arredondados
  fig, axes = fp.board(3, orient="h", rounded=True, title="Panorama Horizontal")

  # 3 gráficos empilhados (vertical)
  fig, axes = fp.board(3, orient="v", title="Evolução Vertical")

  # Grade 2x2
  fig, axes = fp.board((2, 2), title="Visão 360°")

  # Board executivo assimétrico: 3 cards no topo, 1 gráfico largo no meio, 2 detalhes embaixo
  fig, axes = fp.board(
      [3, 1, 2],
      height_ratios=[0.42, 1.1, 1.0],
      rounded=True,
      title="Desempenho Comercial 2026",
      subtitle="Indicadores consolidados do semestre",
      kicker="RELATÓRIO EXECUTIVO",
  )

  # Mosaico nomeado
  fig, axes = fp.board([["hero", "hero"], ["esq", "dir"]], title="Mosaico Editorial")
  ```
- **`fp.card(ax, value, label=..., delta=..., subtitle=...)`**: cria um card de métrica (Big Number) para compor boards.

## Padrão consistente da API e Hierarquia UI/UX

- **Leitura guiada (UI/UX)**: todos os gráficos seguem a mesma hierarquia visual — **kicker e título** (alto contraste) → **ponto de destaque `main`** (cor viva, maior espessura, tamanho e opacidade na frente) → **comparação `second`** → **contexto `base`** (discreto, menor peso visual) → **grade/eixos e rodapé** (silenciosos).
- **Retorno padronizado**:
  - `figure()` → `(fig, ax)` | `board()` → `(fig, axes)`
  - Nível de figura (aceitam `fig` ou `ax`: `board_header`, `footer`, `show`, `close`) → `None` (`save` → `Path`)
  - Nível de eixo (todos os gráficos, `card`, formatações e anotações) → `ax`

### Gráficos e elementos disponíveis
- `bar` (simples, contagem, agrupado, `stacked=True`, `normalize=True`, `rounded=True`)
- `lollipop` (vertical ou horizontal, compatível com `fp.legend(ax)`)
- `lineplot` (1D, arrays, datas ou DataFrame com rótulos diretos e `area=True`)
- `scatterplot` (highlight, `hue` categórico ou contínuo, `size`, `trend=True`)
- `hist` (univariado, `main="max"` para bin modal, `hue`, `rounded=True`)
- `kdeplot`, `boxplot`, `violinplot`, `heatmap`, `donut`, `card`
- `board_header`, `header`, `footer`, `grid`, `format`, `labels`, `limits`, `ticks`, `scale`, `invert`, `legend`, `line`, `emphasis`, `interval`, `show`, `save`, `close`

## Publicação no PyPI

```bash
python -m build
twine check dist/*
twine upload dist/*
```
