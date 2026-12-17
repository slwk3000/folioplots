# folioplots

Biblioteca Python com 5 identidades visuais prontas (**`times`**, **`blue`**, **`ml`**, **`amil`** e **`amil-dark`**), arquitetura limpa em 3 classes (**`figure`**, **`plots`**, **`elements`**) e exportação em **alta resolução (300 DPI)** para criar gráficos e boards editoriais, corporativos, técnicos e científicos.

## Instalação

```bash
pip install folioplots
```

Para desenvolvimento local:

```bash
pip install -e ".[dev]"
```

## Arquitetura simples em 3 classes (acessadas por um único objeto `fp`)

Ao instanciar `fp = FolioPlots(...)`, você ganha 3 namespaces limpos e consistentes compartilhando o mesmo tema — **e** pode usar atalhos diretos em `fp` quando quiser menos digitação:

- **`fp.figure`** (`FigureManager`): configurações da instância (`fp.figure.config`), figura única (`fp.figure()`), boards multi-painel (`fp.figure.board()`), cabeçalho geral (`fp.figure.header()`), `save()`, `show()`, `close()`.
- **`fp.plots`** (`Plots`): todos os **20 gráficos**, seguindo exatamente o mesmo padrão `(ax, data=None, x=None, y=None, ..., hue=None, main=None, second=None, pos=None, neg=None) -> ax`.
- **`fp.elements`** (`Elements`): todos os **13 elementos e acabamentos** (`header`, `board_header`, `footer`, `grid`, `format`, `labels`, `limits`, `ticks`, `scale`, `invert`, `legend`, `line`, `emphasis`, `interval`).

```python
import pandas as pd
from folioplots import FolioPlots

fp = FolioPlots("times", pt_br=True)  # "times" (padrão), "blue", "ml", "amil" ou "amil-dark"

df = pd.DataFrame({
    "mes": ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun"],
    "vendas": [120, 145, 138, 172, 195, 230],
})

# Estilo organizado por domínio (`figure`, `plots`, `elements`):
fig, ax = fp.figure()
fp.plots.bar(ax, df, x="mes", y="vendas", main="Jun")
fp.elements.legend(ax, kind="moeda", decimals=0)
fp.elements.line(ax, df["vendas"].mean(), label="Média")
fp.elements.header(ax, "Vendas mensais aceleram no 2º trimestre", "Junho bate recorde", kicker="COMERCIAL")
fp.elements.footer(fig, source="ERP Interno", right="FolioPlots")
fp.figure.save(fig, "vendas.png", close=True)

# Atalhos diretos (`fp.bar`, `fp.header`, `fp.board`, `fp.save`) também funcionam igualmente!
```

## Os 5 presets visuais

Cada preset ajusta paleta, fontes **e** o acabamento dos elementos (spines, grades, molduras, textura de folha, hachuras, brilho de curvas, mapas de cor, cabeçalhos e cards), sempre com `rounded=False` por padrão (sem bloco de fundo atrás dos gráficos, a menos que você passe `rounded=True`):

- **`"times"` (padrão)**: editorial de jornal em papel creme quente (`#F4EFE6`), tipografia serifada (`Georgia` / `PT Serif`), subtítulos em itálico, fio superior de jornal e contraste de tinta.
- **`"blue"`**: papel de engenharia (*blueprint* cianotipo `#1448A8`) com grade milimetrada + moldura branca, tipografia geométrica + monoespaçada, barras hachuradas com contorno branco, marcadores ocos e cards *title-block*.
- **`"ml"`**: inspirado em *3Blue1Brown* e *The Welch Labs Illustrated Guide to AI* — quadro negro escuro (`#12151C`), grade matemática sutil, curvas e pontos luminosos, barras translúcidas com borda brilhante e colormaps Viridis.
- **`"amil"`**: padrão corporativo limpo sobre fundo branco (`#FFFFFF`), índigo elétrico (`#461BFF`), ciano vibrante (`#00ADFF`), marinho profundo (`#0F0D59`), tipografia sans-serif (`Amil Typeface` / `Avenir Next`), divisória bicolor contínua e correlação divergente azul claro ↔ roxo.
- **`"amil-dark"`**: versão escura do padrão corporativo Amil sobre azul marinho profundo (`#0F0D59`), cards elevados (`#1B1968`), ciano vibrante (`#00ADFF`), índigo luminoso (`#7A5CFF`) e rótulos lavanda claro (`#CADCFC`).

### Destaque semântico de subida e queda (`pos` e `neg`)

Todos os gráficos aceitam `pos` (verde) e `neg` (vermelho) tanto por **sinal/direção automática** (`pos=True, neg=True`) quanto por **nome de categoria/série** (`pos="Sudeste", neg="Norte"`):

```python
fp = FolioPlots("amil", pt_br=True)
fp.plots.bar(ax, deltas_por_regiao, pos=True, neg=True)
fp.plots.lineplot(ax, df, x="mes", y="valor", hue="trilha", pos=True, neg=True, direct_values=True)
fp.plots.dumbbell(ax, pares, pos=True, neg=True, style="dot")
```

Qualquer cor (`main`, `second`, `pos`, `neg`, `back`, `card`, ...), fonte, textura (`texture=False`) ou cantos arredondados (`rounded=True`) pode ser personalizado na criação:

```python
fp = FolioPlots("amil-dark", pos="#00D694", neg="#FF5A6E", pt_br=True)
```

## Padrão universal de entradas (1D, 2D, 3D, categórico, numérico, datas, wide, long, dicts e funções)

Todos os gráficos de `fp.plots` aceitam de forma consistente:
- **1 variável**: arrays 1D, `pd.Series`, `dict`, DataFrame com apenas `x` ou `y`.
- **2 variáveis**: categórico + numérico (auto-vertical/horizontal), numérico + numérico (2D KDE em `kdeplot`/`contour`/`surface`), categórico + categórico (`heatmap` crosstab), datas + numérico.
- **Múltiplas variáveis**: DataFrame *long* (`hue=`, `size=`), DataFrame *wide* (`y=["A", "B", "C"]` ou DataFrame numérico sem `x`/`y`), `dict[str, Sequence]`.
- **2D / 3D / funções**: matrizes 2D, funções `lambda X, Y: ...` diretamente em `data=` ou `func=`, e pontos 3D `(x, y, z)` em `scatterplot`, `contour` e `surface`.

### Catálogo completo (`fp.plots`)
- **Comparação e composição**: `bar`, `lollipop`, `dumbbell`, `gantt`, `donut`, `treemap`, `radar`, `card`
- **Evolução e relação**: `lineplot`, `area`, `scatterplot` *(2D e 3D via `z=`, com `ellipse`/`ellipse_by`/`ellipse_groups`/`ellipse_style="dashed"|"soft"`, `frontier`, `diagonal`, `show_r`, `labels`)*
- **Distribuição e matrizes**: `hist` *(vertical/horizontal)*, `kdeplot` *(1D/2D)*, `boxplot`, `violinplot`, `ridgeline`, `swarmplot`, `heatmap`
- **Ciência, ML e Engenharia**: `contour`, `surface` *(3D ortográfica com relevo, CAD `wireframe=True` e `wireframe_shadow=True`)*

### Acabamento e leitura guiada (`fp.elements`)
- `header`, `board_header`, `footer`, `grid`, `format`, `labels`, `limits`, `ticks`, `scale`, `invert`, `legend`, `line`, `emphasis`, `interval`

### Relatórios Jupyter sem código (`themes/` e notebooks de exemplo)
- **`themes/amil.css`** e **`themes/amil-dark.css`**: folhas de estilo corporativas alinhadas aos presets `amil` e `amil-dark` para exportar notebooks limpos via `jupyter nbconvert --to html --no-input` (ou `webpdf`), com suporte a capa opcional (`.amil-cover`), callouts (`>`), badges `.pos`/`.neg` e rodapé automático.
- **`exemplos_amil.ipynb`** e **`guia_folioplots.ipynb`**: notebooks completos e prontos para rodar com boards e gráficos isolados.

## Publicação no PyPI

```bash
python -m build
twine check dist/*
twine upload dist/*
```
