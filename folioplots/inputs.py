"""inputs.py - Adaptador unificado de entradas (1D, 2D, 3D, categorico, numerico, datas, wide/long, dicts e funcoes)."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from scipy.stats import gaussian_kde


def is_datetime(series: Any) -> bool:
    """Retorna True se a sequencia contiver valores de data/hora."""
    s = pd.Series(series)
    return bool(pd.api.types.is_datetime64_any_dtype(s))


def is_categorical(series: Any) -> bool:
    """Retorna True se a sequencia for categorica, texto, booleana ou datetime."""
    s = pd.Series(series)
    return bool(
        pd.api.types.is_bool_dtype(s)
        or isinstance(s.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or pd.api.types.is_datetime64_any_dtype(s)
    )


def is_sequence_not_str(obj: Any) -> bool:
    """Retorna True para listas/tuplas/arrays (excluindo strings e bytes)."""
    return isinstance(obj, (list, tuple, np.ndarray, pd.Index, pd.Series)) and not isinstance(obj, (str, bytes))


def melt_wide_columns(
    df: pd.DataFrame,
    x: str | None,
    y_cols: Sequence[str],
    *,
    var_name: str = "_serie",
    value_name: str = "_valor",
) -> tuple[pd.DataFrame, str, str, str]:
    """Converte DataFrame wide `y=['col1', 'col2']` para formato long `(x, value, var)`."""
    y_list = [str(c) for c in y_cols]
    if x is None:
        df_tmp = df[y_list].copy()
        x_col = "_index"
        df_tmp[x_col] = df.index
    else:
        df_tmp = df[[x, *y_list]].copy()
        x_col = str(x)
    long_df = df_tmp.melt(id_vars=[x_col], value_vars=y_list, var_name=var_name, value_name=value_name)
    return long_df, x_col, value_name, var_name


def resolve_category_values(
    data: Any = None,
    x: Any = None,
    y: Any = None,
    *,
    order: Sequence[Any] | None = None,
    agg: str = "sum",
    chart_name: str = "grafico",
) -> tuple[list[Any], np.ndarray]:
    """Normaliza pares `(categorias, valores)` de dicts, Series, arrays ou DataFrames (1 ou 2 variaveis)."""
    if data is None:
        if x is not None and y is not None:
            raw_x, raw_y = list(x), list(y)
            if is_categorical(raw_y) and not is_categorical(raw_x):
                cats, vals = raw_y, np.asarray(raw_x, dtype=float)
            else:
                cats, vals = raw_x, np.asarray(raw_y, dtype=float)
        elif x is not None or y is not None:
            s = pd.Series(x if x is not None else y).dropna()
            counts = s.value_counts()
            cats = list(order) if order is not None else list(counts.index)
            vals = np.asarray([counts.get(k, 0) for k in cats], dtype=float)
            return cats, vals
        else:
            raise ValueError(f"Informe `data` ou `x`/`y` para `{chart_name}`.")
    elif isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
        cats = list(order) if order is not None else list(data.keys())
        vals = np.asarray([float(data.get(k, 0.0)) for k in cats], dtype=float)
        return cats, vals
    elif isinstance(data, pd.Series) and x is None and y is None:
        if is_categorical(data):
            counts = data.dropna().value_counts()
            cats = list(order) if order is not None else list(counts.index)
            vals = np.asarray([counts.get(k, 0) for k in cats], dtype=float)
            return cats, vals
        if not isinstance(data.index, pd.RangeIndex):
            cats = list(order) if order is not None else list(data.index)
            vals = np.asarray([float(data.get(k, 0.0)) for k in cats], dtype=float)
            return cats, vals
        counts = data.dropna().value_counts()
        cats = list(order) if order is not None else list(counts.index)
        vals = np.asarray([counts.get(k, 0) for k in cats], dtype=float)
        return cats, vals
    elif isinstance(data, pd.DataFrame):
        if x is None and y is None:
            if data.shape[1] >= 2:
                x, y = data.columns[0], data.columns[1]
            elif data.shape[1] == 1:
                x = data.columns[0]
            else:
                raise ValueError(f"DataFrame vazio informado para `{chart_name}`.")
        if x is None or y is None:
            col = x if x is not None else y
            counts = data[col].dropna().value_counts()
            cats = list(order) if order is not None else list(counts.index)
            vals = np.asarray([counts.get(k, 0) for k in cats], dtype=float)
            return cats, vals
        y_cat = is_categorical(data[y]) and not is_categorical(data[x])
        cat_col, num_col = (y, x) if y_cat else (x, y)
        grp = data.groupby(cat_col, observed=False)[num_col].agg(agg)
        cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))
        vals = np.asarray([float(grp.get(k, 0.0)) for k in cats], dtype=float)
        return cats, vals
    else:
        if x is None and y is None:
            s = pd.Series(data).dropna()
            if is_categorical(s):
                counts = s.value_counts()
                cats = list(order) if order is not None else list(counts.index)
                vals = np.asarray([counts.get(k, 0) for k in cats], dtype=float)
                return cats, vals
            cats = [str(i) for i in range(len(s))]
            vals = s.to_numpy(dtype=float)
            return cats, vals
        cats = list(data)
        vals = np.asarray(x if x is not None else y, dtype=float)

    if order is not None:
        val_map = dict(zip(cats, vals))
        cats = list(order)
        vals = np.asarray([float(val_map.get(k, 0.0)) for k in cats], dtype=float)

    return cats, vals


def resolve_surface_grid(
    data: Any = None,
    x: Any = None,
    y: Any = None,
    z: Any = None,
    *,
    Z: Any = None,
    func: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    xlim: tuple[float, float] = (-3.0, 3.0),
    ylim: tuple[float, float] = (-3.0, 3.0),
    resolution: int = 80,
    chart_name: str = "contour",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    """Normaliza malha 2D `(X, Y, Z)` a partir de funcao, matriz 2D, DataFrame (2D KDE ou 3D XYZ) ou arrays."""
    fn = func if func is not None else (data if callable(data) else None)
    if fn is not None:
        gx = np.linspace(float(xlim[0]), float(xlim[1]), int(resolution))
        gy = np.linspace(float(ylim[0]), float(ylim[1]), int(resolution))
        X, Y = np.meshgrid(gx, gy)
        Z_arr = np.asarray(fn(X, Y), dtype=float)
        return X, Y, Z_arr, "", ""

    mat = Z if Z is not None else data
    xlabel, ylabel = "", ""

    # Caso 1: DataFrame com colunas (x, y) [KDE 2D] ou (x, y, z) [interpolacao 3D] ou matriz 2D
    if isinstance(mat, pd.DataFrame):
        if x is not None and y is not None:
            xlabel, ylabel = str(x), str(y)
            cols = [x, y, z] if z is not None else [x, y]
            df_s = mat[cols].dropna()
            xv = df_s[x].to_numpy(dtype=float)
            yv = df_s[y].to_numpy(dtype=float)
            if z is not None:
                zv = df_s[z].to_numpy(dtype=float)
                X, Y, Z_arr = _interpolate_scattered(xv, yv, zv, resolution=int(resolution))
                return X, Y, Z_arr, xlabel, ylabel
            X, Y, Z_arr = _kde_2d_grid(xv, yv, resolution=int(resolution))
            return X, Y, Z_arr, xlabel, ylabel
        # DataFrame matriz numerica pura
        Z_arr = mat.to_numpy(dtype=float)
        if Z_arr.ndim != 2:
            raise ValueError(f"`{chart_name}` espera matriz 2D, funcao ou colunas `(x, y[, z])`.")
        try:
            gx = np.asarray(mat.columns, dtype=float)
            gy = np.asarray(mat.index, dtype=float)
        except (ValueError, TypeError):
            gx = np.linspace(float(xlim[0]), float(xlim[1]), Z_arr.shape[1])
            gy = np.linspace(float(ylim[0]), float(ylim[1]), Z_arr.shape[0])
        X, Y = np.meshgrid(gx, gy)
        return X, Y, Z_arr, xlabel, ylabel

    # Caso 2: Matriz 2D passada em `data` ou `Z`
    if mat is not None:
        arr_m = np.asarray(mat, dtype=float)
        if arr_m.ndim == 2:
            if x is not None and y is not None:
                xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
                X, Y = (xa, ya) if xa.ndim == 2 else np.meshgrid(xa, ya)
            else:
                gx = np.linspace(float(xlim[0]), float(xlim[1]), arr_m.shape[1])
                gy = np.linspace(float(ylim[0]), float(ylim[1]), arr_m.shape[0])
                X, Y = np.meshgrid(gx, gy)
            return X, Y, arr_m, xlabel, ylabel
        # Caso posicional `(x_1d, y_1d[, z_1d])` passado em `(data, x[, y])`
        if arr_m.ndim == 1 and x is not None:
            xv = arr_m
            yv = np.asarray(x, dtype=float)
            if y is not None:
                zv = np.asarray(y, dtype=float)
                if zv.ndim == 2:
                    X, Y = np.meshgrid(xv, yv)
                    return X, Y, zv, xlabel, ylabel
                X, Y, Z_arr = _interpolate_scattered(xv, yv, zv, resolution=int(resolution))
                return X, Y, Z_arr, xlabel, ylabel
            X, Y, Z_arr = _kde_2d_grid(xv, yv, resolution=int(resolution))
            return X, Y, Z_arr, xlabel, ylabel

    # Caso 3: `data=None`, arrays passados por palavra-chave `x=..., y=...[, z=...]`
    if x is not None and y is not None:
        xv = np.asarray(x, dtype=float)
        yv = np.asarray(y, dtype=float)
        if z is not None:
            zv = np.asarray(z, dtype=float)
            if zv.ndim == 2:
                X, Y = (xv, yv) if xv.ndim == 2 else np.meshgrid(xv, yv)
                return X, Y, zv, xlabel, ylabel
            X, Y, Z_arr = _interpolate_scattered(xv.ravel(), yv.ravel(), zv.ravel(), resolution=int(resolution))
            return X, Y, Z_arr, xlabel, ylabel
        X, Y, Z_arr = _kde_2d_grid(xv.ravel(), yv.ravel(), resolution=int(resolution))
        return X, Y, Z_arr, xlabel, ylabel

    raise ValueError(
        f"Informe `data` (matriz 2D, funcao ou DataFrame), `func=` ou arrays `x`, `y` (e opcionalmente `z`) para `{chart_name}`."
    )


def _kde_2d_grid(xv: np.ndarray, yv: np.ndarray, *, resolution: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estima densidade 2D KDE suavizada sobre malha regular."""
    mask = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[mask], yv[mask]
    if len(xv) < 3:
        raise ValueError("Sao necessarios pelo menos 3 pontos validos para estimar densidade 2D.")
    x_pad = (float(xv.max() - xv.min()) * 0.14) or 1.0
    y_pad = (float(yv.max() - yv.min()) * 0.14) or 1.0
    gx = np.linspace(float(xv.min()) - x_pad, float(xv.max()) + x_pad, int(resolution))
    gy = np.linspace(float(yv.min()) - y_pad, float(yv.max()) + y_pad, int(resolution))
    X, Y = np.meshgrid(gx, gy)
    try:
        kde = gaussian_kde(np.vstack([xv, yv]))
        Z_arr = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    except Exception:
        # Fallback gaussiano simples se matriz de covariancia for singular
        sx = float(np.std(xv)) or 1.0
        sy = float(np.std(yv)) or 1.0
        Z_arr = np.exp(-0.5 * (((X - np.mean(xv)) / sx) ** 2 + ((Y - np.mean(yv)) / sy) ** 2))
    return X, Y, Z_arr


def _interpolate_scattered(
    xv: np.ndarray, yv: np.ndarray, zv: np.ndarray, *, resolution: int = 80
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpola pontos espalhados `(x, y, z)` em uma malha 2D regular sem buracos NaN."""
    mask = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(zv)
    xv, yv, zv = xv[mask], yv[mask], zv[mask]
    if len(xv) < 4:
        raise ValueError("Sao necessarios pelo menos 4 pontos `(x, y, z)` para interpolar uma superficie.")
    gx = np.linspace(float(xv.min()), float(xv.max()), int(resolution))
    gy = np.linspace(float(yv.min()), float(yv.max()), int(resolution))
    X, Y = np.meshgrid(gx, gy)
    pts = np.column_stack([xv, yv])
    try:
        Z_lin = griddata(pts, zv, (X, Y), method="linear")
    except Exception:
        Z_lin = np.full_like(X, np.nan)
    if np.any(~np.isfinite(Z_lin)):
        Z_near = griddata(pts, zv, (X, Y), method="nearest")
        Z_arr = np.where(np.isfinite(Z_lin), Z_lin, Z_near)
    else:
        Z_arr = Z_lin
    return X, Y, np.asarray(Z_arr, dtype=float)
