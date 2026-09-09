"""Pandas conversion at the private NicePool browser boundary."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .types import NicePoolDatasetDict, NicePoolScalar


def _scalar_value(value: Any, *, row_index: int, column: str) -> NicePoolScalar:
    """Return one supported browser scalar or raise a contextual error."""
    if isinstance(value, np.generic):
        value = value.item()
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        return None
    if isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise TypeError(
        f'row {row_index} column {column!r} must contain strings, finite numbers, booleans, or missing values'
    )


def dataframe_to_dataset(frame: pd.DataFrame, row_id_column: str) -> NicePoolDatasetDict:
    """Validate and convert a DataFrame for the internal browser boundary.

    Args:
        frame: Authoritative table. Column names must be unique strings and cell
            values must be strings, finite numbers, booleans, or missing values.
        row_id_column: Column containing stable, nonmissing, unique row IDs.
            IDs are converted to strings before uniqueness is checked.

    Returns:
        An internal dataset mapping accepted by the NicePool Custom Element.

    Raises:
        TypeError: If the table, column names, or cell values are unsupported.
        ValueError: If the row-ID column is absent or contains invalid IDs.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('frame must be a pandas DataFrame')
    if not isinstance(row_id_column, str) or not row_id_column:
        raise ValueError('row_id_column must be a nonempty string')
    if not frame.columns.is_unique:
        raise ValueError('DataFrame column names must be unique')
    if any(not isinstance(column, str) or not column for column in frame.columns):
        raise TypeError('DataFrame column names must be nonempty strings')
    if row_id_column not in frame.columns:
        raise ValueError(f'unknown row-ID column: {row_id_column!r}')

    columns = list(frame.columns)
    row_id_index = columns.index(row_id_column)
    seen_ids: set[str] = set()
    rows: list[dict[str, NicePoolScalar]] = []
    for row_index, source_values in enumerate(frame.itertuples(index=False, name=None)):
        values = [
            _scalar_value(value, row_index=row_index, column=column)
            for column, value in zip(columns, source_values, strict=True)
        ]
        raw_id = values[row_id_index]
        if raw_id is None:
            raise ValueError(f'row {row_index} has a missing row ID in {row_id_column!r}')
        row_id = str(raw_id)
        if not row_id:
            raise ValueError(f'row {row_index} has an empty row ID in {row_id_column!r}')
        if row_id in seen_ids:
            raise ValueError(f'duplicate row ID after string conversion: {row_id!r}')
        seen_ids.add(row_id)
        values[row_id_index] = row_id
        rows.append(dict(zip(columns, values, strict=True)))
    return {'rowIdColumn': row_id_column, 'rows': rows}
