"""Tests for the public pandas boundary of NicePoolWebView."""

import math

import pandas as pd
import pytest

from nicewidgets.nicepool_web_view.dataframe import dataframe_to_dataset


def test_dataframe_conversion_normalizes_missing_values_and_row_ids() -> None:
    frame = pd.DataFrame(
        {
            'row_id': [1, 2],
            'velocity': [1.5, math.nan],
            'accepted': [True, False],
        }
    )

    dataset = dataframe_to_dataset(frame, 'row_id')

    assert dataset == {
        'rowIdColumn': 'row_id',
        'rows': [
            {'row_id': '1', 'velocity': 1.5, 'accepted': True},
            {'row_id': '2', 'velocity': None, 'accepted': False},
        ],
    }


@pytest.mark.parametrize(
    ('frame', 'message'),
    [
        (pd.DataFrame({'row_id': [None], 'value': [1]}), 'missing row ID'),
        (pd.DataFrame({'row_id': [1, '1'], 'value': [1, 2]}), 'duplicate row ID'),
        (pd.DataFrame({'row_id': ['a'], 'value': [[1, 2]]}), 'must contain strings'),
        (pd.DataFrame({'row_id': ['a'], 'value': [math.inf]}), 'must contain strings'),
    ],
)
def test_dataframe_conversion_rejects_invalid_values(frame: pd.DataFrame, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        dataframe_to_dataset(frame, 'row_id')


def test_dataframe_conversion_requires_string_columns() -> None:
    frame = pd.DataFrame([['a', 1]], columns=['row_id', 2])

    with pytest.raises(TypeError, match='column names'):
        dataframe_to_dataset(frame, 'row_id')
