"""Tests for AG Grid boolean column normalization."""

from __future__ import annotations

from nicewidgets.aggrid_common.boolean_columns import normalize_boolean_edit_columns
from nicewidgets.aggrid_common.column_def import ColumnDef
from nicewidgets.tree_widget.config import TreeWidgetConfig
from nicewidgets.tree_widget.tree_widget import TreeWidget


def test_normalize_boolean_edit_columns_rewrites_checkbox_markers() -> None:
    cols = [
        {
            'field': 'accept',
            'editable': True,
            'cellRenderer': 'agCheckboxCellRenderer',
            'cellEditor': 'agCheckboxCellEditor',
        },
        {'field': 'name', 'editable': False},
    ]

    normalize_boolean_edit_columns(cols)

    assert cols[0]['cellDataType'] == 'boolean'
    assert cols[0]['editable'] is True
    assert 'cellRenderer' not in cols[0]
    assert 'cellEditor' not in cols[0]
    assert cols[1] == {'field': 'name', 'editable': False}


def test_tree_widget_normalizes_boolean_columns_at_init() -> None:
    tw = TreeWidget(
        [
            ColumnDef(field='row_id', headerName='ID'),
            ColumnDef(
                field='accept',
                headerName='Accept',
                extra={
                    'editable': True,
                    'cellDataType': 'boolean',
                    'cellRenderer': 'agCheckboxCellRenderer',
                },
            ),
        ],
        'row_id',
        [{'row_id': '/a', 'hierarchy_path': ['/a'], 'accept': True}],
        config=TreeWidgetConfig(enable_edit_on_double_click=True),
    )
    accept = next(c for c in tw._column_defs if c['field'] == 'accept')  # noqa: SLF001
    assert accept['cellDataType'] == 'boolean'
    assert accept['editable'] is True
    assert 'cellRenderer' not in accept

    opts = tw._build_aggrid_options()  # noqa: SLF001
    assert ':onCellDoubleClicked' in opts
    assert ':onCellEditingStopped' in opts
    assert ':onCellValueChanged' in opts
