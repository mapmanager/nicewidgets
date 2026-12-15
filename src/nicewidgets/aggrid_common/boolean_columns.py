"""Normalize AG Grid boolean columns for NiceGUI-editable toggles.

CloudScope and other hosts stay thin: they mark a column ``editable`` and
``cellDataType: 'boolean'`` (or legacy checkbox renderer/editor names).
TreeWidget/TableWidget apply this helper so the grid uses the native boolean
cell path NiceGUI documents, instead of a read-only checkbox renderer.
"""

from __future__ import annotations

from typing import Any


def normalize_boolean_edit_columns(column_defs: list[dict[str, Any]]) -> None:
    """Rewrite boolean column defs in place for toggleable NiceGUI/AG Grid cells.

    Args:
        column_defs: Mutable AG Grid ``columnDefs`` entries.

    Returns:
        None.
    """
    for col in column_defs:
        cell_type = col.get('cellDataType')
        renderer = col.get('cellRenderer')
        editor = col.get('cellEditor')
        is_bool = (
            cell_type == 'boolean'
            or renderer == 'agCheckboxCellRenderer'
            or editor == 'agCheckboxCellEditor'
        )
        if not is_bool:
            continue
        # Drop read-only / legacy checkbox markers; keep caller ``editable``.
        col.pop('cellRenderer', None)
        col.pop('cellEditor', None)
        col.pop(':cellRendererSelector', None)
        col.pop(':editable', None)
        col.pop('singleClickEdit', None)
        col['cellDataType'] = 'boolean'
