"""NiceGUI adapter for the framework-neutral NicePool Custom Element."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pandas as pd
from nicegui import app, events, ui

from .dataframe import dataframe_to_dataset
from .types import (
    NicePoolSelectionDict,
    NicePoolStateDict,
    NicePoolTheme,
    PlotPresetDict,
    PlotStateDict,
)

_ASSET_DIRECTORY = Path(__file__).resolve().parent / 'web'
_ASSET_URL = '/nicepool-web-assets'
_ENTRY_MODULE = _ASSET_DIRECTORY / 'nicepool-element.js'
_ASSETS_REGISTERED = False

type SelectionCallback = Callable[[NicePoolSelectionDict], object]
type StateCallback = Callable[[NicePoolStateDict], object]
type ThemeCallback = Callable[[NicePoolTheme], object]


def _register_assets() -> None:
    """Register bundled browser assets once for the current NiceGUI process."""
    global _ASSETS_REGISTERED
    if _ASSETS_REGISTERED:
        return
    if not _ENTRY_MODULE.is_file():
        raise RuntimeError(
            'NicePool browser assets are missing from nicewidgets; reinstall nicewidgets or rebuild its NicePool assets'
        )
    app.add_static_files(_ASSET_URL, _ASSET_DIRECTORY)
    _ASSETS_REGISTERED = True


class NicePoolWebView:
    """Embed NicePool in NiceGUI while keeping browser details private.

    The view owns one authoritative pandas table. Constructing it schedules the
    initial table replacement after the page is connected. Public control
    methods are asynchronous because they cross the Python/browser boundary.

    Args:
        dataframe: Initial authoritative table. Cells may contain strings,
            finite numbers, booleans, or missing values.
        row_id_column: Column containing stable, nonmissing, unique row IDs.
            IDs are exposed to callbacks as strings.
        on_selection: Optional callback receiving user-driven row selection.
        on_state: Optional callback receiving user-driven workspace state.
        on_theme: Optional callback receiving ``'dark'`` or ``'light'``.
        height: CSS height for the embedded widget. The default gives Plotly a
            stable initial drawing area and may be overridden by the host.

    Raises:
        TypeError: If the DataFrame contains unsupported columns or values.
        ValueError: If the row-ID contract is invalid.
        RuntimeError: If bundled NicePool browser assets are unavailable.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        *,
        row_id_column: str,
        on_selection: SelectionCallback | None = None,
        on_state: StateCallback | None = None,
        on_theme: ThemeCallback | None = None,
        height: str = '70vh',
    ) -> None:
        _register_assets()
        self._row_id_column = row_id_column
        self._dataset = dataframe_to_dataset(dataframe, row_id_column)
        self._known_row_ids = {str(row[row_id_column]) for row in self._dataset['rows']}
        asset_version = _ENTRY_MODULE.stat().st_mtime_ns
        ui.add_head_html(
            f'<script type="module" src="{_ASSET_URL}/nicepool-element.js?v={asset_version}"></script>',
            shared=True,
        )
        self.element = ui.element('nice-pool').style(f'width: 100%; height: {height};')
        if on_selection is not None:
            self.element.on(
                'nicepool-selection-change',
                lambda event: on_selection(cast(NicePoolSelectionDict, self._event_detail(event))),
                ['detail'],
            )
        if on_state is not None:
            self.element.on(
                'nicepool-state-change',
                lambda event: on_state(cast(NicePoolStateDict, self._event_detail(event))),
                ['detail'],
            )
        if on_theme is not None:
            self.element.on(
                'nicepool-theme-change',
                lambda event: on_theme(cast(NicePoolTheme, self._event_value(event))),
                ['detail'],
            )
        ui.timer(0, self._initialize, once=True)

    @staticmethod
    def _event_detail(event: events.GenericEventArguments) -> dict[str, Any]:
        value = NicePoolWebView._event_value(event)
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _event_value(event: events.GenericEventArguments) -> Any:
        return event.args.get('detail') if isinstance(event.args, dict) else None

    async def _initialize(self) -> None:
        await self._call('setData', self._dataset)

    async def _call(self, method: str, argument: object | None = None, *, has_argument: bool = True) -> Any:
        argument_source = json.dumps(argument, allow_nan=False) if has_argument else ''
        return await self.element.client.run_javascript(
            f"""
            await customElements.whenDefined('nice-pool');
            const element = getHtmlElement({self.element.id});
            return element.{method}({argument_source});
            """,
            timeout=10.0,
        )

    async def set_data(self, dataframe: pd.DataFrame, *, row_id_column: str | None = None) -> None:
        """Replace the complete dataset and reset state and selection.

        Args:
            dataframe: New authoritative table following the constructor's
                scalar-value and column-name requirements.
            row_id_column: Stable unique ID column. When omitted, reuse the
                column supplied to the constructor.

        Raises:
            TypeError: If the DataFrame contains unsupported values.
            ValueError: If the row-ID contract is invalid.
        """
        resolved_row_id = self._row_id_column if row_id_column is None else row_id_column
        dataset = dataframe_to_dataset(dataframe, resolved_row_id)
        await self._call('setData', dataset)
        self._dataset = dataset
        self._row_id_column = resolved_row_id
        self._known_row_ids = {str(row[resolved_row_id]) for row in dataset['rows']}

    async def reload_data(self) -> None:
        """Reload the current table, resetting all plot state and selection."""
        await self._call('setData', self._dataset)

    async def get_state(self) -> NicePoolStateDict:
        """Return the complete layout, active plot, and four plot states.

        Returns:
            A typed workspace mapping with ``schemaVersion``, ``layout``,
            ``activePlotIndex``, and exactly four entries in ``plots``.
        """
        return cast(NicePoolStateDict, await self._call('getState', has_argument=False))

    async def set_state(self, state: NicePoolStateDict) -> None:
        """Atomically replace the complete four-plot workspace state.

        Args:
            state: Complete state previously returned by :meth:`get_state` or
                constructed according to :class:`NicePoolStateDict`.
        """
        await self._call('setState', state)

    async def get_plot_state(self, plot_index: int | None = None) -> PlotStateDict:
        """Return an independent copy of one plot configuration.

        Args:
            plot_index: Zero-based plot slot. When omitted, use the active plot.

        Returns:
            A complete plot configuration safe for caller mutation.

        Raises:
            IndexError: If ``plot_index`` is outside the four available slots.
        """
        state = await self.get_state()
        resolved_index = state['activePlotIndex'] if plot_index is None else plot_index
        if resolved_index not in range(4):
            raise IndexError('plot_index must be between 0 and 3')
        return deepcopy(state['plots'][resolved_index])

    async def set_plot_state(self, plot_state: PlotStateDict, plot_index: int | None = None) -> None:
        """Replace one plot configuration without changing other plot slots.

        Args:
            plot_state: Complete plot configuration matching the active dataset.
            plot_index: Zero-based plot slot. When omitted, use the active plot.

        Raises:
            IndexError: If ``plot_index`` is outside the four available slots.
        """
        state = await self.get_state()
        resolved_index = state['activePlotIndex'] if plot_index is None else plot_index
        if resolved_index not in range(4):
            raise IndexError('plot_index must be between 0 and 3')
        state['plots'][resolved_index] = deepcopy(plot_state)
        await self.set_state(state)

    async def get_selection(self) -> NicePoolSelectionDict:
        """Return the current primary and multi-row selection."""
        return cast(NicePoolSelectionDict, await self._call('getSelection', has_argument=False))

    async def set_selection(self, row_ids: Sequence[str], *, primary_row_id: str | None = None) -> None:
        """Replace the selected rows using stable IDs from the row-ID column.

        Args:
            row_ids: Stable row IDs to select. Each value must identify a row in
                the current DataFrame.
            primary_row_id: Optional primary row. NicePool adds it to the
                selected set when necessary. ``None`` leaves no primary row.

        Raises:
            TypeError: If an ID is not a string.
            ValueError: If an ID is absent from the current DataFrame.
        """
        if isinstance(row_ids, str):
            raise TypeError('row_ids must be a sequence of row-ID strings, not one string')
        selected = list(row_ids)
        if any(not isinstance(row_id, str) for row_id in selected):
            raise TypeError('every selected row ID must be a string')
        unknown = next((row_id for row_id in selected if row_id not in self._known_row_ids), None)
        if unknown is not None:
            raise ValueError(f'unknown row ID: {unknown!r}')
        if primary_row_id is not None:
            self._validate_row_id(primary_row_id)
        selection: NicePoolSelectionDict = {
            'primaryRowId': primary_row_id,
            'selectedRowIds': selected,
        }
        await self._call('setSelection', selection)

    async def set_primary_selection(self, row_id: str | None) -> None:
        """Select one primary row, or clear selection when ``row_id`` is ``None``.

        Args:
            row_id: Stable ID from the configured DataFrame row-ID column.

        Raises:
            TypeError: If ``row_id`` is not a string or ``None``.
            ValueError: If the ID is absent from the current DataFrame.
        """
        if row_id is not None:
            self._validate_row_id(row_id)
        await self._call('setPrimarySelection', row_id)

    async def clear_selection(self) -> None:
        """Clear selection through the same browser path as the GUI button."""
        await self._call('clearSelection', has_argument=False)

    async def set_theme(self, theme: NicePoolTheme) -> None:
        """Apply a light or dark theme to controls and Plotly.

        Args:
            theme: Either ``'light'`` or ``'dark'``.
        """
        await self._call('setTheme', theme)

    async def set_plot_presets(self, presets: Sequence[PlotPresetDict]) -> None:
        """Replace the plot presets shown by the NicePool controls.

        Args:
            presets: Named single-plot configurations matching the current table.
        """
        await self._call('setPlotPresets', list(presets))

    def _validate_row_id(self, row_id: str) -> None:
        """Reject malformed or unknown external row identity."""
        if not isinstance(row_id, str):
            raise TypeError('row ID must be a string')
        if row_id not in self._known_row_ids:
            raise ValueError(f'unknown row ID: {row_id!r}')
