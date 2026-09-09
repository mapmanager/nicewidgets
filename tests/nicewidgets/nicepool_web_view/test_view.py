"""Focused tests for NicePoolWebView's typed browser calls."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

from nicewidgets.nicepool_web_view.view import NicePoolWebView


def test_bundled_custom_element_assets_are_present() -> None:
    asset_directory = Path(__file__).parents[3] / 'src/nicewidgets/nicepool_web_view/web'

    assert (asset_directory / 'nicepool-element.js').is_file()
    assert list(asset_directory.glob('plotly.min-*.js'))


def test_selection_methods_use_the_public_browser_contract() -> None:
    async def exercise() -> None:
        view = object.__new__(NicePoolWebView)
        call = AsyncMock()
        view._call = call  # type: ignore[method-assign]
        view._known_row_ids = {'row-1', 'row-2'}

        await view.set_selection(['row-1', 'row-2'], primary_row_id='row-1')
        await view.clear_selection()

        assert call.await_args_list[0].args == (
            'setSelection',
            {'primaryRowId': 'row-1', 'selectedRowIds': ['row-1', 'row-2']},
        )
        assert call.await_args_list[1].args == ('clearSelection',)
        assert call.await_args_list[1].kwargs == {'has_argument': False}

    asyncio.run(exercise())


def test_selection_rejects_unknown_rows_before_browser_call() -> None:
    async def exercise() -> None:
        view = object.__new__(NicePoolWebView)
        view._call = AsyncMock()  # type: ignore[method-assign]
        view._known_row_ids = {'row-1'}

        try:
            await view.set_selection(['missing'])
        except ValueError as error:
            assert str(error) == "unknown row ID: 'missing'"
        else:
            raise AssertionError('unknown row ID was accepted')

        view._call.assert_not_awaited()

    asyncio.run(exercise())


def test_plot_state_defaults_to_the_active_slot() -> None:
    async def exercise() -> None:
        view = object.__new__(NicePoolWebView)
        plot_states = [{'plotType': 'scatter'}, {'plotType': 'swarm'}, {}, {}]
        view.get_state = AsyncMock(  # type: ignore[method-assign]
            return_value={
                'schemaVersion': 1,
                'layout': '1x2',
                'activePlotIndex': 1,
                'plots': plot_states,
            }
        )

        result = await view.get_plot_state()

        assert result['plotType'] == 'swarm'
        assert id(result) != id(plot_states[1])

    asyncio.run(exercise())
