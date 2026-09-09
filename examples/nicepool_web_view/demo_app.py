"""Small NiceGUI client for the reusable NicePoolWebView adapter."""

import pandas as pd
from nicegui import ui

from nicewidgets.nicepool_web_view import NicePoolSelectionDict, NicePoolWebView


def sample_data() -> pd.DataFrame:
    """Return a small table containing stable IDs and plottable columns."""
    return pd.DataFrame(
        {
            'row_id': [f'row-{index}' for index in range(1, 7)],
            'condition': ['control', 'control', 'treated', 'treated', 'recovery', 'recovery'],
            'time': [0, 1, 2, 3, 4, 5],
            'velocity': [-2.1, -0.7, 1.2, 2.8, 0.9, 1.7],
        }
    )


@ui.page('/')
def index_page() -> None:
    """Create one NicePool view using only the documented Python API."""
    status = ui.label('No rows selected')

    def selection_changed(selection: NicePoolSelectionDict) -> None:
        status.set_text(f"Selected: {selection['selectedRowIds']}")

    view = NicePoolWebView(
        sample_data(),
        row_id_column='row_id',
        on_selection=selection_changed,
    )
    ui.button('Clear selection', on_click=view.clear_selection)


ui.run(title='NicePoolWebView demo', reload=False)
