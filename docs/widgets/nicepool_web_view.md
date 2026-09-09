# NicePoolWebView

`NicePoolWebView` is the Python/NiceGUI adapter for the shared
`@mapmanager/nicepool` browser component. Python callers work with pandas,
typed dictionaries, callbacks, and row IDs; they do not convert data to JSON or
call JavaScript.

## Small example

```python
import pandas as pd
from nicegui import ui

from nicewidgets.nicepool_web_view import NicePoolSelectionDict, NicePoolWebView

frame = pd.DataFrame({
    'row_id': ['row-1', 'row-2', 'row-3'],
    'condition': ['control', 'treated', 'treated'],
    'velocity': [-1.2, 0.8, 2.4],
})

def selection_changed(selection: NicePoolSelectionDict) -> None:
    print(selection['selectedRowIds'])

view = NicePoolWebView(
    frame,
    row_id_column='row_id',
    on_selection=selection_changed,
)

ui.run()
```

The runnable version is `examples/nicepool_web_view/demo_app.py`.

## DataFrame requirements

- Column names must be unique, nonempty strings.
- Cells may contain strings, finite numbers, booleans, or missing values.
- Missing pandas values are preserved as missing values in the browser table.
- The named row-ID column must exist.
- Every row ID must be nonmissing and unique after conversion to a string.
- IDs received by selection callbacks are strings from that row-ID column.
- Calling `set_data()` completely resets selection, filters, and plot state.

Arrays, nested objects, timestamps, arbitrary Python objects, infinities, and
duplicate column names are rejected before reaching the browser.

## Controlling the view

Browser communication is asynchronous:

```python
await view.set_data(new_frame)

state = await view.get_state()
state['layout'] = '1x2'
await view.set_state(state)

plot_state = await view.get_plot_state()
plot_state['pointSize'] = 10
await view.set_plot_state(plot_state)

await view.set_selection(['row-1', 'row-3'], primary_row_id='row-1')
await view.clear_selection()
```

`get_state()` returns a `NicePoolStateDict`: schema version, layout, active plot
index, and exactly four `PlotStateDict` entries. Inactive plot slots remain in
the state. `get_plot_state()` and `set_plot_state()` operate on the active plot
unless a zero-based `plot_index` is supplied.

## Selection callbacks

`on_selection` receives a `NicePoolSelectionDict`:

```python
{
    'primaryRowId': 'row-1',
    'selectedRowIds': ['row-1', 'row-3'],
}
```

`primaryRowId` may be `None`. `selectedRowIds` contains unique stable IDs from
the current DataFrame.

## Integration notes

- Give the view a stable height. The constructor defaults to `70vh`; use its
  `height` argument when the host layout requires another size.
- Do not serve or register NicePool JavaScript yourself. The adapter serves its
  bundled, matching assets.
- Rebuild and synchronize the bundled assets whenever the NicePool package is
  updated; stale browser files can make the Python and browser APIs disagree.
- The adapter cache-busts its entry module so a restarted development app picks
  up newly bundled files.
- Theme ownership belongs to the host application. Call `set_theme()` when the
  application's light/dark theme changes.

NiceWidgets maintainers update the bundled browser files from a sibling
`mapmanager-web-components` checkout with:

```bash
uv run python scripts/nicepool_web_view/sync_web_assets.py
```

## API reference

::: nicewidgets.nicepool_web_view.NicePoolWebView

::: nicewidgets.nicepool_web_view.types.PlotStateDict

::: nicewidgets.nicepool_web_view.types.NicePoolStateDict

::: nicewidgets.nicepool_web_view.types.NicePoolSelectionDict
