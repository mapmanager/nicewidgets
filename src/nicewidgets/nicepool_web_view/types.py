"""Typed public contracts for :class:`NicePoolWebView`."""

from typing import Literal, TypedDict

type NicePoolScalar = str | int | float | bool | None
type NicePoolFilterValue = str | int | float | bool
type PlotType = Literal['scatter', 'swarm', 'box', 'violin', 'histogram', 'cumulativeHistogram']
type PlotLayout = Literal['1x1', '1x2', '2x1', '2x2']
type NicePoolTheme = Literal['dark', 'light']


class PlotStateDict(TypedDict):
    """Complete serializable configuration for one NicePool plot."""

    plotType: PlotType
    preFilters: dict[str, NicePoolFilterValue]
    xColumn: str
    yColumn: str
    groupColumn: str | None
    colorColumn: str | None
    useAbsoluteValue: bool
    removeValuesThreshold: float | None
    swarmJitterAmount: float
    swarmGroupOffset: float
    jitterSeed: int
    histogramBins: int
    showRaw: bool
    showMean: bool
    showErrorBars: bool
    errorBarType: Literal['std', 'sem']
    pointSize: int
    showLegend: bool
    legendPosition: Literal['bottom', 'right', 'top', 'left']
    showPlotlyToolbar: bool
    showHover: bool
    showAxes: bool
    showHorizontalGrid: bool
    showVerticalGrid: bool
    cvEpsilon: float


class NicePoolStateDict(TypedDict):
    """Complete serializable state for the four-slot NicePool workspace."""

    schemaVersion: Literal[1]
    layout: PlotLayout
    activePlotIndex: int
    plots: list[PlotStateDict]


class NicePoolSelectionDict(TypedDict):
    """Primary and multi-row selection returned by NicePool."""

    primaryRowId: str | None
    selectedRowIds: list[str]


class PlotPresetDict(TypedDict):
    """Named single-plot state shown in NicePool's preset control."""

    schemaVersion: Literal[1]
    name: str
    plotState: PlotStateDict


class NicePoolDatasetDict(TypedDict):
    """Internal browser dataset produced from a pandas DataFrame."""

    rowIdColumn: str
    rows: list[dict[str, NicePoolScalar]]
