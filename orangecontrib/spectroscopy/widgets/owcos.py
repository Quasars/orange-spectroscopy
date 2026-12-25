import numpy as np
import pyqtgraph as pg
import colorcet
from AnyQt.QtCore import QRectF, Qt

from pyqtgraph import LabelItem

import Orange.data
from Orange.widgets.visualize.utils.customizableplot import (
    CommonParameterSetter,
    Updater,
)
from Orange.widgets.visualize.utils.plotutils import PlotItem, GraphicsView, AxisItem
from Orange.widgets.widget import OWWidget, Msg, Input, Output
from Orange.widgets import gui, settings

from orangewidget.utils import saveplot
from orangewidget.utils.visual_settings_dlg import VisualSettingsDialog
from orangecontrib.spectroscopy.data import getx
from orangecontrib.spectroscopy.widgets.owhyper import ImageColorLegend
from orangecontrib.spectroscopy.widgets.owspectra import InteractiveViewBox
from orangecontrib.spectroscopy.widgets.gui import (
    float_to_str_decimals as strdec,
    pixel_decimals,
)


# put calculation widgets outside the class for easier reuse
#   without the Orange framework or scripting
def sort_data(data):
    wn = getx(data)
    wn_sorting = np.argsort(wn)
    return data[:, wn_sorting]


# TODO check and use scikit-spectra from
#   https://github.com/hughesadam87/scikit-spectra/tree/master/skspec
#   also verify with corr2D R package  / doi: 10.18637/jss.v090.i03
def calc_cos(table1, table2):
    """Synchronous and asynchronous correlation, with mean spectra subtracted."""
    table1 = sort_data(table1)
    table2 = sort_data(table2)

    series1 = dynamic_spectra(table1.X)
    series2 = dynamic_spectra(table2.X)

    sync = correlation_2d(series1, series2, "Synchronous")
    asyn = correlation_2d(series1, series2, "Asynchronous")

    return sync, asyn, series1, series2, getx(table1), getx(table2)
    # TODO handle non continuous data (after cut widget)


# The 2D correlation types and reference spectra below follow mat2dcorr, a MATLAB
# toolbox for 2D correlation analysis by Peter Lasch (version 1.05, CC-BY-NC).
# Written from the formulas in its function twoDCOSY; the original code is at
# http://www.peter-lasch.de/2dcorr/mat2dcorr.m
COS_TYPES = (
    "Synchronous",
    "Asynchronous",
    "Pearson scaling",
    "Pareto scaling 0.75",
    "Pareto scaling 0.50",
    "Pareto scaling 0.25",
    "Disrelation",
    "Synchronous (FFT)",
    "Asynchronous (FFT)",
)

# Choices in the widget. Settings store their positions: only append new items.
REFERENCES = ("Mean spectrum", "First spectrum", "Last spectrum", "None")
PLOT_TYPES = (
    "Synchronous",
    "Asynchronous",
    "Synchronous (FFT)",
    "Asynchronous (FFT)",
    "Disrelation",
    "Pearson scaling",
    "Pareto scaling",
)
PARETO_POWERS = ("0.25", "0.50", "0.75")

SCALING_POWERS = {
    "Pearson scaling": 1,
    "Pareto scaling 0.75": 0.75,
    "Pareto scaling 0.50": 0.5,
    "Pareto scaling 0.25": 0.25,
}


def dynamic_spectra(spectra, reference="Mean spectrum"):
    """Subtract the reference spectrum from spectra (in rows)."""
    if reference == "None":
        return spectra
    if reference == "Mean spectrum":
        ref = spectra.mean(axis=0)
    elif reference == "First spectrum":
        ref = spectra[0]
    elif reference == "Last spectrum":
        ref = spectra[-1]
    else:
        raise ValueError(f"Unknown reference: {reference}")
    # a rounding error in the mean of a constant column would be scaled up to 1
    return np.where(np.ptp(spectra, axis=0) == 0, 0, spectra - ref)


def matmul(a, b):
    # numpy with Apple's Accelerate gives false warnings for valid products
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return a @ b


def correlation_2d(series1, series2, cos_type="Synchronous"):
    """2D correlation of dynamic spectra (in rows, ordered by perturbation).

    Rows of the result belong to columns of series1, columns to those of series2.
    """
    n = len(series1)

    if cos_type == "Synchronous":
        return matmul(series1.T, series2) / (n - 1)

    if cos_type == "Asynchronous":
        # Hilbert-Noda transformation matrix
        i, j = np.ogrid[:n, :n]
        hn = np.divide(1, np.pi * (j - i), out=np.zeros((n, n)), where=i != j)
        return matmul(matmul(series1.T, hn), series2) / (n - 1)

    if cos_type in SCALING_POWERS:
        power = SCALING_POWERS[cos_type]
        scale1 = np.sqrt((series1**2).mean(axis=0)) ** power
        scale2 = np.sqrt((series2**2).mean(axis=0)) ** power
        # columns without any variation correlate with nothing: keep them at 0
        scale1[scale1 == 0] = 1
        scale2[scale2 == 0] = 1
        # Pearson coefficients need n to stay within [-1, 1]
        norm = n if cos_type == "Pearson scaling" else n - 1
        return matmul((series1 / scale1).T, series2 / scale2) / norm

    if cos_type == "Disrelation":
        # only defined when both series have the same wavenumbers
        cross = matmul(series1.T, series2)
        diagonal = np.diagonal(cross)
        squared = np.outer(diagonal, diagonal) - cross**2
        return np.sqrt(np.maximum(squared, 0)) / (n - 1)

    if cos_type in ("Synchronous (FFT)", "Asynchronous (FFT)"):
        ft1 = np.fft.rfft(series1, axis=0)
        ft2 = np.fft.rfft(series2, axis=0)
        corr = 2 * matmul(ft1.T, ft2.conj()) / n**2
        return corr.real if cos_type == "Synchronous (FFT)" else corr.imag

    raise ValueError(f"Unknown 2D correlation type: {cos_type}")


def is_evenly_spaced(wavenumbers):
    """True if sorted wavenumbers are within a tenth of a step from an even grid."""
    even, step = np.linspace(
        wavenumbers[0], wavenumbers[-1], len(wavenumbers), retstep=True
    )
    return len(wavenumbers) < 3 or np.abs(wavenumbers - even).max() <= 0.1 * step


def matrix_to_table(matrix, data1, data2):
    """Table laid out as the plot: Data 1 in columns, Data 2 in rows."""
    domain = Orange.data.Domain(
        [Orange.data.ContinuousVariable(a.name) for a in data1.domain.attributes],
        metas=[Orange.data.ContinuousVariable("Data 2 wavenumber")],
    )
    table = Orange.data.Table.from_numpy(
        domain, matrix.T, metas=getx(data2).reshape(-1, 1)
    )
    table.name = "2D correlation matrix"
    return table


class ParameterSetter(CommonParameterSetter):
    LEFT_AXIS_LABEL, TOP_AXIS_LABEL = "Left axis title", "Top axis title"
    FIGTITLE_LABEL_SIZE = "Title font size"
    PLOT_BOX = "Figure and axes"

    @property
    def title_item(self):
        return self.master.fig_title

    def __init__(self, master):
        super().__init__()
        self.master: OWCos = master

    def update_setters(self):
        self.initial_settings = {
            self.PLOT_BOX: {
                self.TITLE_LABEL: {"Title": ("", "")},
                self.FIGTITLE_LABEL_SIZE: self.FONT_SETTING,
                self.TOP_AXIS_LABEL: {
                    self.TOP_AXIS_LABEL: ("", ""),
                },
                self.LEFT_AXIS_LABEL: {
                    self.LEFT_AXIS_LABEL: ("", ""),
                },
                self.AXIS_TITLE_LABEL: self.FONT_SETTING,
                self.AXIS_TICKS_LABEL: self.FONT_SETTING,
            },
            self.LABELS_BOX: {
                self.FONT_FAMILY_LABEL: self.FONT_FAMILY_SETTING,
            },
        }

        def update_top_axis(**settings):
            top_axis = self.master.top_plot.getAxis("top")
            top_axis.setLabel(settings[self.TOP_AXIS_LABEL])
            top_axis.resizeEvent(None)

        def update_left_axis(**settings):
            left_axis = self.master.left_plot.getAxis("left")
            left_axis.setLabel(settings[self.LEFT_AXIS_LABEL])
            left_axis.resizeEvent(None)

        def update_plot_title_font(**settings):
            font = Updater.change_font(self.title_item.item.font(), settings)
            self.title_item.item.setFont(font)
            self.title_item.item.setPlainText(self.title_item.text)

        def update_figtitle(**settings):
            title = self.master.fig_title
            title.setText(settings[self.TITLE_LABEL])
            title.resizeEvent(None)

        def update_axes_titles(**settings):
            Updater.update_axes_titles_font(self.axis_items, **settings)

        def update_axes_ticks(**settings):
            Updater.update_axes_ticks_font(self.axis_items, **settings)

        def update_font_family(**settings):
            for setter in update_plot_title_font, update_axes_titles, update_axes_ticks:
                setter(**settings)

        self._setters[self.PLOT_BOX] = {
            self.TITLE_LABEL: update_figtitle,
            self.FIGTITLE_LABEL_SIZE: update_plot_title_font,
            self.LEFT_AXIS_LABEL: update_left_axis,
            self.TOP_AXIS_LABEL: update_top_axis,
            self.AXIS_TITLE_LABEL: update_axes_titles,
            self.AXIS_TICKS_LABEL: update_axes_ticks,
        }
        self._setters[self.LABELS_BOX] = {
            self.FONT_FAMILY_LABEL: update_font_family,
        }

    @property
    def axis_items(self):
        return [
            self.master.left_plot.getAxis("left"),
            self.master.top_plot.getAxis("top"),
            self.master.cbarCOS.axis,
        ]


class COS2DViewBox(InteractiveViewBox):
    def autoRange2(self):
        if self is not self.graph.cos2Dplot.vb:
            super().autoRange()
            self.graph.cos2Dplot.vb.autoRange()
        else:
            super().autoRange()

    def suggestPadding(self, axis):
        return 0


class OWCos(OWWidget):
    # Widget's name as displayed in the canvas
    name = "2D Correlation Plot"

    # Short widget description
    description = "Perform 2D correlation analysis with series spectra"

    icon = "icons/2dcos.svg"

    graph_name = "plotview"  # need this to show the save button

    # Define inputs and outputs
    class Inputs:
        data1 = Input("Data 1", Orange.data.Table, default=True)
        data2 = Input("Data 2", Orange.data.Table, default=True)

    class Outputs:
        corr_matrix = Output("2D correlation matrix", Orange.data.Table, dynamic=False)

    class Error(OWWidget.Error):
        empty_data = Msg("Input data is empty.")
        different_lengths = Msg("Inputs have different numbers of spectra ({} and {}).")
        too_few_spectra = Msg("At least two spectra are needed.")
        different_wavenumbers = Msg("Disrelation needs inputs with equal wavenumbers.")

    settingsHandler = settings.DomainContextHandler()
    selector = settings.Setting(0)
    pareto_power = settings.Setting(1)
    reference = settings.Setting(0)
    isonum = settings.Setting(5)
    visual_settings = settings.Setting({}, schema_only=True)

    # autocommit = settings.Setting(True)

    want_main_area = True
    resizing_enabled = True

    class Warning(OWWidget.Warning):
        nodata = Msg("No useful data on input!")
        uneven_wavenumbers = Msg(
            "Wavenumbers are not evenly spaced: positions in the map are inexact. "
            "Use Interpolate first."
        )
        missing_values = Msg(
            "Data has missing values: the map is incomplete. Use Interpolate first."
        )

    def __init__(self):
        super().__init__()
        self.parameter_setter = ParameterSetter(self)
        VisualSettingsDialog(self, self.parameter_setter.initial_settings)

        self.cosmat = None
        self.corr_table = None
        self.data1 = None
        self.data2 = None

        # control area
        radios = gui.radioButtons(
            self.controlArea,
            self,
            "selector",
            box="Plot type",
            callback=self.commit,
        )
        for plot_type in PLOT_TYPES:
            if plot_type != "Pareto scaling":
                gui.appendRadioButton(radios, plot_type)
                continue
            line = gui.hBox(radios)
            gui.appendRadioButton(radios, plot_type, insertInto=line)
            gui.comboBox(
                line,
                self,
                "pareto_power",
                items=PARETO_POWERS,
                callback=self.pareto_power_changed,
            )
        gui.comboBox(
            self.controlArea,
            self,
            "reference",
            items=REFERENCES,
            box="Reference",
            callback=self.commit,
        )

        self.isocurve_spin = gui.spin(
            self.controlArea,
            self,
            "isonum",
            minv=0,
            maxv=9,
            step=1,
            label="Number of curves",
            box="Isocurves",
            callback=self.plotCOS,
        )
        gui.rubber(self.controlArea)
        self.cursorPos = gui.label(self.controlArea, self, "", box="Crosshair")

        # plotting
        crosspen = pg.mkPen(color=(155, 155, 155), width=0.7)

        self.plotview = GraphicsView()
        self.ci = ci = pg.GraphicsLayout()
        self.plotview.scene().sigMouseMoved.connect(self.mouse_moved_viewhelpers)

        self.plotview.setCentralItem(ci)

        ci.layout.setColumnStretchFactor(0, 1)
        ci.layout.setRowStretchFactor(0, 1)
        ci.layout.setColumnStretchFactor(1, 5)
        ci.layout.setRowStretchFactor(1, 5)

        # image
        self.cos2Dplot = PlotItem(
            viewBox=COS2DViewBox(self),
            axisItems={
                "left": AxisItem("left"),
                "bottom": AxisItem("bottom"),
                "right": AxisItem("right"),
                "top": AxisItem("top"),
            },
        )
        self.cos2Dplot.buttonsHidden = True
        ci.addItem(self.cos2Dplot, row=1, col=1)
        self.cos2Dplot.getAxis("left").setStyle(showValues=False)
        self.cos2Dplot.showAxis("top")
        self.cos2Dplot.showAxis("right")
        self.cos2Dplot.getAxis("top").setStyle(showValues=False)
        self.cos2Dplot.getAxis("right").setStyle(showValues=False)
        self.cos2Dplot.getAxis("bottom").setStyle(showValues=False)
        self.cos2Dplot.vb.border = 1
        self.cos2Dplot.vb.setAspectLocked(lock=True, ratio=1)
        self.cos2Dplot.vb.setMouseMode(pg.ViewBox.RectMode)
        # crosshair initialization
        self.vLine = pg.InfiniteLine(angle=90, movable=False, pen=crosspen)
        self.hLine = pg.InfiniteLine(angle=0, movable=False, pen=crosspen)
        self.vLine.setZValue(1000)

        # top spectrum plot
        self.top_plot = PlotItem(
            viewBox=COS2DViewBox(self),
            axisItems={
                "left": AxisItem("left"),
                "bottom": AxisItem("bottom"),
                "right": AxisItem("right"),
                "top": AxisItem("top"),
            },
        )
        ci.addItem(self.top_plot, row=0, col=1)
        # visual settings
        self.top_plot.showAxis("right")
        self.top_plot.showAxis("top")
        self.top_plot.getAxis("left").setStyle(showValues=False)
        self.top_plot.getAxis("right").setStyle(showValues=False)
        self.top_plot.getAxis("bottom").setStyle(showValues=False)
        # interactive behavior settings
        self.top_plot.vb.setMouseEnabled(x=True, y=False)
        self.top_plot.enableAutoRange(axis='x')
        self.top_plot.setAutoVisible(x=True)
        self.top_plot.buttonsHidden = True
        self.top_plot.setXLink(self.cos2Dplot)
        # crosshair
        self.top_vLine = pg.InfiniteLine(angle=90, movable=False, pen=crosspen)
        self.top_vLine.setZValue(1000)

        # left spectrum plot
        self.left_plot = PlotItem(
            viewBox=COS2DViewBox(self),
            axisItems={
                "left": AxisItem("left"),
                "bottom": AxisItem("bottom"),
                "right": AxisItem("right"),
                "top": AxisItem("top"),
            },
        )
        ci.addItem(self.left_plot, row=1, col=0)
        # visual settings
        self.left_plot.showAxis("right")
        self.left_plot.showAxis("top")
        self.left_plot.getAxis("right").setStyle(showValues=False)
        # self.left_plot.getAxis("right").setPen(color='k')
        self.left_plot.getAxis("top").setStyle(showValues=False)
        self.left_plot.getAxis("bottom").setStyle(showValues=False)
        # self.left_plot.setLabel({"top": "Average spectrum"})
        # interactive behavior settings
        self.left_plot.vb.setMouseEnabled(x=False, y=True)
        self.left_plot.enableAutoRange(axis='y')
        self.left_plot.setAutoVisible(y=True)
        self.left_plot.buttonsHidden = True
        self.left_plot.setYLink(self.cos2Dplot)
        self.left_plot.getViewBox().invertX(True)
        # crosshair
        self.left_hLine = pg.InfiniteLine(angle=0, movable=False, pen=crosspen)
        self.left_hLine.setZValue(1000)

        # colorbar
        self.cbarCOS = ImageColorLegend()
        ci.layout.addItem(self.cbarCOS, 1, 3, 1, 1, alignment=Qt.AlignLeft)

        # moving, resizing and zooming events handling
        self.cos2Dplot.vb.sigRangeChanged.connect(self.update_crosshair)
        self.cos2Dplot.vb.sigResized.connect(self.update_crosshair)

        self.mainArea.layout().addWidget(self.plotview)

        self.important_decimals = 1, 1

        # figure title
        # TODO Orange should implement dark mode change for LabelItem
        self.fig_title = LabelItem(color=(0, 0, 0))
        self.plotview.addItem(self.fig_title)

        # gui.auto_commit(self.controlArea, self, "autocommit", "Apply")

    # TODO - implement the aspect ratio lock for the 2D plot
    #   initialize the widget with the right aspect ratio so that
    #   the pixel is square keep the pixels always square, especially
    #   when changing the widget size
    # TODO - zooming would be better with no scrolling but rather selecting
    #   a range on top or lef or a square on 2D plot
    # TODO - implement rescale Y after zoom
    # TODO make crosshair a black/white double line for better visibility
    # TODO save images with higher resolution by default
    # TODO add ParameterSetter class for using the new fancy GUI
    # TODO optimize initial figure annotations
    # TODO rescale on connect/disconnect

    @Inputs.data1
    def set_data1(self, dataset):
        self.data1 = dataset

    @Inputs.data2
    def set_data2(self, dataset):
        self.data2 = dataset

    def set_visual_settings(self, key, value):
        self.parameter_setter.set_parameter(key, value)
        self.visual_settings[key] = value

    def handleNewSignals(self):
        self.commit()

    def calculate(self):
        self.Error.clear()
        self.Warning.clear()
        self.cosmat = None
        self.corr_table = None

        d1 = self.data1
        d2 = self.data2
        if d1 is None:
            d1, d2 = d2, d1

        if not d2:
            d2 = d1

        if (
            not d1
            or not d2
            or not d1.X.size
            or not d2.X.size
            or np.all(np.isnan(d1.X))
            or np.all(np.isnan(d2.X))
        ):
            self.Error.empty_data()
            return
        if len(d1) != len(d2):
            self.Error.different_lengths(len(d1), len(d2))
            return
        if len(d1) < 2:
            self.Error.too_few_spectra()
            return

        d1, d2 = sort_data(d1), sort_data(d2)
        wn1, wn2 = getx(d1), getx(d2)
        same_wavenumbers = np.array_equal(wn1, wn2)

        cos_type = PLOT_TYPES[self.selector]
        if cos_type == "Pareto scaling":
            cos_type += " " + PARETO_POWERS[self.pareto_power]
        if cos_type == "Disrelation" and not same_wavenumbers:
            self.Error.different_wavenumbers()
            return

        reference = REFERENCES[self.reference]
        matrix = correlation_2d(
            dynamic_spectra(d1.X, reference), dynamic_spectra(d2.X, reference), cos_type
        )
        if not (is_evenly_spaced(wn1) and is_evenly_spaced(wn2)):
            self.Warning.uneven_wavenumbers()
        if np.isnan(d1.X).any() or np.isnan(d2.X).any():
            self.Warning.missing_values()
            if np.isnan(matrix).all():
                return  # nothing to show

        self.cosmat = matrix, d1.X, d2.X, wn1, wn2
        self.corr_table = matrix_to_table(matrix, d1, d2)

    def mouse_moved_viewhelpers(self, pos):
        if self.cos2Dplot.sceneBoundingRect().contains(pos):
            mousePoint = self.cos2Dplot.vb.mapSceneToView(pos)
            self.setCrosshairPos(mousePoint.x(), mousePoint.y())

        if self.left_plot.sceneBoundingRect().contains(pos):
            mousePoint = self.left_plot.vb.mapSceneToView(pos)
            self.setCrosshairPos(None, mousePoint.y())

        if self.top_plot.sceneBoundingRect().contains(pos):
            mousePoint = self.top_plot.vb.mapSceneToView(pos)
            self.setCrosshairPos(mousePoint.x(), None)

    def setCrosshairPos(self, x, y):
        if x is not None:
            self.vLine.setPos(x)
            self.top_vLine.setPos(x)

        if y is not None:
            self.left_hLine.setPos(y)
            self.hLine.setPos(y)

        x = 'None' if x is None else strdec(x, self.important_decimals[0])
        y = 'None' if y is None else strdec(y, self.important_decimals[1])

        self.cursorPos.setText(f"{x}, {y}")

    def update_crosshair(self):
        self.important_decimals = pixel_decimals(self.cos2Dplot.vb)

    def pareto_power_changed(self):
        self.selector = PLOT_TYPES.index("Pareto scaling")
        self.commit()

    def plot_type_change(self):
        self.commit()

    def plotCOS(self):
        self.cos2Dplot.clear()
        self.left_plot.clear()
        self.top_plot.clear()

        p = pg.mkPen('r', width=2)

        if self.cosmat is not None:
            cosmat, topSP, leftSP, topSPwn, leftSPwn = self.cosmat

            colors = np.array(colorcet.diverging_bwr_40_95_c42) * 255
            COSimage = pg.ImageItem(image=cosmat)
            level_max = np.nanmax(np.absolute(cosmat))
            COSimage.setLevels([-level_max, level_max])
            COSimage.setLookupTable(colors)

            self.cos2Dplot.addItem(COSimage)
            self.cos2Dplot.addItem(self.vLine, ignoreBounds=True)
            self.cos2Dplot.addItem(self.hLine, ignoreBounds=True)

            # adding iso curves
            # TODO make this multi threaded because big images slow the widget down very much
            #   good example in owtranspose
            levels = np.linspace(start=0, stop=level_max, num=self.isonum + 2)
            iso_pen_pos = pg.mkPen(color=(50, 50, 50), width=1)
            iso_pen_neg = pg.mkPen(color=(50, 50, 50), width=1, style=Qt.DashLine)
            for level in levels[1:]:
                ic = pg.IsocurveItem(data=cosmat, level=level, pen=iso_pen_pos)
                ic.setParentItem(COSimage)
                ic = pg.IsocurveItem(data=cosmat, level=-level, pen=iso_pen_neg)
                ic.setParentItem(COSimage)

            COSimage.setRect(
                QRectF(
                    topSPwn.min(),
                    leftSPwn.min(),
                    (topSPwn.max() - topSPwn.min()),
                    (leftSPwn.max() - leftSPwn.min()),
                )
            )

            self.cbarCOS.set_range(-level_max, level_max)
            self.cbarCOS.set_colors(colors)

            left_indices = np.linspace(
                0, len(leftSP) - 1, min(100, len(leftSP)), dtype=int
            )

            for s in leftSP[left_indices]:
                pt = pg.PlotCurveItem(
                    s, leftSPwn, pen=pg.mkPen(color=(50, 50, 50), width=0.5)
                )
                self.left_plot.addItem(pt, ignoreBounds=True)

            self.left_plot.plot(leftSP.mean(axis=0), leftSPwn, pen=p)
            self.left_plot.addItem(self.left_hLine)

            self.left_plot.setXRange(np.nanmin(leftSP), np.nanmax(leftSP))

            top_indices = np.linspace(
                0, len(topSP) - 1, min(100, len(topSP)), dtype=int
            )

            for s in topSP[top_indices]:
                pt = pg.PlotCurveItem(
                    topSPwn, s, pen=pg.mkPen(color=(50, 50, 50), width=0.5)
                )
                self.top_plot.addItem(pt, ignoreBounds=True)

            self.top_plot.plot(topSPwn, topSP.mean(axis=0), pen=p)
            self.top_plot.addItem(self.top_vLine)

            self.top_plot.setYRange(np.nanmin(topSP), np.nanmax(topSP))

    def hideitems_for_saving(self):
        self.hLine.hide()
        self.vLine.hide()
        self.left_hLine.hide()
        self.top_vLine.hide()

    def showitems(self):
        self.hLine.show()
        self.vLine.show()
        self.left_hLine.show()
        self.top_vLine.show()

    def save_graph(self):
        try:
            self.hideitems_for_saving()
            saveplot.save_plot(self.plotview, self.graph_writers)
        finally:
            self.showitems()

    def commit(self):
        self.calculate()
        self.plotCOS()
        self.Outputs.corr_matrix.send(self.corr_table)


if __name__ == "__main__":  # pragma: no cover
    # pylint: disable=ungrouped-imports
    from Orange.widgets.utils.widgetpreview import WidgetPreview

    data1 = Orange.data.Table("collagen")[100:230]
    data2 = Orange.data.Table("collagen")[600:730]
    WidgetPreview(OWCos).run(set_data1=data1, set_data2=data2)
