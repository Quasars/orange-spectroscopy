import os
import tempfile
import warnings

import numpy
import numpy as np
import pyqtgraph as pg

import Orange
from Orange.widgets.tests.base import WidgetTest
from orangecontrib.spectroscopy.data import getx
from orangecontrib.spectroscopy.widgets.owcos import (
    COS_TYPES,
    PARETO_POWERS,
    PLOT_TYPES,
    REFERENCES,
    SPACINGS,
    OWCos,
    calc_cos,
    contour_levels,
    correlation_2d,
    dynamic_spectra,
    is_evenly_spaced,
    sort_data,
)


class TestOWCOS(WidgetTest):
    # make test data
    WN = Orange.data.Domain([Orange.data.ContinuousVariable(str(w)) for w in [3, 1, 2]])
    X1 = np.array([[1, 2, 3], [4, 5, 6]])
    X2 = np.array([[2, 3, 4], [6, 7, 8]])

    DATA1 = Orange.data.Table.from_numpy(WN, X1)
    DATA2 = Orange.data.Table.from_numpy(WN, X2)

    def setUp(self):
        self.widget = self.create_widget(OWCos)

    def test_calc_cos(self):
        cos = calc_cos(self.DATA1, self.DATA2)
        numpy.testing.assert_array_equal(cos[0], np.full((3, 3), 6.0))

        # two mean-centred spectra have no asynchronous part
        numpy.testing.assert_array_almost_equal(cos[1], np.zeros((3, 3)))

        numpy.testing.assert_array_equal(cos[2], [[-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]])

        numpy.testing.assert_array_equal(cos[3], [[-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]])

        numpy.testing.assert_array_equal(cos[4], [1.0, 2.0, 3.0])

        numpy.testing.assert_array_equal(cos[5], [1.0, 2.0, 3.0])

    def test_sort_data(self):
        sorted_data = sort_data(self.DATA1)
        numpy.testing.assert_array_equal(sorted_data, [[2, 3, 1], [5, 6, 4]])
        numpy.testing.assert_array_equal(getx(sorted_data), [1, 2, 3])


# ---------------------------------------------------------------------------
# Tests below were added by Claude (AI) with the Lasch 2D-COS methods.
# Claude also updated the expected values in test_calc_cos above, when calc_cos
# was corrected to subtract the mean spectrum instead of one overall mean.
# ---------------------------------------------------------------------------


def lasch_loops(x, y, cos_type):
    """Element by element reference for correlation_2d."""
    n = len(x)
    powers = {
        "Pearson scaling": 0.5,
        "Pareto scaling 0.75": 0.375,
        "Pareto scaling 0.50": 0.25,
        "Pareto scaling 0.25": 0.125,
    }
    out = np.zeros((x.shape[1], y.shape[1]))
    for a in range(x.shape[1]):
        for b in range(y.shape[1]):
            u, v = x[:, a], y[:, b]
            uv = sum(u * v)
            if cos_type == "Synchronous":
                out[a, b] = uv / (n - 1)
            elif cos_type == "Asynchronous":
                out[a, b] = sum(
                    u[i] * v[j] / (np.pi * (j - i))
                    for i in range(n)
                    for j in range(n)
                    if i != j
                ) / (n - 1)
            elif cos_type in powers:
                p = powers[cos_type]
                scale = (sum(u**2) / n) ** p * (sum(v**2) / n) ** p
                out[a, b] = uv / scale / (n if p == 0.5 else n - 1)
            elif cos_type == "Disrelation":
                aa, bb = sum(x[:, a] * y[:, a]), sum(x[:, b] * y[:, b])
                out[a, b] = max(aa * bb - uv**2, 0) ** 0.5 / (n - 1)
            else:
                total = 0
                for f in range(n // 2 + 1):
                    wave = np.exp(-2j * np.pi * f * np.arange(n) / n)
                    total += sum(u * wave) * np.conj(sum(v * wave))
                total *= 2 / n**2
                out[a, b] = total.real if cos_type.startswith("Sync") else total.imag
    return out


class TestLaschCOS(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWCos)
        rng = np.random.default_rng(0)
        self.x = rng.random((6, 4))
        self.y = self.x + rng.random((6, 4))

    @staticmethod
    def table(X, start=1000):
        names = [str(start + i) for i in range(X.shape[1])]
        domain = Orange.data.Domain([Orange.data.ContinuousVariable(n) for n in names])
        return Orange.data.Table.from_numpy(domain, X)

    def select(self, cos_type):
        """Choose one of COS_TYPES with the controls in the widget."""
        name, _, power = cos_type.partition(" scaling ")
        if power:
            name += " scaling"
            combo = self.widget.controls.pareto_power
            combo.setCurrentIndex(PARETO_POWERS.index(power))
            combo.activated.emit(PARETO_POWERS.index(power))
        self.widget.controls.selector.buttons[PLOT_TYPES.index(name)].click()

    def test_dynamic_spectra(self):
        x = self.x
        for reference, expected in [
            ("Mean spectrum", x - x.mean(axis=0)),
            ("First spectrum", x - x[0]),
            ("Last spectrum", x - x[-1]),
            ("None", x),
        ]:
            with self.subTest(reference):
                numpy.testing.assert_allclose(dynamic_spectra(x, reference), expected)
        with self.assertRaises(ValueError):
            dynamic_spectra(x, "unknown")

    def test_against_loops(self):
        for n in (5, 6):  # odd and even lengths differ in FFT
            for reference in REFERENCES:
                x = dynamic_spectra(self.x[:n], reference)
                y = dynamic_spectra(self.y[:n], reference)
                for cos_type in COS_TYPES:
                    with self.subTest(n=n, reference=reference, cos_type=cos_type):
                        numpy.testing.assert_allclose(
                            correlation_2d(x, y, cos_type),
                            lasch_loops(x, y, cos_type),
                            atol=1e-7,
                        )
        with self.assertRaises(ValueError):
            correlation_2d(self.x, self.y, "unknown")

    def test_no_warnings(self):
        # Accelerate on macOS only warns for matrices of a realistic size
        x = dynamic_spectra(np.random.default_rng(0).random((130, 234)))
        for cos_type in COS_TYPES:
            with self.subTest(cos_type), warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertTrue(np.isfinite(correlation_2d(x, x, cos_type)).all())

    def test_different_numbers_of_wavenumbers(self):
        for cos_type in COS_TYPES:
            if cos_type != "Disrelation":
                with self.subTest(cos_type):
                    result = correlation_2d(self.x, self.y[:, :3], cos_type)
                    self.assertEqual(result.shape, (4, 3))

    def test_pearson_is_corrcoef(self):
        result = correlation_2d(
            dynamic_spectra(self.x), dynamic_spectra(self.y), "Pearson scaling"
        )
        numpy.testing.assert_allclose(
            result, np.corrcoef(self.x, self.y, rowvar=False)[:4, 4:]
        )

    def test_constant_column(self):
        self.x[:, 1] = 0.1  # the mean of six 0.1 is not exactly 0.1
        for cos_type in COS_TYPES:
            with self.subTest(cos_type):
                x = dynamic_spectra(self.x)
                result = correlation_2d(x, x, cos_type)
                self.assertTrue(np.all(np.isfinite(result)))
                numpy.testing.assert_array_equal(result[1], 0)

    def test_widget_all_options(self):
        # columns in reverse order: the widget has to sort them
        self.send_signal(self.widget.Inputs.data1, self.table(self.x)[:, ::-1])
        self.send_signal(self.widget.Inputs.data2, self.table(self.y))
        combo = self.widget.controls.reference
        for r, reference in enumerate(REFERENCES):
            combo.setCurrentIndex(r)
            combo.activated.emit(r)
            for cos_type in COS_TYPES:
                with self.subTest(reference=reference, cos_type=cos_type):
                    self.select(cos_type)
                    expected = correlation_2d(
                        dynamic_spectra(self.x, reference),
                        dynamic_spectra(self.y, reference),
                        cos_type,
                    )
                    numpy.testing.assert_allclose(self.widget.cosmat[0], expected)
                    self.assertTrue(self.widget.cos2Dplot.items)
        # side plots show input spectra
        numpy.testing.assert_array_equal(self.widget.cosmat[1], self.x)
        numpy.testing.assert_array_equal(self.widget.cosmat[2], self.y)

    def test_widget_pareto_power(self):
        w = self.widget
        self.assertEqual(
            [b.text() for b in w.controls.selector.buttons], list(PLOT_TYPES)
        )
        self.send_signal(w.Inputs.data1, self.table(self.x))
        x = dynamic_spectra(self.x)
        for i, power in enumerate(PARETO_POWERS):
            with self.subTest(power):
                w.controls.selector.buttons[0].click()
                w.controls.pareto_power.setCurrentIndex(i)
                w.controls.pareto_power.activated.emit(i)
                # choosing a power also selects Pareto scaling
                button = w.controls.selector.buttons[PLOT_TYPES.index("Pareto scaling")]
                self.assertTrue(button.isChecked())
                numpy.testing.assert_allclose(
                    w.cosmat[0], correlation_2d(x, x, f"Pareto scaling {power}")
                )

    def test_widget_single_input(self):
        self.send_signal(self.widget.Inputs.data2, self.table(self.x))
        x = dynamic_spectra(self.x)
        numpy.testing.assert_allclose(self.widget.cosmat[0], correlation_2d(x, x))

    def test_widget_errors(self):
        w = self.widget
        self.send_signal(w.Inputs.data1, self.table(self.x))
        self.send_signal(w.Inputs.data2, self.table(self.y[:5]))
        self.assertTrue(w.Error.different_lengths.is_shown())
        self.assertIsNone(w.cosmat)

        self.send_signal(w.Inputs.data2, self.table(self.y, start=2000))
        self.assertFalse(w.Error.different_lengths.is_shown())
        self.assertIsNotNone(w.cosmat)
        self.select("Disrelation")
        self.assertTrue(w.Error.different_wavenumbers.is_shown())
        self.assertIsNone(w.cosmat)
        w.controls.selector.buttons[0].click()
        self.assertFalse(w.Error.different_wavenumbers.is_shown())
        self.assertIsNotNone(w.cosmat)

        self.send_signal(w.Inputs.data1, self.table(self.x[:1]))
        self.send_signal(w.Inputs.data2, None)
        self.assertTrue(w.Error.too_few_spectra.is_shown())
        self.send_signal(w.Inputs.data1, None)
        self.assertFalse(w.Error.too_few_spectra.is_shown())
        self.assertTrue(w.Error.empty_data.is_shown())

    def test_widget_all_zero_matrix(self):
        # two mean-centred spectra have no asynchronous part
        self.send_signal(self.widget.Inputs.data1, self.table(self.x[:2]))
        self.widget.controls.selector.buttons[1].click()
        numpy.testing.assert_allclose(self.widget.cosmat[0], 0, atol=1e-12)
        self.widget.grab()

    def test_is_evenly_spaced(self):
        self.assertTrue(is_evenly_spaced(np.array([1.0])))
        self.assertTrue(is_evenly_spaced(np.array([1.0, 5.0])))
        self.assertTrue(is_evenly_spaced(np.round(np.linspace(900, 1800, 467), 2)))
        self.assertFalse(is_evenly_spaced(np.array([1.0, 2.0, 4.0])))

    def test_widget_uneven_warning(self):
        w = self.widget
        # removing a column leaves a gap
        self.send_signal(w.Inputs.data1, self.table(self.x)[:, [0, 1, 3]])
        self.assertTrue(w.Warning.uneven_wavenumbers.is_shown())
        self.assertIsNotNone(self.get_output(w.Outputs.corr_matrix))
        self.send_signal(w.Inputs.data1, self.table(self.x))
        self.assertFalse(w.Warning.uneven_wavenumbers.is_shown())

    def test_widget_missing_values_warning(self):
        w = self.widget
        full = self.x.copy()
        self.x[2, 1] = np.nan
        self.send_signal(w.Inputs.data1, self.table(self.x))
        for cos_type in COS_TYPES:
            self.select(cos_type)
            self.assertTrue(w.Warning.missing_values.is_shown())
            nans = np.isnan(self.get_output(w.Outputs.corr_matrix).X)
            self.assertTrue(nans[1].all() and nans[:, 1].all())
            self.assertEqual(nans.sum(), 7)  # only the affected row and column
            w.grab()

        empty_row = full.copy()
        empty_row[2] = np.nan  # nothing can be computed
        self.send_signal(w.Inputs.data1, self.table(empty_row))
        self.assertTrue(w.Warning.missing_values.is_shown())
        self.assertIsNone(self.get_output(w.Outputs.corr_matrix))

        self.send_signal(w.Inputs.data1, self.table(full))
        self.assertFalse(w.Warning.missing_values.is_shown())

    def test_widget_matrix_output(self):
        w = self.widget
        self.send_signal(w.Inputs.data1, self.table(self.x))
        self.send_signal(w.Inputs.data2, self.table(self.y[:, :3], start=2000))
        for cos_type in COS_TYPES:
            self.select(cos_type)
            out = self.get_output(w.Outputs.corr_matrix)
            if cos_type == "Disrelation":
                self.assertIsNone(out)
                continue
            expected = correlation_2d(
                dynamic_spectra(self.x), dynamic_spectra(self.y[:, :3]), cos_type
            )
            numpy.testing.assert_allclose(out.X, expected.T)
            numpy.testing.assert_array_equal(getx(out), [1000, 1001, 1002, 1003])
            numpy.testing.assert_array_equal(out.metas[:, 0], [2000, 2001, 2002])
        self.send_signal(w.Inputs.data1, None)
        self.send_signal(w.Inputs.data2, None)
        self.assertIsNone(self.get_output(w.Outputs.corr_matrix))

    def test_save_matrix(self):
        # weak spectra: small correlations must not be rounded away
        self.send_signal(self.widget.Inputs.data1, self.table(self.x * 1e-4))
        out = self.get_output(self.widget.Outputs.corr_matrix)
        with tempfile.TemporaryDirectory() as folder:
            for extension in ("tab", "csv"):
                with self.subTest(extension):
                    path = os.path.join(folder, f"matrix.{extension}")
                    out.save(path)
                    loaded = Orange.data.Table(path)
                    numpy.testing.assert_allclose(loaded.X, out.X, rtol=1e-5)
                    numpy.testing.assert_array_equal(getx(loaded), getx(out))
                    numpy.testing.assert_array_equal(
                        loaded.metas.astype(float), out.metas
                    )

    # --- display options, also added by Claude (AI) ---

    def test_contour_levels(self):
        numpy.testing.assert_allclose(contour_levels(6, 2), [2, 4, 6])
        numpy.testing.assert_allclose(contour_levels(8, 2, "Logarithmic"), [8, 4, 2])
        numpy.testing.assert_allclose(contour_levels(8, 0), [8])

    def test_widget_display_options(self):
        w = self.widget
        self.send_signal(w.Inputs.data1, self.table(self.x))
        self.send_signal(w.Inputs.data2, self.table(self.y))
        matrix = self.get_output(w.Outputs.corr_matrix).X.copy()
        combo = w.controls.iso_spacing
        for i, spacing in enumerate(SPACINGS):
            with self.subTest(spacing):
                combo.setCurrentIndex(i)
                combo.activated.emit(i)
                w.grab()
        w.controls.show_diagonal.click()
        w.grab()
        # display options do not change the output
        numpy.testing.assert_array_equal(
            self.get_output(w.Outputs.corr_matrix).X, matrix
        )

    def test_widget_diagonal(self):
        w = self.widget
        self.send_signal(w.Inputs.data1, self.table(self.x))
        self.send_signal(w.Inputs.data2, self.table(self.y))
        self.assertFalse(w.diagonal_plot.isVisible())
        w.controls.show_diagonal.click()
        m = w.cosmat[0]
        curve = [
            it for it in w.diagonal_plot.items if isinstance(it, pg.PlotCurveItem)
        ][0]
        numpy.testing.assert_array_equal(
            curve.yData, [m[0, 0], m[1, 1], m[2, 2], m[3, 3]]
        )

        self.send_signal(w.Inputs.data2, self.table(self.y, start=2000))
        # turned off and disabled for different wavenumbers
        self.assertFalse(w.controls.show_diagonal.isChecked())
        self.assertFalse(w.controls.show_diagonal.isEnabled())
        self.assertFalse(w.diagonal_plot.isVisible())
        self.send_signal(w.Inputs.data2, None)
        self.assertTrue(w.controls.show_diagonal.isEnabled())
        w.controls.show_diagonal.click()
        self.assertTrue(w.diagonal_plot.isVisible())

    def test_widget_crosshair_position(self):
        w = self.widget
        w.controls.show_diagonal.click()
        self.send_signal(w.Inputs.data1, self.table(self.x))
        w.grab()  # lays out the plots
        self.assertFalse(w.label.isVisible())

        def text_at(plot, x, y):
            w.mouse_moved_viewhelpers(plot.vb.mapViewToScene(pg.Point(x, y)))
            self.assertTrue(w.label.isVisible())
            values = w.label.toPlainText().split()
            return [None if v == "-" else round(float(v), 1) for v in values]

        def middle(plot):
            return plot.vb.viewRect().center()

        self.assertEqual(text_at(w.cos2Dplot, 1001, 1002), [1001, 1002])
        self.assertEqual(
            text_at(w.top_plot, 1001, middle(w.top_plot).y()), [1001, None]
        )
        self.assertEqual(
            text_at(w.left_plot, middle(w.left_plot).x(), 1002), [None, 1002]
        )
        self.assertEqual(
            text_at(w.diagonal_plot, 1001, middle(w.diagonal_plot).y()), [1001, None]
        )

        # in the top right corner of the map
        corner = w.cos2Dplot.vb.viewRect().bottomRight()
        self.assertAlmostEqual(w.label.pos().x(), corner.x())
        self.assertAlmostEqual(w.label.pos().y(), corner.y())

        # not in saved images
        w.hideitems_for_saving()
        self.assertFalse(w.label.isVisible())
        w.showitems()

        text_at(w.cos2Dplot, 1001, 1002)
        w.mouse_moved_viewhelpers(pg.Point(-100, -100))  # outside of plots
        self.assertFalse(w.label.isVisible())

    def test_widget_data_in_view(self):
        w = self.widget

        def assert_in_view():
            w.grab()
            for low, high in w.cos2Dplot.vb.viewRange():
                self.assertLessEqual(low, 1000)
                self.assertGreaterEqual(high, 1003)
                self.assertLess(high - low, 30)

        self.send_signal(w.Inputs.data1, self.table(self.x))
        assert_in_view()
        w.controls.show_diagonal.click()
        assert_in_view()
