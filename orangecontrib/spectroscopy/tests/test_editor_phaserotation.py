import unittest

from orangecontrib.spectroscopy.preprocess import RotatePhase
from orangecontrib.spectroscopy.tests.test_owpreprocess import PreprocessorEditorTest
from orangecontrib.spectroscopy.tests.test_preprocess import SMALL_COLLAGEN
from orangecontrib.spectroscopy.widgets.owpreprocess import OWPreprocess
from orangecontrib.spectroscopy.widgets.preprocessors.phaserotation import (
    RotatePhaseEditor,
)


class TestRotatePhaseEditor(PreprocessorEditorTest):
    def setUp(self):
        self.widget = self.create_widget(OWPreprocess)
        self.editor = self.add_editor(RotatePhaseEditor, self.widget)
        self.data = SMALL_COLLAGEN
        self.send_signal(self.widget.Inputs.data, self.data)
        self.wait_for_preview()  # ensure initialization with preview data

    def test_no_interaction(self):
        p = self.commit_get_preprocessor()
        self.assertIsInstance(p, RotatePhase)
        self.assertEqual(p.degree, 0.0)
        self.assertEqual(p.wn_ref, 1000.0)
        self.assertFalse(p.constant_shift)

    def test_basic(self):
        self.editor.degree = 42.5
        self.editor.wn_ref_line.position = 1234.0
        self.editor.edited.emit()

        p = self.commit_get_preprocessor()
        self.assertEqual(p.degree, 42.5)
        self.assertEqual(p.wn_ref, 1234.0)

    def test_clear_wavenumber(self):
        self.editor.wn_ref_line.position = 1234.0
        edit = self.editor.wn_ref_line.edit
        edit.clear()
        edit.editingFinished.emit()
        p = self.commit_get_preprocessor()
        self.assertEqual(p.wn_ref, 1000.0)

    def test_activate_options_shows_line(self):
        self.editor.activateOptions()
        self.editor.activateOptions()  # repeated calls should not duplicate it
        self.assertEqual(self.widget.curveplot.markings, [self.editor.wn_ref_line.line])

    def test_set_parameters(self):
        params = {"degree": -15.5, "wn_ref": 2000.0, "constant_shift": True}
        self.editor.setParameters(params)
        self.assertEqual(self.editor.parameters(), params)
        self.assertFalse(self.editor.wn_ref_line.isEnabled())
        self.assertEqual(self.editor.wn_ref_line.line.value(), 2000.0)

    def test_set_parameters_without_constant_shift(self):
        # workflows saved before the option was added
        self.editor.setParameters({"degree": 10.0, "wn_ref": 2000.0})
        self.assertFalse(self.editor.constant_shift)
        self.assertTrue(self.editor.wn_ref_line.isEnabled())

    def test_constant_shift(self):
        line = self.editor.wn_ref_line
        self.editor.activateOptions()
        self.editor.constant_cb.click()
        self.assertFalse(line.isEnabled())
        self.assertEqual(self.widget.curveplot.markings, [])
        p = self.commit_get_preprocessor()
        self.assertIs(p.constant_shift, True)

        self.editor.constant_cb.click()
        self.assertTrue(line.isEnabled())
        self.assertEqual(self.widget.curveplot.markings, [line.line])
        p = self.commit_get_preprocessor()
        self.assertIs(p.constant_shift, False)

    def test_zero_wavenumber_shows_error(self):
        self.editor.degree = 10.0
        self.editor.wn_ref_line.position = 0.0
        self.editor.edited.emit()
        self.wait_for_preview()
        self.assertTrue(self.editor.Error.exception.is_shown())


if __name__ == "__main__":
    unittest.main()
