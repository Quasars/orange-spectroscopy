from AnyQt.QtWidgets import QVBoxLayout, QFormLayout

from Orange.widgets import gui
from orangecontrib.spectroscopy.preprocess import RotatePhase as RotatePhasePreprocess
from orangecontrib.spectroscopy.widgets.gui import XPosLineEdit
from orangecontrib.spectroscopy.widgets.preprocessors.registry import preprocess_editors
from orangecontrib.spectroscopy.widgets.preprocessors.utils import BaseEditorOrange


class RotatePhaseEditor(BaseEditorOrange):
    """
    Wavenumber-dependent phase rotation.
    """

    DEFAULT_DEGREE = 0.0
    DEFAULT_WN_REF = 1000.0

    name = "Rotate Phase"
    qualname = "orangecontrib.infrared.rotatephase"

    def __init__(self, parent=None, **kwargs):
        super().__init__(parent, **kwargs)
        self.controlArea.setLayout(QVBoxLayout())

        self.degree = self.DEFAULT_DEGREE

        form = QFormLayout()
        self.degree_spin = gui.doubleSpin(
            None,
            self,
            "degree",
            minv=-360.0,
            maxv=360.0,
            step=0.1,
            callback=self.edited.emit,
        )
        form.addRow("Degree", self.degree_spin)

        self.wn_ref_line = XPosLineEdit(label="Reference")
        self.wn_ref_line.set_default(self.DEFAULT_WN_REF)
        self.wn_ref_line.position = self.DEFAULT_WN_REF
        self.wn_ref_line.edited.connect(self.edited)
        self.wn_ref_line.focusIn.connect(self.activateOptions)
        form.addRow("Wavenumber", self.wn_ref_line)

        self.controlArea.layout().addLayout(form)

    def activateOptions(self):
        self.parent_widget.curveplot.clear_markings()
        self.wn_ref_line.line.report = self.parent_widget.curveplot
        self.parent_widget.curveplot.add_marking(self.wn_ref_line.line)

    def setParameters(self, params):
        self.degree = params.get("degree", self.DEFAULT_DEGREE)
        self.wn_ref_line.position = params.get("wn_ref", self.DEFAULT_WN_REF)

    def parameters(self):
        parameters = super().parameters()
        parameters["wn_ref"] = float(self.wn_ref_line.position)
        return parameters

    @classmethod
    def createinstance(cls, params):
        degree = float(params.get("degree", cls.DEFAULT_DEGREE))
        wn_ref = float(params.get("wn_ref", cls.DEFAULT_WN_REF))
        return RotatePhasePreprocess(degree=degree, wn_ref=wn_ref)


preprocess_editors.register(RotatePhaseEditor, 126)
