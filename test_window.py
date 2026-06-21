import numpy as np
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
    QFileDialog, QLabel, QListWidget, QListWidgetItem
)
from contour_widget import ContourWidget
from training_data import loadTrainingData
from contour import Contour
from pdm import PointDistributionModel
from metrics import average_perpendicular_distance, dice_metric


class TestWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Тестирование PDM")
        self.resize(900, 600)

        self._pdm: PointDistributionModel | None = None
        self._targets: list[Contour] = []
        self._fitted: list[Contour] = []

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self._contour_widget = ContourWidget()
        layout.addWidget(self._contour_widget, stretch=3)

        # Правая панель
        right = QVBoxLayout()

        load_btn = QPushButton("Загрузить целевые контуры")
        load_btn.clicked.connect(self._load_targets)
        right.addWidget(load_btn)

        fit_btn = QPushButton("Запустить Fitting")
        fit_btn.clicked.connect(self._run_fit)
        right.addWidget(fit_btn)

        self._list = QListWidget()
        self._list.currentRowChanged.connect(self._on_selection_changed)
        right.addWidget(self._list)

        self._label_error = QLabel("Ошибка: —")
        self._label_error.setWordWrap(True)
        right.addWidget(self._label_error)

        right_widget = QWidget()
        right_widget.setMaximumWidth(220)
        right_widget.setLayout(right)
        layout.addWidget(right_widget)

    def set_pdm(self, pdm: PointDistributionModel) -> None:
        self._pdm = pdm

    def _load_targets(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить целевые контуры", "", "Все файлы (*)"
        )
        if not path:
            return
        self._targets = loadTrainingData(path)
        self._fitted = []
        self._label_error.setText("Ошибка: —")
        self._list.clear()
        for i in range(len(self._targets)):
            self._list.addItem(QListWidgetItem(f"Контур {i + 1}"))
        if self._targets:
            self._list.setCurrentRow(0)

    def _run_fit(self):
        if self._pdm is None:
            self._label_error.setText("PDM не инициализирован")
            return
        if not self._targets:
            self._label_error.setText("Целевые контуры не загружены")
            return
        if self._pdm.get_eigen_vectors() is None:
            self._label_error.setText("PDM не вычислен")
            return

        self._fitted = [self._pdm.fit(t) for t in self._targets]

        apd_vals  = [average_perpendicular_distance(t, f) for t, f in zip(self._targets, self._fitted)]
        dice_vals = [dice_metric(t, f)                    for t, f in zip(self._targets, self._fitted)]

        self._label_error.setText(
            f"Avg Perpendicular Distance:\n"
            f"  mean: {np.mean(apd_vals):.4f}\n"
            f"  min:  {min(apd_vals):.4f}  max: {max(apd_vals):.4f}\n\n"
            f"Dice Metric:\n"
            f"  mean: {np.mean(dice_vals):.4f}\n"
            f"  min:  {min(dice_vals):.4f}  max: {max(dice_vals):.4f}"
        )

        self._refresh_display()

    def _on_selection_changed(self, row: int):
        self._refresh_display()

    def _refresh_display(self):
        row = self._list.currentRow()
        if row < 0 or row >= len(self._targets):
            return
        contours = [self._targets[row]]
        if row < len(self._fitted):
            contours.append(self._fitted[row])
        self._contour_widget.set_contours(contours)

