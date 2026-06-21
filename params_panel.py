import numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QScrollArea, QLabel, QSlider
)
from PySide6.QtCore import Qt, Signal


class ParamsPanel(QWidget):
    weights_changed = Signal(np.ndarray)

    _STEPS = 1000  # делений на одну сторону слайдера

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(200)
        self.setMaximumWidth(300)

        self._ranges: list[float] = []  # 3 * sqrt(λ_i) для каждого веса
        self._eigen_values: np.ndarray = np.array([])
        self._sliders: list[QSlider] = []
        self._labels: list[QLabel] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        title = QLabel("Параметры модели")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(title)

        self._scroll_area = QScrollArea()
        self._scroll_area.setWidgetResizable(True)
        outer.addWidget(self._scroll_area)

        self._container = QWidget()
        self._layout = QVBoxLayout(self._container)
        self._layout.setSpacing(4)
        self._layout.addStretch()
        self._scroll_area.setWidget(self._container)

    def setup(self, eigen_values: np.ndarray) -> None:
        """Создаёт слайдеры по eigenvalues. Диапазон: [-3√λ, +3√λ]."""
        # Удаляем старые виджеты
        for slider in self._sliders:
            slider.setParent(None)
        for label in self._labels:
            label.setParent(None)
        self._sliders.clear()
        self._labels.clear()
        self._ranges.clear()
        self._eigen_values = eigen_values

        # Убираем stretch перед добавлением виджетов
        item = self._layout.takeAt(self._layout.count() - 1)
        del item

        for i, lam in enumerate(eigen_values):
            r = 3.0 * np.sqrt(max(lam, 0.0))
            self._ranges.append(r)

            label = QLabel(f"b{i + 1}:  0.000    λ = {lam:.4f}")
            self._labels.append(label)
            self._layout.addWidget(label)

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(-self._STEPS)
            slider.setMaximum(self._STEPS)
            slider.setValue(0)
            slider.setProperty("index", i)
            slider.valueChanged.connect(self._on_slider_changed)
            self._sliders.append(slider)
            self._layout.addWidget(slider)

        self._layout.addStretch()

    def reset(self) -> None:
        for slider in self._sliders:
            slider.blockSignals(True)
            slider.setValue(0)
            slider.blockSignals(False)
        for i, label in enumerate(self._labels):
            label.setText(f"b{i + 1}:  0.000    λ = {self._eigen_values[i]:.4f}")

    def _on_slider_changed(self) -> None:
        weights = self._get_weights()
        for i, (slider, label) in enumerate(zip(self._sliders, self._labels)):
            w = self._slider_to_weight(i, slider.value())
            label.setText(f"b{i + 1}:  {w:.3f}    λ = {self._eigen_values[i]:.4f}")
        self.weights_changed.emit(weights)

    def _get_weights(self) -> np.ndarray:
        return np.array([
            self._slider_to_weight(i, s.value())
            for i, s in enumerate(self._sliders)
        ])

    def _slider_to_weight(self, index: int, value: int) -> float:
        return value / self._STEPS * self._ranges[index]
