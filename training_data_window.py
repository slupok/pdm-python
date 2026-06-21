from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QListWidgetItem, QPushButton
from contour_widget import ContourWidget
from contour import Contour


class TrainingDataWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Обучающие данные")
        self.resize(800, 500)

        self._contours: list[Contour] = []

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self._contour_widget = ContourWidget()
        layout.addWidget(self._contour_widget, stretch=3)

        right_panel = QVBoxLayout()

        self._show_all_btn = QPushButton("Показать все")
        self._show_all_btn.setCheckable(True)
        self._show_all_btn.toggled.connect(self._on_show_all_toggled)
        right_panel.addWidget(self._show_all_btn)

        self._list = QListWidget()
        self._list.currentRowChanged.connect(self._on_selection_changed)
        right_panel.addWidget(self._list)

        right_panel_widget = QWidget()
        right_panel_widget.setMaximumWidth(200)
        right_panel_widget.setLayout(right_panel)
        layout.addWidget(right_panel_widget, stretch=1)

    def set_contours(self, contours: list[Contour]):
        self._contours = contours
        self._list.clear()
        for i in range(len(contours)):
            self._list.addItem(QListWidgetItem(f"Контур {i + 1}"))
        if contours:
            self._list.setCurrentRow(0)

    def _on_show_all_toggled(self, checked: bool):
        self._list.setDisabled(checked)
        if checked:
            self._contour_widget.set_contours(self._contours)
            self._contour_widget.update_view()
        else:
            self._on_selection_changed(self._list.currentRow())

    def _on_selection_changed(self, row: int):
        if not self._show_all_btn.isChecked() and 0 <= row < len(self._contours):
            self._contour_widget.set_contour(self._contours[row])
            self._contour_widget.update_view()
