import sys
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout,
    QFileDialog, QMessageBox
)
from PySide6.QtGui import QAction
from contour_widget import ContourWidget
from training_data import loadTrainingData
from pdm import PointDistributionModel
from training_data_window import TrainingDataWindow
from params_panel import ParamsPanel
from test_window import TestWindow


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PDM — Point Distribution Model")
        self.resize(1000, 600)

        self._trainingContours = []
        self._pdm = PointDistributionModel([])
        self._training_data_window = TrainingDataWindow()
        self._test_window = TestWindow()

        self._build_menu()
        self._build_central()

    def _build_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("Файл")

        load_action = QAction("Загрузить обучающие данные", self)
        load_action.triggered.connect(self._load_training_data)
        file_menu.addAction(load_action)

        clear_action = QAction("Очистить обучающие данные", self)
        clear_action.triggered.connect(self._clear_training_data)
        file_menu.addAction(clear_action)

        pdm_menu = menubar.addMenu("PDM")

        mean_action = QAction("Отобразить mean contour", self)
        mean_action.triggered.connect(self._show_mean_contour)
        pdm_menu.addAction(mean_action)

        aligned_action = QAction("Отобразить aligned contours", self)
        aligned_action.triggered.connect(self._show_aligned_contours)
        pdm_menu.addAction(aligned_action)

        pdm_menu.addSeparator()

        model_action = QAction("Отобразить модель", self)
        model_action.triggered.connect(self._show_model)
        pdm_menu.addAction(model_action)

        pdm_menu.addSeparator()

        test_action = QAction("Тестирование", self)
        test_action.triggered.connect(self._show_test_window)
        pdm_menu.addAction(test_action)

        view_menu = menubar.addMenu("Вид")

        training_data_action = QAction("Обучающие данные", self)
        training_data_action.triggered.connect(self._show_training_data_window)
        view_menu.addAction(training_data_action)

        view_menu.addSeparator()

        self._grid_action = QAction("Сетка", self)
        self._grid_action.setCheckable(True)
        self._grid_action.setChecked(True)
        self._grid_action.triggered.connect(self._toggle_grid)
        view_menu.addAction(self._grid_action)

    def _build_central(self):
        central = QWidget()
        self.setCentralWidget(central)

        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.contour_widget = ContourWidget()
        layout.addWidget(self.contour_widget, stretch=3)

        self._params_panel = ParamsPanel()
        self._params_panel.weights_changed.connect(self._on_weights_changed)
        layout.addWidget(self._params_panel, stretch=1)

    def _load_training_data(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить обучающие данные", "", "Все файлы (*)"
        )
        if path:
            self._trainingContours = loadTrainingData(path)
            self._pdm = PointDistributionModel(self._trainingContours)
            self._pdm.compute()
            self._params_panel.setup(self._pdm.get_eigen_values())
            self._params_panel.reset()
            self.contour_widget.set_contour(self._pdm.get_contour())
            self._training_data_window.set_contours(self._trainingContours)

    def _clear_training_data(self):
        # TODO: очистить список обучающих данных
        QMessageBox.information(self, "Очистка данных", "Очистка не реализована")

    def _show_training_data_window(self):
        self._training_data_window.show()
        self._training_data_window.raise_()

    def _toggle_grid(self):
        self.contour_widget.set_grid_visible(self._grid_action.isChecked())

    def _show_mean_contour(self):
        contour = self._pdm.get_mean_contour()
        if contour is None:
            QMessageBox.warning(self, "PDM", "Нет данных для отображения")
            return
        self.contour_widget.set_contour(contour)

    def _show_aligned_contours(self):
        contours = self._pdm.get_aligned_contours()
        if not contours:
            QMessageBox.warning(self, "PDM", "Нет данных для отображения")
            return
        self.contour_widget.set_contours(contours)

    def _show_test_window(self):
        self._test_window.set_pdm(self._pdm)
        self._test_window.show()
        self._test_window.raise_()

    def _show_model(self):
        self._pdm.compute()
        eigen_values = self._pdm.get_eigen_values()
        if eigen_values is None:
            QMessageBox.warning(self, "PDM", "Нет данных для отображения")
            return
        self._params_panel.setup(eigen_values)
        self._params_panel.reset()
        contour = self._pdm.get_contour()
        self.contour_widget.set_contour(contour)

    def _on_weights_changed(self, weights):
        self._pdm.set_current_weights(weights)
        contour = self._pdm.get_contour()
        if contour is not None:
            self.contour_widget.set_contour(contour)



def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
