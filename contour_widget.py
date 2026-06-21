from PySide6.QtWidgets import QWidget, QPushButton
from PySide6.QtGui import QPainter, QPen, QColor, QBrush
from PySide6.QtCore import Qt, QPointF
from contour import Contour


class ContourWidget(QWidget):
    """Виджет для отображения одного или нескольких 2D контуров.
    Масштабирование — колёсико мыши. Перемещение — перетаскивание ЛКМ.
    """

    _ZOOM_FACTOR = 1.15

    _PALETTE = [
        "#4fc3f7", "#81c784", "#ffb74d", "#f06292",
        "#ce93d8", "#4db6ac", "#fff176", "#ff8a65",
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._contours: list[Contour] = []

        self._scale: float = 1.0
        self._offset: QPointF = QPointF(0.0, 0.0)
        self._drag_start: QPointF | None = None
        self._grid_visible: bool = True

        self._reset_btn = QPushButton("Reset", self)
        #self._reset_btn.setFixedSize(28, 28)
        self._reset_btn.setToolTip("Сбросить масштаб и положение")
        self._reset_btn.clicked.connect(self._reset_transform)

        self.setMinimumSize(300, 300)
        self.setStyleSheet("background-color: #1e1e1e;")

    def set_contour(self, contour: Contour | None):
        self._contours = [contour] if contour is not None else []
        self.update()

    def set_contours(self, contours: list[Contour]):
        self._contours = contours
        self.update()

    def set_grid_visible(self, visible: bool):
        self._grid_visible = visible
        self.update()

    def update_view(self):
        self.update()

    def _reset_transform(self):
        self._scale = 1.0
        self._offset = QPointF(self.width() / 2.0, self.height() / 2.0)
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self._reset_transform()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reset_btn.move(self.width() - self._reset_btn.width() - 8, 8)

    # ------------------------------------------------------------------ #
    # Events
    # ------------------------------------------------------------------ #

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        factor = self._ZOOM_FACTOR if delta > 0 else 1.0 / self._ZOOM_FACTOR

        # Масштабируем относительно позиции курсора
        cursor = QPointF(event.position())
        self._offset = cursor + (self._offset - cursor) * factor
        self._scale *= factor
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = QPointF(event.position())

    def mouseMoveEvent(self, event):
        if self._drag_start is not None:
            delta = QPointF(event.position()) - self._drag_start
            self._offset += delta
            self._drag_start = QPointF(event.position())
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = None

    # ------------------------------------------------------------------ #
    # Paint
    # ------------------------------------------------------------------ #

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self._grid_visible:
            self._draw_grid(painter)

        if not self._contours:
            self._draw_empty(painter)
            return

        for i, contour in enumerate(self._contours):
            color = QColor(self._PALETTE[i % len(self._PALETTE)])
            self._draw_contour(painter, contour, color)

    def _draw_contour(self, painter: QPainter, contour: Contour, color: QColor):
        pts = [self._to_screen(contour.point(i).x(), contour.point(i).y())
               for i in range(len(contour))]

        painter.setPen(QPen(color, 1.5))
        for i in range(len(pts)):
            painter.drawLine(pts[i], pts[(i + 1) % len(pts)])

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        for p in pts:
            painter.drawEllipse(p, 3.5, 3.5)

    def _draw_grid(self, painter: QPainter):
        """Рисует координатную сетку с учётом текущего масштаба и смещения."""
        # Выбираем шаг сетки в мировых координатах, кратный степени 10
        raw_step = 50.0 / self._scale
        magnitude = 10 ** int(round(len(str(int(raw_step))) - 1))
        step = max(magnitude, round(raw_step / magnitude) * magnitude) or 1

        w, h = self.width(), self.height()

        # Диапазон мировых координат, видимых на экране
        x0 = (-self._offset.x()) / self._scale
        y0 = (-self._offset.y()) / self._scale
        x1 = (w - self._offset.x()) / self._scale
        y1 = (h - self._offset.y()) / self._scale

        import math
        first_x = math.floor(x0 / step) * step
        first_y = math.floor(y0 / step) * step

        # Обычные линии сетки
        painter.setPen(QPen(QColor("#2a2a2a"), 1))
        x = first_x
        while x <= x1:
            sx = x * self._scale + self._offset.x()
            painter.drawLine(QPointF(sx, 0), QPointF(sx, h))
            x += step
        y = first_y
        while y <= y1:
            sy = y * self._scale + self._offset.y()
            painter.drawLine(QPointF(0, sy), QPointF(w, sy))
            y += step

        # Оси координат
        painter.setPen(QPen(QColor("#444444"), 1))
        ox = self._offset.x()
        oy = self._offset.y()
        painter.drawLine(QPointF(ox, 0), QPointF(ox, h))
        painter.drawLine(QPointF(0, oy), QPointF(w, oy))

    def _draw_empty(self, painter: QPainter):
        painter.setPen(QColor("#555555"))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Нет данных")

    def _to_screen(self, x: float, y: float) -> QPointF:
        return QPointF(
            x * self._scale + self._offset.x(),
            y * self._scale + self._offset.y(),
        )
