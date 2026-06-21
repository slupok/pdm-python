"""Загрузка и сохранение обучающих данных."""
import struct
from contour import Contour
from point import Point


def loadTrainingData(path: str) -> list[Contour]:
    """Читает бинарный файл обучающих данных."""
    with open(path, "rb") as f:
        n_contours, n_points = struct.unpack("<II", f.read(8))
        coords_per_contour = n_points * 2
        contours = []
        for _ in range(n_contours):
            raw = f.read(coords_per_contour * 8)
            values = struct.unpack(f"<{coords_per_contour}d", raw)
            points = [Point(values[i], values[i + 1]) for i in range(0, len(values), 2)]
            contours.append(Contour(points))
    return contours


def saveTrainingData(path: str, contours: list[Contour]) -> None:
    """Записывает список контуров в бинарный файл."""
    if not contours:
        raise ValueError("Нет контуров для сохранения")

    n_points = len(contours[0])

    if any(len(c) != n_points for c in contours):
        raise ValueError("Все контуры должны содержать одинаковое количество точек")

    with open(path, "wb") as f:
        f.write(struct.pack("<II", len(contours), n_points))
        for contour in contours:
            coords = []
            for i in range(n_points):
                p = contour.point(i)
                coords.extend([p.x(), p.y()])
            f.write(struct.pack(f"<{len(coords)}d", *coords))
