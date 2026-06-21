import numpy as np
from point import Point


class Contour:
    def __init__(self, points: list[Point]):
        self._data = np.array([[p.x(), p.y()] for p in points], dtype=np.float64)

    def point(self, index: int) -> Point:
        return Point(self._data[index, 0], self._data[index, 1])

    def replace_point(self, index: int, point: Point) -> None:
        self._data[index, 0] = point.x()
        self._data[index, 1] = point.y()

    def __len__(self) -> int:
        return len(self._data)
