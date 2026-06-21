"""Тестовые контуры."""
import math
import random
from contour import Contour
from point import Point


def circle_contour(n: int = 40, cx: float = 0, cy: float = 0, r: float = 100) -> Contour:
    """Круг из n равномерно распределённых точек."""
    points = []
    for i in range(n):
        angle = 2 * math.pi * i / n
        points.append(Point(cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return Contour(points)


def circle_contours(n: int = 40) -> list[Contour]:
    """Круги с радиусами 5, 10, 15, ..., 100."""
    return [circle_contour(n=n, r=r) for r in range(5, 101, 5)]

def test_contours() -> list[Contour]:
    base = Contour([Point(-2.0, -2.0), Point(2.0, -2.0), Point(2.0, 2.0), Point(-2.0, 2.0)])
    contours = [
        base,
        Contour([Point( 0.0, -2.0), Point(10.0, -2.0), Point(10.0,  2.0), Point( 0.0,  2.0)]),
        rotate_contour(base, 33),
        rotate_contour(base, -10),
        Contour([Point(-5.0, -1.0), Point( 5.0, -1.0), Point( 5.0,  1.0), Point(-5.0,  1.0)]),
        Contour([Point(-1.0, -5.0), Point( 1.0, -5.0), Point( 1.0,  5.0), Point(-1.0,  5.0)]),
        Contour([Point(-3.0, -3.0), Point( 3.0, -3.0), Point( 3.0,  3.0), Point(-3.0,  3.0)]),
        Contour([Point(-4.0, -2.0), Point( 4.0, -2.0), Point( 4.0,  2.0), Point(-4.0,  2.0)]),
        Contour([Point(-2.0, -4.0), Point( 2.0, -4.0), Point( 2.0,  4.0), Point(-2.0,  4.0)]),
        Contour([Point(-6.0, -1.5), Point( 6.0, -1.5), Point( 6.0,  1.5), Point(-6.0,  1.5)]),
        Contour([Point(-1.5, -6.0), Point( 1.5, -6.0), Point( 1.5,  6.0), Point(-1.5,  6.0)]),
        Contour([Point(-3.5, -3.5), Point( 3.5, -3.5), Point( 3.5,  3.5), Point(-3.5,  3.5)]),
        rotate_contour(base, 60),
        rotate_contour(base, -45),
    ]
    return contours


def jitter_contour(contour: Contour, max_offset: float, max_angle_deg: float) -> Contour:
    """Смещает и вращает контур на случайные значения в заданных диапазонах."""
    dx = random.uniform(-max_offset, max_offset)
    dy = random.uniform(-max_offset, max_offset)
    angle = random.uniform(-max_angle_deg, max_angle_deg)

    rotated = rotate_contour(contour, angle)
    points = [Point(rotated.point(i).x() + dx, rotated.point(i).y() + dy)
              for i in range(len(rotated))]
    return Contour(points)


def rotate_contour(contour: Contour, angle_deg: float) -> Contour:
    """Вращает контур вокруг (0, 0) на угол в градусах."""
    angle = math.radians(angle_deg)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    points = []
    for i in range(len(contour)):
        x = contour.point(i).x()
        y = contour.point(i).y()
        points.append(Point(x * cos_a - y * sin_a, x * sin_a + y * cos_a))
    return Contour(points)
