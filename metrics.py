"""Метрики оценки качества сегментации контуров."""
import numpy as np
from contour import Contour


def average_perpendicular_distance(contour_a: Contour, contour_b: Contour) -> float:
    """
    Среднее перпендикулярное расстояние от точек contour_a
    до ближайшего сегмента contour_b.
    """
    pts_a = contour_a._data          # (n, 2)
    pts_b = contour_b._data          # (m, 2)
    m = len(pts_b)

    # Сегменты contour_b: от pts_b[i] до pts_b[(i+1) % m]
    p1 = pts_b                                    # (m, 2)
    p2 = pts_b[np.arange(1, m + 1) % m]          # (m, 2)
    seg = p2 - p1                                 # (m, 2)
    seg_len2 = (seg ** 2).sum(axis=1)             # (m,)

    total = 0.0
    for pt in pts_a:
        # t = проекция pt на каждый сегмент, зажатая в [0, 1]
        t = np.clip(((pt - p1) * seg).sum(axis=1) / np.maximum(seg_len2, 1e-12), 0.0, 1.0)
        closest = p1 + t[:, None] * seg           # (m, 2)
        dists = np.sqrt(((pt - closest) ** 2).sum(axis=1))
        total += dists.min()

    return total / len(pts_a)


def dice_metric(contour_a: Contour, contour_b: Contour) -> float:
    """
    Dice Metric: DM = 2·A_am / (A_a + A_m)
    где A_a, A_m — площади полигонов, A_am — площадь их пересечения.
    """
    poly_a = contour_a._data.tolist()
    poly_b = contour_b._data.tolist()

    area_a = _polygon_area(poly_a)
    area_b = _polygon_area(poly_b)

    intersection = _sutherland_hodgman(poly_a, poly_b)
    area_inter = _polygon_area(intersection) if len(intersection) >= 3 else 0.0

    denom = area_a + area_b
    if denom < 1e-12:
        return 0.0
    return 2.0 * area_inter / denom


def _polygon_area(poly: list) -> float:
    """Площадь полигона по формуле Гаусса (Shoelace)."""
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _sutherland_hodgman(subject: list, clip: list) -> list:
    """Отсечение полигона subject по полигону clip (алгоритм Сазерленда-Ходжмана)."""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def intersect(p1, p2, a, b):
        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
        dx2, dy2 = b[0] - a[0],  b[1] - a[1]
        denom = dx1 * dy2 - dy1 * dx2
        if abs(denom) < 1e-12:
            return p1
        t = ((a[0] - p1[0]) * dy2 - (a[1] - p1[1]) * dx2) / denom
        return [p1[0] + t * dx1, p1[1] + t * dy1]

    output = list(subject)
    n = len(clip)
    for i in range(n):
        if not output:
            break
        a, b = clip[i], clip[(i + 1) % n]
        input_poly = output
        output = []
        for j in range(len(input_poly)):
            curr = input_poly[j]
            prev = input_poly[j - 1]
            if inside(curr, a, b):
                if not inside(prev, a, b):
                    output.append(intersect(prev, curr, a, b))
                output.append(curr)
            elif inside(prev, a, b):
                output.append(intersect(prev, curr, a, b))
    return output
