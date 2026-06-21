import numpy as np
from contour import Contour
from point import Point


class PointDistributionModel:
    def __init__(self, contours: list[Contour]):
        self._contours = contours
        self._aligned_contours: list[Contour] = []
        self._mean_contour: Contour | None = None
        self._eigen_vectors: np.ndarray | None = None  # (2n, k)
        self._eigen_values: np.ndarray | None = None   # (k,)
        self._current_weights: np.ndarray | None = None  # (k,)
        self.align()

    def get_contours(self) -> list[Contour]:
        return self._contours

    def get_aligned_contours(self) -> list[Contour]:
        return self._aligned_contours

    def get_mean_contour(self) -> Contour | None:
        return self._mean_contour

    def get_eigen_vectors(self) -> np.ndarray | None:
        return self._eigen_vectors

    def get_eigen_values(self) -> np.ndarray | None:
        return self._eigen_values

    def get_current_weights(self) -> np.ndarray | None:
        return self._current_weights

    def set_current_weights(self, weights: np.ndarray) -> None:
        self._current_weights = weights

    def fit(self, target: Contour, max_iter: int = 100, tol: float = 1e-6,
            cyclic_shift: bool = True) -> Contour:
        """
        Подбирает параметры b так, чтобы модель наилучшим образом совпала с target.
        Возвращает fitted контур в пространстве target.
        Если cyclic_shift=True, перебирает все циклические сдвиги target и выбирает лучший.
        """
        if cyclic_shift:
            n_pts = len(target)
            best_result = None
            best_error = np.inf
            best_b = None
            for shift in range(n_pts):
                shifted_data = np.roll(target._data, -shift, axis=0)
                shifted = Contour([Point(x, y) for x, y in shifted_data])
                result, b, error = self._fit_single(shifted, max_iter, tol)
                if error < best_error:
                    best_error = error
                    best_result = result
                    best_b = b
            self._current_weights = best_b
            return best_result
        else:
            result, b, _ = self._fit_single(target, max_iter, tol)
            self._current_weights = b
            return result

    def _fit_single(self, target: Contour, max_iter: int, tol: float):
        """Запускает одну итерацию fitting для данного target. Возвращает (contour, b, error)."""
        mean_flat = self._mean_contour._data.flatten()  # (2n,)
        P = self._eigen_vectors                          # (2n, k)
        k = len(self._eigen_values)

        b = np.zeros(k)
        Y = target._data.copy()                         # (n, 2)

        cx = cy = R = s_X = s_Y = None

        for _ in range(max_iter):
            b_prev = b.copy()

            # Шаг 2: генерируем X из текущих параметров
            X = (mean_flat + P @ b).reshape(-1, 2)

            # Шаг 3: Прокруст — находим преобразование X → Y
            cx = X.mean(axis=0)
            cy = Y.mean(axis=0)
            X_c = X - cx
            Y_c = Y - cy
            n = len(X)
            s_X = np.sqrt(np.sum(X_c ** 2) / n)
            s_Y = np.sqrt(np.sum(Y_c ** 2) / n)
            X_n = X_c / (s_X if s_X > 1e-12 else 1.0)
            Y_n = Y_c / (s_Y if s_Y > 1e-12 else 1.0)
            H = X_n.T @ Y_n
            U, _, Vt = np.linalg.svd(H)
            R = U @ np.diag([1.0, np.linalg.det(U @ Vt)]) @ Vt

            # Шаг 4: проецируем Y в пространство X (применяем T^{-1} к Y)
            y = (R.T @ Y_c.T).T * (s_X / (s_Y if s_Y > 1e-12 else 1.0)) + cx  # (n, 2)

            # Шаг 6: обновляем b = P^T * (y - mean)
            b = P.T @ (y.flatten() - mean_flat)

            # Ограничение ±3√λ
            limits = 3.0 * np.sqrt(np.maximum(self._eigen_values, 0.0))
            b = np.clip(b, -limits, limits)

            if np.linalg.norm(b - b_prev) < tol:
                break

        # Возвращаем fitted контур, трансформированный обратно в пространство Y
        X_fitted = (mean_flat + P @ b).reshape(-1, 2)
        X_fitted_c = X_fitted - cx
        result_pts = (R @ X_fitted_c.T).T * (s_Y / (s_X if s_X > 1e-12 else 1.0)) + cy
        error = np.linalg.norm(result_pts - Y)
        return Contour([Point(x, y) for x, y in result_pts]), b, error

    def clear_contours(self) -> None:
        self._contours = []
        self._aligned_contours = []
        self._mean_contour = None
        self._eigen_vectors = None
        self._eigen_values = None
        self._current_weights = None

    def get_contour(self) -> Contour | None:
        """Возвращает результат работы алгоритма: X = mean + P * b."""
        if self._mean_contour is None or self._eigen_vectors is None or self._current_weights is None:
            return None
        mean_flat = self._mean_contour._data.flatten()
        x_flat = mean_flat + self._eigen_vectors @ self._current_weights
        pts = x_flat.reshape(-1, 2)
        return Contour([Point(x, y) for x, y in pts])

    def align(self) -> None:
        """Выравнивает все контуры на первый (опорный) с помощью Анализа Прокруста."""
        if len(self._contours) < 2:
            return
        ref = self._contours[0]
        self._aligned_contours = [ref] + [
            self._procrustes(ref, self._contours[i])
            for i in range(1, len(self._contours))
        ]
        self._mean_contour = self._compute_mean()

    def compute(self) -> None:
        """Вычисляет PCA на выровненных контурах: собственные векторы и значения."""
        if len(self._aligned_contours) < 2:
            return

        # Плоские векторы формы (2n,) для каждого контура
        W = np.array([c._data.flatten() for c in self._aligned_contours])  # (s, 2n)
        mean_flat = W.mean(axis=0)

        # Ковариационная матрица (2n, 2n)
        diffs = W - mean_flat                                               # (s, 2n)
        cov = (diffs.T @ diffs) / (len(W) - 1)                             # (2n, 2n)

        # Собственные векторы и значения, отсортированные по убыванию
        eigen_values, eigen_vectors = np.linalg.eigh(cov)
        order = np.argsort(eigen_values)[::-1]
        eigen_values = eigen_values[order]
        eigen_vectors = eigen_vectors[:, order]

        # Отрицательные значения — числовой шум, обнуляем
        eigen_values = np.maximum(eigen_values, 0.0)

        # Отбор k компонент, объясняющих 98% дисперсии
        total = eigen_values.sum()
        if total < 1e-12:
            k = 1
        else:
            cumulative = np.cumsum(eigen_values) / total
            k = int(np.searchsorted(cumulative, 0.98)) + 1
            k = min(k, len(eigen_values))

        self._eigen_values = eigen_values[:k]
        self._eigen_vectors = eigen_vectors[:, :k]        # (2n, k)
        self._current_weights = np.zeros(k)

    def _compute_mean(self) -> Contour:
        mean_data = np.mean([c._data for c in self._aligned_contours], axis=0)
        return Contour([Point(x, y) for x, y in mean_data])

    def _procrustes(self, ref: Contour, move: Contour) -> Contour:
        w_ref = ref._data.copy()
        w_move = move._data.copy()

        # Шаг 1-2: центрирование
        centroid_ref = w_ref.mean(axis=0)
        centroid_move = w_move.mean(axis=0)
        w_ref -= centroid_ref
        w_move -= centroid_move

        # Шаг 3-4: нормализация масштаба
        n = len(w_ref)
        s_ref  = np.sqrt(np.sum(w_ref  ** 2) / n)
        s_move = np.sqrt(np.sum(w_move ** 2) / n)
        w_ref  /= s_ref
        w_move /= s_move

        # Шаг 5: вычисление матрицы вращения через SVD
        H = w_ref.T @ w_move
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(U @ Vt)
        R = U @ np.diag([1.0, d]) @ Vt

        # Применяем вращение, масштаб и смещение
        w_aligned = (R @ w_move.T).T * s_ref + centroid_ref
        return Contour([Point(x, y) for x, y in w_aligned])
