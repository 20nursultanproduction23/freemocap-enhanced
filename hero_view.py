"""
Простое 3D-рисование для окна просмотра: сетки героев с плоской заливкой, линии (пол, предметы), подписи.
Без OpenGL — QPainter, треугольники от дальних к ближним. Мышь: тянуть — повернуть вид, колесо — ближе/дальше.
"""
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget


class HeroView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(360)
        self.azim, self.elev, self.zoom = -70.0, 18.0, 1.0
        self.center = np.array([0.0, 0.0, 0.9])
        self.radius = 2.5
        self.meshes, self.lines, self.labels = [], [], []
        self._drag = None

    def set_bounds(self, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.center = (lo + hi) / 2
        self.radius = max(1.2, float(np.max(hi - lo)) / 2 + 0.4)

    def set_scene(self, meshes, lines, labels):
        """meshes: [(V (n,3), F (m,3), цвет вершин (n,3) 0..1)], lines: [(точки (k,3), "#rrggbb", толщина)],
        labels: [(точка (3,), текст, "#rrggbb")]"""
        self.meshes, self.lines, self.labels = meshes, lines, labels
        self.update()

    # ----------------------------------------------------------------- камера
    def _basis(self):
        a, e = np.radians(self.azim), np.radians(self.elev)
        fwd = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # от центра к камере
        right = np.array([-np.sin(a), np.cos(a), 0.0])
        up = np.cross(fwd, right)
        return fwd, right, up

    def _project(self, P):
        fwd, right, up = self._basis()
        d = P - self.center
        x, y, z = d @ right, d @ up, d @ fwd
        dist = self.radius * 3.2 / self.zoom
        s = min(self.width(), self.height()) * 0.5 * 3.2 / (self.radius * 3.2 / self.zoom) * 0.95
        k = dist / np.maximum(dist - z, 0.05)                    # лёгкая перспектива
        return np.stack([self.width() / 2 + x * s * k, self.height() / 2 - y * s * k], -1), z

    # ----------------------------------------------------------------- рисование
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#ffffff"))
        fwd, _, _ = self._basis()
        light = fwd * 0.8 + np.array([0.0, 0.0, 0.6])
        light /= np.linalg.norm(light)
        # линии пола — под всем
        for pts, col, w in self.lines:
            if col != "#c7c7cc":
                continue
            self._polyline(p, pts, col, w)
        tris, cols, depth = [], [], []
        for V, F, C in self.meshes:
            if V is None:
                continue
            xy, z = self._project(V)
            a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            n = np.cross(b - a, c - a)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            facing = n @ fwd
            keep = np.isfinite(xy[F]).all((1, 2))
            shade = 0.35 + 0.65 * np.abs(n @ light)
            col = C[F].mean(1) * shade[:, None]
            tris.append(xy[F][keep])
            cols.append(np.clip(col[keep], 0, 1))
            depth.append(z[F].mean(1)[keep])
        if tris:
            T = np.concatenate(tris)
            Cc = (np.concatenate(cols) * 255).astype(int)
            order = np.argsort(np.concatenate(depth))
            p.setPen(Qt.PenStyle.NoPen)
            for i in order:
                t = T[i]
                p.setBrush(QColor(Cc[i, 0], Cc[i, 1], Cc[i, 2]))
                p.drawPolygon(QPolygonF([QPointF(t[0, 0], t[0, 1]), QPointF(t[1, 0], t[1, 1]), QPointF(t[2, 0], t[2, 1])]))
        for pts, col, w in self.lines:
            if col == "#c7c7cc":
                continue
            self._polyline(p, pts, col, w)
        f = QFont(self.font())
        f.setPointSize(12)
        f.setBold(True)
        p.setFont(f)
        for pt, text, col in self.labels:
            if not np.isfinite(pt).all():
                continue
            xy, _ = self._project(np.asarray(pt, float)[None])
            p.setPen(QColor(col))
            p.drawText(QPointF(xy[0, 0] - 5, xy[0, 1]), text)
        p.end()

    def _polyline(self, p, pts, col, w):
        pts = np.asarray(pts, float)
        if len(pts) < 2:
            return
        xy, _ = self._project(pts)
        p.setPen(QPen(QColor(col), w))
        for a, b in zip(xy[:-1], xy[1:]):
            if np.isfinite(a).all() and np.isfinite(b).all():
                p.drawLine(QPointF(*a), QPointF(*b))

    # ----------------------------------------------------------------- мышь
    def mousePressEvent(self, e):
        self._drag = (e.position().x(), e.position().y(), self.azim, self.elev)

    def mouseMoveEvent(self, e):
        if self._drag:
            x0, y0, a0, e0 = self._drag
            self.azim = a0 - (e.position().x() - x0) * 0.4
            self.elev = float(np.clip(e0 + (e.position().y() - y0) * 0.3, -5, 85))
            self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None

    def wheelEvent(self, e):
        self.zoom = float(np.clip(self.zoom * (1.1 if e.angleDelta().y() > 0 else 1 / 1.1), 0.4, 5))
        self.update()
