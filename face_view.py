"""
Лента лиц в окне просмотра дубля: на каждого актёра, у которого записано лицо (телефон на голове), —
пробная голова (heroes/face_head.npz, 52 выражения), повторяющая мимику текущего кадра. Нет лица в кадре — голова серая.
"""
import os

import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

import face
import hero_view

HEAD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes", "face_head.npz")


def key(n):
    """browDown_L / browDownLeft / eyeBlinkLeft -> одно имя"""
    k = "".join(c for c in n.lower() if c.isalnum())
    if k.endswith("left"):
        k = k[:-4] + "l"
    elif k.endswith("right"):
        k = k[:-5] + "r"
    return k


class Head:
    def __init__(self, path=HEAD):
        z = np.load(path)
        self.V, self.F, self.C = z["verts"], z["faces"], z["vcol"]
        idx = {key(str(n)): i for i, n in enumerate(z["names"])}
        src = [idx.get(key(n), -1) for n in face.FACE_NAMES]
        self.use = np.array([i for i, j in enumerate(src) if j >= 0])
        self.D = z["deltas"][[src[i] for i in self.use]]          # (k, n, 3) в порядке FACE_NAMES[use]

    def pose(self, w):
        """w (52,) 0..1 -> вершины"""
        return self.V + np.tensordot(np.clip(w[self.use], 0, 1.5), self.D, 1)


class FaceStrip(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.head = None
        self.items = []                                            # (актёр, данные лица, вид)
        self.setVisible(False)

    def set_actors(self, faces):
        while self.lay.count():
            w = self.lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.items = []
        if not any(f is not None for f in faces) or not os.path.isfile(HEAD):
            self.setVisible(False)
            return
        if self.head is None:
            self.head = Head()
        for i, fv in enumerate(faces):
            if fv is None:
                continue
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            lab = QLabel(f"Лицо: актёр {i + 1}")
            lab.setObjectName("Muted")
            hv = hero_view.HeroView()
            hv.setMinimumHeight(170)
            hv.setFixedWidth(170)
            hv.azim, hv.elev = 90.0, 5.0                           # спереди: лицо смотрит к +Y
            hv.set_bounds(self.head.V.min(0) + [0, 0, 0.06], self.head.V.max(0))
            hv.radius = 0.16
            bl.addWidget(lab)
            bl.addWidget(hv)
            self.lay.addWidget(box)
            self.items.append((i, fv, hv))
        self.lay.addStretch(1)
        self.setVisible(True)

    def show_frame(self, f):
        for i, fv, hv in self.items:
            if f >= len(fv):
                continue
            w = fv[f]
            if np.isfinite(w[0]):
                V, C = self.head.pose(w), self.head.C
            else:
                V, C = self.head.V, np.full_like(self.head.C, 0.75)
            hv.set_scene([(V, self.head.F, C)], [], [])
