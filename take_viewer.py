"""
Окно «Просмотр и правка»: скелеты всех актёров в 3D прямо в программе, шкала времени, ручная перестановка.

  * 3D: актёры своими цветами, предметы (по меткам) — тремя стрелками осей; крутить мышью, колесо — ближе.
  * шкала: на каждого актёра полоса «виден», красные засечки — резкие скачки (похоже на путаницу),
    зелёные — касания, синие черты — ваши перестановки. Щелчок по шкале — перейти к кадру.
  * «Поменять местами с этого кадра» — с текущего кадра и до конца актёры меняются. Сразу видно в 3D;
    «Применить» пересчитывает чистку и папки актёров (поиск людей заново не идёт — это быстро).
"""
import glob
import json
import os
import sys

import numpy as np
from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, Signal
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget,
                               QSizePolicy, QLineEdit, QCheckBox, QStackedWidget, QApplication)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

COLORS = ["#1a73e8", "#e65100", "#2e7d32", "#8e24aa"]
BONES = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27),
         (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32), (0, 7), (0, 8)]
FINGERS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
           (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]

TT = {
    "ru": {"title": "Просмотр и правка", "play": "▶", "pause": "❚❚", "frame": "кадр {f} / {n}  ·  {t:.2f} с",
           "swap": "Поменять местами с этого кадра", "undo": "Отменить последнюю", "apply": "Применить и пересчитать",
           "next": "К следующему скачку ▸", "pending": "Есть неприменённые перестановки: {n}",
           "applying": "Пересчитываю…", "applied": "Готово: актёры пересчитаны", "fail": "Пересчёт упал — см. журнал",
           "noswap": "Перестановок нет", "and": "и", "actor": "Актёр {i}", "props": "предметы: {n}",
           "legend": "Шкала: полоса — актёр виден, красное — скачок, зелёное — касание, синее — перестановка, "
                     "серое — отрезается, оранжевый уголок — удар, фиолетовое — кусок для игры",
           "clips": "Куски для игры:", "cname": "имя: удар, блок, стойка…", "cloop": "по кругу",
           "cin": "Начало куска", "cout": "Конец куска", "cadd": "Добавить кусок", "cauto": "Найти куски сами",
           "cdel": "Убрать кусок", "cactor": "актёр {n}", "cnone": "кусков нет",
           "cinfo": "{name}: актёр {a}, {s:.2f}–{e:.2f} с{loop}", "cloopmark": ", по кругу",
           "csaved": "Куски сохранены: {n}. В Unity они станут отдельными анимациями (файл clips.json).",
           "view": "Вид:", "sticks": "палочки", "addhero": "добавить героя (FBX)…",
           "baking": "Готовлю героя {n}… (Blender, ~10 с, один раз)", "herofail": "Герой не загрузился: {e}",
           "tin": "Начало здесь", "tout": "Конец здесь", "tnone": "Без обрезки",
           "trim": "Обрезка: {a:.2f}–{b:.2f} с", "trim_pending": "обрезка изменена"},
    "en": {"title": "Preview and fix", "play": "▶", "pause": "❚❚", "frame": "frame {f} / {n}  ·  {t:.2f} s",
           "swap": "Swap from this frame", "undo": "Undo last", "apply": "Apply and recompute",
           "next": "Next jump ▸", "pending": "Unapplied swaps: {n}",
           "applying": "Recomputing…", "applied": "Done: actors recomputed", "fail": "Recompute failed — see log",
           "noswap": "No swaps", "and": "and", "actor": "Actor {i}", "props": "props: {n}",
           "legend": "Timeline: bar — actor visible, red — jump, green — contact, blue — swap, grey — cut off, orange tick — hit, purple — game clip",
           "clips": "Game clips:", "cname": "name: attack, block, idle…", "cloop": "loop",
           "cin": "Clip start", "cout": "Clip end", "cadd": "Add clip", "cauto": "Find clips",
           "cdel": "Remove clip", "cactor": "actor {n}", "cnone": "no clips",
           "cinfo": "{name}: actor {a}, {s:.2f}–{e:.2f} s{loop}", "cloopmark": ", loop",
           "csaved": "Clips saved: {n}. In Unity they become separate animations (clips.json).",
           "view": "View:", "sticks": "sticks", "addhero": "add hero (FBX)…",
           "baking": "Preparing hero {n}… (Blender, ~10 s, once)", "herofail": "Hero failed to load: {e}",
           "tin": "Start here", "tout": "End here", "tnone": "No trim",
           "trim": "Trim: {a:.2f}–{b:.2f} s", "trim_pending": "trim changed"},
}


def load_take(multi):
    import scene_frame
    with open(os.path.join(multi, "report.json"), encoding="utf-8") as fh:
        rep = json.load(fh)
    fps = float(rep.get("fps") or 30)
    W = scene_frame.load(multi, fps, refresh=True)
    actors = []
    for d in sorted(glob.glob(os.path.join(multi, "actor_*")), key=lambda p: int(p.rsplit("_", 1)[1])):
        od = os.path.join(d, "output_data")
        b = np.load(os.path.join(od, "mediapipe_body_3d_xyz.npy"))
        lh = np.load(os.path.join(od, "mediapipe_left_hand_3d_xyz.npy"))
        rh = np.load(os.path.join(od, "mediapipe_right_hand_3d_xyz.npy"))
        raw = os.path.join(od, "raw_triangulated_133.npy")
        vis = np.isfinite(np.load(raw)[:, :17, 0]).any(1) if os.path.isfile(raw) else np.isfinite(b[:, 0, 0])
        fp = os.path.join(od, "face_blendshapes.npy")
        pp = os.path.join(od, "presence.npy")
        actors.append({"body": scene_frame.apply(W, b), "body_mm": b, "lh": scene_frame.apply(W, lh), "rh": scene_frame.apply(W, rh),
                       "vis": vis, "face": np.load(fp) if os.path.isfile(fp) else None,
                       "present": np.load(pp) if os.path.isfile(pp) else np.ones(len(b), bool)})
    props = []
    R = np.asarray(W["R"])
    for p in sorted(glob.glob(os.path.join(multi, "props", "prop_*.npz"))):
        z = np.load(p)
        props.append({"id": os.path.basename(p)[5:-4], "pos": scene_frame.apply(W, z["pos"]),
                      "rot": np.einsum("ij,fjk->fik", R, z["rot"])})
    return rep, fps, actors, props


class Timeline(QWidget):
    seek = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(70)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.n, self.cur, self.rows, self.swaps, self.contacts = 1, 0, [], [], []
        self.cut = None   # (начало, конец) оставляемого куска в кадрах шкалы
        self.clips = []   # [(начало, конец, актёр)] в кадрах шкалы
        self.hits = []    # кадры ударов

    def set_data(self, n, rows, swaps, contacts):
        self.n, self.rows, self.swaps, self.contacts = max(1, n), rows, swaps, contacts
        self.setMinimumHeight(18 * max(1, len(rows)) + 20)
        self.update()

    def set_cur(self, f):
        self.cur = f
        self.update()

    def _x(self, f):
        return 8 + (self.width() - 16) * f / max(1, self.n - 1)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#ffffff"))
        for r, row in enumerate(self.rows):
            y = 8 + r * 18
            vis = row["vis"]
            p.fillRect(8, y, self.width() - 16, 12, QColor("#ececf0"))
            col = QColor(COLORS[r % len(COLORS)])
            f0 = None
            for f in range(len(vis) + 1):
                on = f < len(vis) and vis[f]
                if on and f0 is None:
                    f0 = f
                elif not on and f0 is not None:
                    x0, x1 = self._x(f0), self._x(f)
                    p.fillRect(int(x0), y, max(1, int(x1 - x0)), 12, col)
                    f0 = None
            p.setPen(QPen(QColor("#c62828"), 2))
            for j in row.get("jumps", []):
                x = int(self._x(j))
                p.drawLine(x, y - 2, x, y + 14)
        p.setPen(QPen(QColor("#2e7d32"), 3))
        yb = 8 + len(self.rows) * 18
        for c in self.contacts:
            p.drawLine(int(self._x(c["from"])), yb, int(self._x(c["to"])) + 1, yb)
        p.setPen(QPen(QColor("#0d47a1"), 2, Qt.PenStyle.DashLine))
        for s in self.swaps:
            x = int(self._x(s["frame"]))
            p.drawLine(x, 2, x, self.height() - 2)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ff6d00"))
        for hf in self.hits:
            x = self._x(hf)
            p.drawPolygon([QPointF(x - 5, 0), QPointF(x + 5, 0), QPointF(x, 8)])
        for a, b, act in self.clips:
            p.fillRect(int(self._x(a)), self.height() - 5, max(2, int(self._x(b) - self._x(a))), 4, QColor("#8e44ad"))
        if self.cut:
            a, b = self.cut
            shade = QColor(0, 0, 0, 70)
            if a > 0:
                p.fillRect(0, 0, int(self._x(a)), self.height(), shade)
            if b < self.n - 1:
                xb = int(self._x(b))
                p.fillRect(xb, 0, self.width() - xb, self.height(), shade)
        p.setPen(QPen(QColor("#1d1d1f"), 2))
        x = int(self._x(self.cur))
        p.drawLine(x, 0, x, self.height())
        p.end()

    def mousePressEvent(self, e):
        self._go(e.position().x())

    def mouseMoveEvent(self, e):
        self._go(e.position().x())

    def _go(self, x):
        f = int(round((x - 8) / max(1, self.width() - 16) * (self.n - 1)))
        self.seek.emit(int(np.clip(f, 0, self.n - 1)))


class TakeViewer(QDialog):
    applied = Signal()

    def __init__(self, recording, lang="ru", css="", parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.rec = recording
        self.multi = os.path.join(recording, "multi_actor")
        self.t = TT.get(lang, TT["ru"])
        self.setObjectName("ActorPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        if css:
            self.setStyleSheet(css)
        self.setWindowTitle(self.t["title"])
        self.resize(1100, 820)
        v = QVBoxLayout(self)
        self.fig = Figure(figsize=(9, 6), facecolor="#ffffff")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.fig.subplots_adjust(0, 0, 1, 1)
        import hero_view
        self.hview = hero_view.HeroView()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.canvas)
        self.stack.addWidget(self.hview)
        v.addWidget(self.stack, 1)
        import face_view
        self.faces = face_view.FaceStrip()
        v.addWidget(self.faces)
        self.hero = None
        self._heroes = {}
        self.timeline = Timeline()
        self.timeline.seek.connect(self.goto)
        v.addWidget(self.timeline)
        leg = QLabel(self.t["legend"])
        leg.setObjectName("Muted")
        v.addWidget(leg)
        row = QHBoxLayout()
        self.play_btn = QPushButton(self.t["play"])
        self.play_btn.setFixedWidth(52)
        self.play_btn.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.goto)
        self.flabel = QLabel("")
        self.flabel.setMinimumWidth(190)
        self.next_btn = QPushButton(self.t["next"])
        self.next_btn.clicked.connect(self.next_jump)
        row.addWidget(self.play_btn)
        row.addWidget(self.slider, 1)
        row.addWidget(self.flabel)
        row.addWidget(self.next_btn)
        self.view_lab = QLabel(self.t["view"])
        self.view_box = QComboBox()
        self._fill_views()
        self.view_box.activated.connect(self._view_changed)
        row.addWidget(self.view_lab)
        row.addWidget(self.view_box)
        v.addLayout(row)
        row = QHBoxLayout()
        self.ca, self.cb = QComboBox(), QComboBox()
        self.swap_btn = QPushButton(self.t["swap"])
        self.swap_btn.clicked.connect(self.add_swap)
        self.undo_btn = QPushButton(self.t["undo"])
        self.undo_btn.clicked.connect(self.undo)
        self.apply_btn = QPushButton(self.t["apply"])
        self.apply_btn.setObjectName("Primary")
        self.apply_btn.clicked.connect(self.apply)
        self.state = QLabel("")
        self.state.setObjectName("Muted")
        row.addWidget(self.ca)
        self.and_lab = QLabel(self.t["and"])
        row.addWidget(self.and_lab)
        row.addWidget(self.cb)
        row.addWidget(self.swap_btn)
        row.addWidget(self.undo_btn)
        self.tin_btn, self.tout_btn, self.tnone_btn = (QPushButton(self.t[k]) for k in ("tin", "tout", "tnone"))
        self.tin_btn.clicked.connect(lambda: self.set_trim(0))
        self.tout_btn.clicked.connect(lambda: self.set_trim(1))
        self.tnone_btn.clicked.connect(lambda: self.set_trim(None))
        row.addStretch(1)
        for b in (self.tin_btn, self.tout_btn, self.tnone_btn):
            row.addWidget(b)
        row.addWidget(self.apply_btn)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel(self.t["clips"]))
        self.c_actor = QComboBox()
        self.c_name = QLineEdit()
        self.c_name.setPlaceholderText(self.t["cname"])
        self.c_loop = QCheckBox(self.t["cloop"])
        self.cin_btn, self.cout_btn, self.cadd_btn, self.cauto_btn, self.cdel_btn = (
            QPushButton(self.t[k]) for k in ("cin", "cout", "cadd", "cauto", "cdel"))
        self.cin_btn.clicked.connect(lambda: self._clip_mark(0))
        self.cout_btn.clicked.connect(lambda: self._clip_mark(1))
        self.cadd_btn.clicked.connect(self.add_clip)
        self.cauto_btn.clicked.connect(self.auto_clips)
        self.cdel_btn.clicked.connect(self.del_clip)
        self.c_list = QComboBox()
        self.c_list.setMinimumWidth(230)
        self.c_list.activated.connect(self._clip_go)
        for w in (self.c_actor, self.c_name, self.c_loop, self.cin_btn, self.cout_btn, self.cadd_btn, self.cauto_btn,
                  self.c_list, self.cdel_btn):
            row.addWidget(w)
        self.c_name.setMinimumWidth(150)
        v.addLayout(row)
        self.c_mark = [None, None]
        v.addWidget(self.state)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.proc = None
        self.log = []
        self.reload()

    # ----------------------------------------------------------------- данные
    def reload(self):
        self.rep, self.fps, self.actors, self.props = load_take(self.multi)
        self.n = min(len(a["body"]) for a in self.actors) if self.actors else 1
        p = os.path.join(self.multi, "edits.json")
        ed = json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}
        self.saved = ed.get("swaps", [])
        self.clips = ed.get("clips", [])
        self.pending = []
        self.full_n = int(self.rep.get("frames_full") or self.n)
        self.trim = self.rep.get("trim") or [0, self.full_n - 1]
        self.t0 = self.trim[0]                      # кадр записи, с которого начинается показ
        self.new_trim = list(self.trim)
        for cb in (self.ca, self.cb):
            cb.clear()
            for i in range(len(self.actors)):
                cb.addItem(self.t["actor"].format(i=i + 1), i)
        if len(self.actors) > 1:
            self.cb.setCurrentIndex(1)
        two = len(self.actors) == 2
        for w in (self.ca, self.cb, self.and_lab):
            w.setVisible(not two)
        self.swap_btn.setEnabled(len(self.actors) >= 2)
        allp = np.concatenate([a["body"].reshape(-1, 3) for a in self.actors]) if self.actors else np.zeros((1, 3))
        allp = allp[np.isfinite(allp).all(1)]
        lo, hi = np.percentile(allp, 1, 0), np.percentile(allp, 99, 0)
        c = (lo + hi) / 2
        r = max(1.0, (hi - lo)[:2].max() / 2 + 0.3)
        self.lim = (c[0] - r, c[0] + r), (c[1] - r, c[1] + r), (0, max(2.0, hi[2] + 0.2))
        self.slider.blockSignals(True)
        self.slider.setRange(0, self.n - 1)
        self.slider.blockSignals(False)
        self.cur = min(getattr(self, "cur", 0), self.n - 1)
        self._update_state()
        self._fill_clips()
        self.faces.set_actors([a.get("face") for a in self.actors])
        self.goto(self.cur)

    def _order(self):
        """какой сохранённый актёр показывать в каждой строке с учётом НЕприменённых перестановок"""
        na = len(self.actors)
        perm = np.tile(np.arange(na), (self.n, 1))
        for s in self.pending:                     # по порядку действий — как и при пересчёте
            a, b, f = s["a"], s["b"], int(np.clip(s["frame"] - self.t0, 0, self.n))
            tmp = perm[f:, a].copy()
            perm[f:, a] = perm[f:, b]
            perm[f:, b] = tmp
        return perm

    def _rows(self):
        perm = self._order()
        rows = []
        for i in range(len(self.actors)):
            vis = np.array([self.actors[perm[f, i]]["vis"][f] for f in range(self.n)])
            jumps = self.rep["actors"][i].get("jumps", []) if i < len(self.rep.get("actors", [])) else []
            rows.append({"vis": vis, "jumps": jumps if not self.pending else []})
        return rows

    def _update_state(self):
        shown = [dict(x, frame=x["frame"] - self.t0) for x in self.saved + self.pending
                 if 0 <= x["frame"] - self.t0 < self.n]
        self.timeline.set_data(self.n, self._rows(), shown, self.rep.get("contacts", []))
        self.timeline.cut = (self.new_trim[0] - self.t0, self.new_trim[1] - self.t0)
        self.timeline.hits = [h["frame"] for h in self.rep.get("hits", [])]
        trim_changed = self.new_trim != list(self.trim)
        parts = []
        if self.pending:
            parts.append(self.t["pending"].format(n=len(self.pending)))
        elif self.saved:
            parts.append(", ".join(f"{(s['frame'] - self.t0) / self.fps:.1f} с: {s['a'] + 1}⇄{s['b'] + 1}" for s in self.saved))
        else:
            parts.append(self.t["noswap"])
        if self.new_trim != [0, self.full_n - 1]:
            parts.append(self.t["trim"].format(a=self.new_trim[0] / self.fps, b=self.new_trim[1] / self.fps))
        if trim_changed:
            parts.append(self.t["trim_pending"])
        self.state.setText("  ·  ".join(parts))
        self.apply_btn.setEnabled((bool(self.pending) or trim_changed) and self.proc is None)
        self.undo_btn.setEnabled(bool(self.pending or self.saved))

    # ----------------------------------------------------------------- рисование
    def goto(self, f):
        f = int(np.clip(f, 0, self.n - 1))
        self.cur = f
        if self.slider.value() != f:
            self.slider.blockSignals(True)
            self.slider.setValue(f)
            self.slider.blockSignals(False)
        self.timeline.set_cur(f)
        self.flabel.setText(self.t["frame"].format(f=f + self.t0, n=self.full_n - 1, t=(f + self.t0) / self.fps))
        self.draw(f)
        self.faces.show_frame(f)

    def draw(self, f):
        if getattr(self, "hero", None) is not None:
            self._draw_hero(f)
            return
        ax = self.ax
        el, az = (ax.elev, ax.azim) if getattr(self, "_drawn", False) else (18, -70)
        ax.cla()
        ax.set_proj_type("ortho")
        perm = self._order()
        for i in range(len(self.actors)):
            a = self.actors[perm[f, i]]
            if f < len(a["present"]) and not a["present"][f]:
                continue                                  # человека ещё (или уже) нет в кадре
            col = COLORS[i % len(COLORS)]
            b = a["body"][f]
            for p, q in BONES:
                if np.isfinite(b[[p, q]]).all():
                    ax.plot(*b[[p, q]].T, color=col, lw=2.5)
            for h in (a["lh"][f], a["rh"][f]):
                for p, q in FINGERS:
                    if np.isfinite(h[[p, q]]).all():
                        ax.plot(*h[[p, q]].T, color=col, lw=1)
            if np.isfinite(b[[7, 8]]).all():
                hc = b[[7, 8]].mean(0)
                ax.scatter(*hc, color=col, s=90)
                ax.text(hc[0], hc[1], hc[2] + 0.22, str(i + 1), color=col, fontsize=12, fontweight="bold")
            if not a["vis"][f]:
                ax.text(*np.nan_to_num(np.nanmean(b, 0)), "?", color=col, fontsize=14)
        for pr in self.props:
            p, R = pr["pos"][f], pr["rot"][f]
            if np.isfinite(p).all() and np.isfinite(R).all():
                for k, c in enumerate(("#d32f2f", "#388e3c", "#1565c0")):
                    e = p + R[:, k] * 0.18
                    ax.plot(*np.stack([p, e]).T, color=c, lw=3)
        (x0, x1), (y0, y1), (z0, z1) = self.lim
        xx, yy = np.meshgrid(np.linspace(x0, x1, 9), np.linspace(y0, y1, 9))
        ax.plot_wireframe(xx, yy, np.zeros_like(xx), color="#c7c7cc", lw=0.5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_zlim(z0, z1)
        ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0), zoom=1.45)
        ax.set_facecolor("#ffffff")
        ax.set_axis_off()
        ax.view_init(elev=el, azim=az)
        self._drawn = True
        self.canvas.draw_idle()

    def toggle(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText(self.t["play"])
        else:
            self._t0, self._f0 = None, self.cur
            self.timer.start(40)
            self.play_btn.setText(self.t["pause"])

    def _tick(self):
        import time
        now = time.perf_counter()
        if self._t0 is None:
            self._t0 = now
        f = self._f0 + int((now - self._t0) * self.fps)
        if f >= self.n:
            self._t0, self._f0, f = now, 0, 0
        self.goto(f)

    def next_jump(self):
        js = sorted(j for a in self.rep.get("actors", []) for j in a.get("jumps", []) if j > self.cur)
        if js:
            self.goto(js[0])

    # ----------------------------------------------------------------- правки
    def add_swap(self):
        if len(self.actors) < 2:
            return
        a, b = (0, 1) if len(self.actors) == 2 else (self.ca.currentData(), self.cb.currentData())
        if a == b:
            return
        self.pending.append({"frame": int(self.cur + self.t0), "a": int(a), "b": int(b)})
        self._update_state()
        self.draw(self.cur)

    # ----------------------------------------------------------------- герой
    def _fill_views(self, select=None):
        import hero_pose
        self.view_box.blockSignals(True)
        self.view_box.clear()
        self.view_box.addItem(self.t["sticks"], None)
        for n in hero_pose.available():
            self.view_box.addItem(n, n)
        self.view_box.addItem(self.t["addhero"], "__add__")
        if select:
            self.view_box.setCurrentIndex(max(0, self.view_box.findData(select)))
        self.view_box.blockSignals(False)

    def _view_changed(self, i):
        import hero_pose
        key = self.view_box.itemData(i)
        if key == "__add__":
            from PySide6.QtWidgets import QFileDialog
            start = os.environ.get("MOCAP_HERO_DIR", os.path.expanduser("~"))
            fbx, _ = QFileDialog.getOpenFileName(self, self.t["addhero"], start if os.path.isdir(start) else "", "FBX (*.fbx)")
            if not fbx:
                self._fill_views(self.hero.name if self.hero else None)
                return
            name = os.path.splitext(os.path.basename(fbx))[0]
            self.state.setText(self.t["baking"].format(n=name))
            QApplication.processEvents()
            try:
                hero_pose.bake(fbx)
            except Exception as e:
                self.state.setText(self.t["herofail"].format(e=e))
                self._fill_views(None)
                return
            self._fill_views(name)
            key = name
        self.set_hero(key)

    def set_hero(self, name):
        import hero_pose
        if not name:
            self.hero = None
            self.stack.setCurrentWidget(self.canvas)
        else:
            try:
                if name not in self._heroes:
                    self._heroes[name] = hero_pose.Hero(os.path.join(hero_pose.HERO_DIR, name + ".npz"))
                self.hero = self._heroes[name]
                self.stack.setCurrentWidget(self.hview)
                (x0, x1), (y0, y1), (z0, z1) = self.lim
                self.hview.set_bounds((x0, y0, 0), (x1, y1, 2.0))
            except Exception as e:
                self.state.setText(self.t["herofail"].format(e=e))
                self.hero = None
                self.stack.setCurrentWidget(self.canvas)
        self.draw(self.cur)

    def _draw_hero(self, f):
        perm = self._order()
        meshes, lines, labels = [], [], []
        for i in range(len(self.actors)):
            a = self.actors[perm[f, i]]
            if f < len(a["present"]) and not a["present"][f]:
                continue
            col = np.array(QColor(COLORS[i % len(COLORS)]).getRgbF()[:3])
            V = self.hero.pose(a["body"][f], a["lh"][f], a["rh"][f])
            if V is None:
                continue
            meshes.append((V, self.hero.faces, 0.55 * self.hero.vcol + 0.45 * col))
            top = V[:, 2].max()
            hc = a["body"][f][[7, 8]].mean(0) if np.isfinite(a["body"][f][[7, 8]]).all() else V.mean(0)
            labels.append((np.array([hc[0], hc[1], top + 0.15]), str(i + 1) + ("" if a["vis"][f] else " ?"),
                           COLORS[i % len(COLORS)]))
        for pr in self.props:
            p, R = pr["pos"][f], pr["rot"][f]
            if np.isfinite(p).all() and np.isfinite(R).all():
                for k, c in enumerate(("#d32f2f", "#388e3c", "#1565c0")):
                    lines.append((np.stack([p, p + R[:, k] * 0.18]), c, 3))
        (x0, x1), (y0, y1), _ = self.lim
        for x in np.linspace(x0, x1, 9):
            lines.append((np.array([[x, y0, 0], [x, y1, 0]]), "#c7c7cc", 1))
        for y in np.linspace(y0, y1, 9):
            lines.append((np.array([[x0, y, 0], [x1, y, 0]]), "#c7c7cc", 1))
        self.hview.set_scene(meshes, lines, labels)

    # ----------------------------------------------------------------- нарезка
    def _fill_clips(self):
        if not hasattr(self, "c_actor"):
            return
        na = len(self.actors)
        if self.c_actor.count() != na:
            self.c_actor.clear()
            self.c_actor.addItems([self.t["cactor"].format(n=i + 1) for i in range(na)])
        self.c_list.clear()
        if not self.clips:
            self.c_list.addItem(self.t["cnone"])
        for c in self.clips:
            self.c_list.addItem(self.t["cinfo"].format(name=c["name"], a=c["actor"] + 1, s=c["start"] / self.fps,
                                                       e=c["end"] / self.fps,
                                                       loop=self.t["cloopmark"] if c.get("loop") else ""))
        self.cdel_btn.setEnabled(bool(self.clips))
        self.timeline.clips = [(c["start"] - self.t0, c["end"] - self.t0, c["actor"]) for c in self.clips]
        self.timeline.update()

    def _clip_mark(self, which):
        self.c_mark[which] = int(self.cur + self.t0)
        a, b = self.c_mark
        self.state.setText(f"{self.t['clips']} " + "–".join("…" if x is None else f"{x / self.fps:.2f} с" for x in (a, b)))

    def _save_clips(self):
        import clips as _clips
        _clips.save_clips(self.multi, self.clips)
        self._fill_clips()
        self.state.setText(self.t["csaved"].format(n=len(self.clips)))

    def add_clip(self):
        a, b = self.c_mark
        if a is None or b is None or a == b:
            return
        a, b = min(a, b), max(a, b)
        loop = self.c_loop.isChecked()
        act = max(0, self.c_actor.currentIndex())
        if loop:
            import clips as _clips
            body = self.actors[act]["body_mm"]
            b = _clips.best_loop_end(body, a - self.t0, b - self.t0, self.fps) + self.t0
        name = self.c_name.text().strip() or f"clip_{len(self.clips) + 1}"
        self.clips.append({"name": name, "actor": act, "start": a, "end": b, "loop": loop})
        self.c_mark = [None, None]
        self.c_name.clear()
        self._save_clips()

    def auto_clips(self):
        import clips as _clips
        act = max(0, self.c_actor.currentIndex())
        keep = [c for c in self.clips if c["actor"] != act]
        n_move = n_idle = 0
        for s, e, loop in _clips.auto_split(self.actors[act]["body_mm"][:self.n], self.fps):
            if loop:
                n_idle += 1
                name = f"a{act + 1}_idle_{n_idle}"
            else:
                n_move += 1
                name = f"a{act + 1}_move_{n_move}"
            keep.append({"name": name, "actor": act, "start": s + self.t0, "end": e + self.t0, "loop": loop})
        self.clips = sorted(keep, key=lambda c: (c["actor"], c["start"]))
        self._save_clips()

    def del_clip(self):
        i = self.c_list.currentIndex()
        if 0 <= i < len(self.clips):
            self.clips.pop(i)
            self._save_clips()

    def _clip_go(self, i):
        if 0 <= i < len(self.clips):
            self.goto(self.clips[i]["start"] - self.t0)

    def set_trim(self, which):
        if which is None:
            self.new_trim = [0, self.full_n - 1]
        else:
            f = int(self.cur + self.t0)
            self.new_trim[which] = f
            if self.new_trim[1] <= self.new_trim[0]:
                self.new_trim = [min(self.new_trim), max(self.new_trim) + 1] if which == 0 else \
                    [max(0, f - 1), f]
        self._update_state()

    def undo(self):
        if self.pending:
            self.pending.pop()
        elif self.saved:
            # отмена уже применённой: такая же перестановка на том же кадре возвращает как было
            s = self.saved[-1]
            self.pending.append(dict(s))
        self._update_state()
        self.draw(self.cur)

    def apply(self):
        if self.proc is not None or (not self.pending and self.new_trim == list(self.trim)):
            return
        # перестановки идут поверх уже применённых, по порядку; та же перестановка сразу после такой же — отмена
        saved = list(self.saved)
        for s in self.pending:
            if saved and saved[-1]["frame"] == s["frame"] and {saved[-1]["a"], saved[-1]["b"]} == {s["a"], s["b"]}:
                saved.pop()
            else:
                saved.append(s)
        with open(os.path.join(self.multi, "edits.json"), "w", encoding="utf-8") as fh:
            ed = {"swaps": saved}
            if self.new_trim != [0, self.full_n - 1]:
                ed["trim"] = self.new_trim
            json.dump(ed, fh, ensure_ascii=False, indent=1)
        self.state.setText(self.t["applying"])
        self.apply_btn.setEnabled(False)
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.proc.setProcessEnvironment(env)
        self.proc.readyReadStandardOutput.connect(
            lambda: self.log.append(bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")))
        self.proc.finished.connect(self._applied)
        self.proc.setWorkingDirectory(HERE)
        self.proc.start(sys.executable, ["-u", os.path.join(HERE, "mocap_multi.py"), self.rec, "--rebuild"])

    def _applied(self, code, _st):
        self.proc = None
        if code == 0:
            self.reload()
            self.state.setText(self.t["applied"])
            self.applied.emit()
        else:
            self.state.setText(self.t["fail"])
            self.apply_btn.setEnabled(True)

    def closeEvent(self, e):
        self.timer.stop()
        super().closeEvent(e)


if __name__ == "__main__":
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    w = TakeViewer(sys.argv[1])
    w.show()
    sys.exit(app.exec())
