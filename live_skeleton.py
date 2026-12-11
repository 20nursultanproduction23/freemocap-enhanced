"""
Живой скелет во время записи: поверх картинки каждой камеры — грубый скелет и счётчик людей.

Сразу видно: «людей 1 из 2» (кто-то вышел из кадра или камера его потеряла) — красным, «у края» — жёлтым.
Распознавание идёт в отдельном процессе (live_worker.py) на видеокарте, по камерам по очереди (каждая
обновляется примерно раз в секунду) — запись не тормозит. Подключается в окне FreeMoCap (run_freemocap_enhanced.py) к картинкам камер.
"""
import json
import os
import struct
import subprocess
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

COCO_BONES = [(5, 6), (5, 11), (6, 12), (11, 12), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14),
              (14, 16), (0, 5), (0, 6)]
COLORS = ["#1a73e8", "#e65100", "#2e7d32", "#8e24aa", "#00838f", "#6d4c41"]
WIDTH = 640           # до такой ширины уменьшается кадр для распознавания
STALE_S = 3.0


def qimage_to_bgr(img, width=WIDTH):
    import cv2
    im = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = im.width(), im.height(), im.bytesPerLine()
    a = np.frombuffer(im.constBits(), np.uint8, count=bpl * h).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3)
    s = width / max(1, w)
    small = cv2.resize(a, (width, int(round(h * s)))) if s < 1 else a.copy()
    return cv2.cvtColor(small, cv2.COLOR_RGB2BGR), min(1.0, s)


class LiveSkeleton:
    def __init__(self, expected=lambda: 2, device="dml", mode="balanced"):
        self.expected = expected
        self.device, self.mode = device, mode
        self.enabled = True
        self.frames = {}           # камера -> (время, кадр BGR, масштаб)
        self.results = {}          # камера -> (время, точки (n,17,2) в долях кадра, баллы (n,17))
        self.model = None
        self.error = None
        self._lock = threading.Lock()
        self._stop = False
        self._thread = None

    # ----------------------------------------------------------------- распознавание
    def _load(self):
        here = os.path.dirname(os.path.abspath(__file__))
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.model = subprocess.Popen([sys.executable, os.path.join(here, "live_worker.py"), self.device],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      creationflags=flags)
        if not self._read().get("ready"):
            raise RuntimeError("распознавание не запустилось")

    def _read(self):
        while True:
            line = self.model.stdout.readline()
            if not line:
                return {}
            try:
                return json.loads(line)
            except ValueError:
                continue

    def process(self, cam, bgr):
        """распознать один кадр (вызывается из потока; можно и напрямую — для проверки)"""
        import cv2
        if self.model is None:
            self._load()
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        head = json.dumps({"cam": str(cam)}).encode()
        w = self.model.stdin
        w.write(struct.pack("<I", len(head)) + head + struct.pack("<I", len(jpg)) + jpg.tobytes())
        w.flush()
        r = self._read()
        pts = np.array(r["pts"], float).reshape(-1, 17, 2)
        scs = np.array(r["scs"], float).reshape(-1, 17)
        with self._lock:
            self.results[cam] = (time.time(), pts, scs)

    def _loop(self):
        try:
            self._load()
        except Exception as e:
            self.error = str(e)
            return
        while not self._stop:
            with self._lock:
                todo = [(self.results.get(c, (0,))[0], c) for c in self.frames]
            if not self.enabled or not todo:
                time.sleep(0.1)
                continue
            _, cam = min(todo)                                        # давно не обновлявшаяся камера
            with self._lock:
                _, bgr, _ = self.frames[cam]
            try:
                self.process(cam, bgr)
            except Exception as e:
                self.error = str(e)
                time.sleep(0.5)

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="live-skeleton")
            self._thread.start()

    def stop(self):
        self._stop = True
        if self.model is not None:
            try:
                self.model.stdin.close()
                self.model.terminate()
            except Exception:
                pass

    # ----------------------------------------------------------------- картинка камеры
    def submit(self, cam, qimage):
        if not self.enabled:
            return
        last = self.frames.get(cam)
        if last is not None and time.time() - last[0] < 0.15:
            return
        try:
            bgr, s = qimage_to_bgr(qimage)
        except Exception:
            return
        with self._lock:
            self.frames[cam] = (time.time(), bgr, s)
        self.start()

    def status(self, cam):
        """(текст, цвет) для камеры"""
        exp = max(1, int(self.expected() or 1))
        r = self.results.get(cam)
        if self.error and r is None:
            return "живой скелет не запустился", "#9e9e9e"
        if r is None or time.time() - r[0] > STALE_S:
            return "живой скелет: ждём…", "#9e9e9e"
        n = len(r[1])
        edge = any(((p[s > 0.35, 0] < 0.02) | (p[s > 0.35, 0] > 0.98)).any() for p, s in zip(r[1], r[2]))
        if n < exp:
            return f"людей {n} из {exp} — кого-то не видно", "#d32f2f"
        if n > exp:
            return f"людей {n} из {exp} — лишний в кадре", "#ef6c00"
        if edge:
            return f"людей {n} из {exp}, кто-то у края", "#f9a825"
        return f"людей {n} из {exp}", "#2e7d32"

    def overlay(self, cam, qimage):
        if not self.enabled:
            return qimage
        img = qimage.convertToFormat(QImage.Format.Format_RGB888).copy()
        w, h = img.width(), img.height()
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self.results.get(cam)
        if r is not None and time.time() - r[0] <= STALE_S:
            lw = max(2.0, w / 320)
            for k, (pts, sc) in enumerate(zip(r[1], r[2])):
                col = QColor(COLORS[k % len(COLORS)])
                p.setPen(QPen(col, lw))
                for a, b in COCO_BONES:
                    if sc[a] > 0.3 and sc[b] > 0.3:
                        p.drawLine(QPointF(pts[a, 0] * w, pts[a, 1] * h), QPointF(pts[b, 0] * w, pts[b, 1] * h))
                p.setBrush(col)
                for j in range(17):
                    if sc[j] > 0.3:
                        p.drawEllipse(QPointF(pts[j, 0] * w, pts[j, 1] * h), lw, lw)
        text, col = self.status(cam)
        f = QFont()
        f.setPixelSize(max(14, min(w, h) // 22))
        f.setBold(True)
        p.setFont(f)
        while p.fontMetrics().horizontalAdvance(text) + 32 > w and f.pixelSize() > 10:
            f.setPixelSize(f.pixelSize() - 2)
            p.setFont(f)
        tw = p.fontMetrics().horizontalAdvance(text) + 16
        th = p.fontMetrics().height() + 8
        p.fillRect(QRectF(8, 8, tw, th), QColor(255, 255, 255, 215))
        p.setPen(QColor(col))
        p.drawText(QRectF(8, 8, tw, th), Qt.AlignmentFlag.AlignCenter, text)
        p.end()
        return img


_LIVE = None


def install(expected_fn):
    """подключить к картинкам камер FreeMoCap (skellycam). -> объект LiveSkeleton (enabled — вкл/выкл)"""
    global _LIVE
    from skellycam.gui.qt.widgets.single_camera_view_widget import SingleCameraViewWidget as S
    if _LIVE is not None:
        _LIVE.expected = expected_fn
        return _LIVE
    _LIVE = LiveSkeleton(expected_fn)
    orig = S.handle_image_update

    def handle_image_update(self, q_image, frame_diagnostics_dictionary):
        cam = getattr(self, "_camera_id", id(self))
        try:
            _LIVE.submit(cam, q_image)
            q_image = _LIVE.overlay(cam, q_image)
        except Exception:
            pass
        return orig(self, q_image, frame_diagnostics_dictionary)

    S.handle_image_update = handle_image_update
    _LIVE.start()          # распознавание грузится заранее (первый раз до пары минут), пока ставят камеры
    return _LIVE


def get():
    return _LIVE
