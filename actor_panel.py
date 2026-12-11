"""
actor_panel.py — панель «Обработка актёров»: запись нескольких камер -> отдельный скелет каждого актёра.

Работает и вкладкой внутри FreeMoCap (run_freemocap_enhanced.py), и отдельным окном:
    python actor_panel.py [папка_записи]

Ничего не выдумывает: всё, что показано, — это вывод mocap_multi.py и его report.json.
Модуль самодостаточный (без пакета gui), чтобы не путаться с пакетом gui самого FreeMoCap.
"""
import json
import os
import re
import sys

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, Signal, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget, QComboBox,
                               QPlainTextEdit, QSizePolicy, QDialog, QDoubleSpinBox, QListWidget, QCheckBox,
                               QListWidgetItem, QScrollArea)

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

T = {
    "ru": {
        "title": "Обработка актёров", "help": "Как пользоваться",
        "hint": "Из записи нескольких камер получаем отдельный скелет на каждого актёра — для Blender и Unity.",
        "folder": "Папка записи", "pick": "Выбрать…", "nofolder": "Выберите папку записи FreeMoCap",
        "actors": "Сколько актёров в кадре", "quality": "Точность",
        "q_best": "Лучшая (медленнее)", "q_mid": "Средняя", "q_fast": "Быстрая (черновик)",
        "run": "Обработать", "stop": "Остановить", "open": "Открыть папку с результатом", "again": "Обработать заново",
        "sync_ok": "Камеры выровнены по времени ({src}): опаздывают на {ms} мс.",
        "sync_none": "Камеры по времени не выравнивались. Совет: в начале дубля мигните фонариком телефона в сторону "
                     "камер — программа найдёт вспышку сама и уберёт разнобой камер.",
        "src_flash": "по вспышке", "src_ts": "по времени кадров",
        "cov_h": "Камеры над полом", "cov_btn": "Проверить расстановку камер",
        "cov_title": "Расстановка камер", "cov_tip": "Высота нужна, пока нет обработанной записи; после обработки "
        "пол находится сам по ступням актёров.", "cov_fail": "Не получилось проверить: {e}", "m": " м",
        "unity": "Выгрузить для Unity", "unity_busy": "Готовлю FBX для Unity…", "unity_ok": "FBX для Unity готовы: ",
        "blender": "Собрать в Blender", "blender_busy": "Собираю в Blender…", "blender_ok": "Сцена Blender готова: ",
        "blender_fail": "Blender не собрал сцену — подробности в журнале",
        "ready": "Готово к обработке", "need_videos": "В папке нет synchronized_videos/*.mp4",
        "need_calib": "Нет калибровки камер (*.toml) ни в папке, ни в FreeMoCap",
        "ok_folder": "Камер: {n}. Калибровка: {c}",
        "st0": "Подготовка", "st1": "Ищу людей на кадрах", "st2": "Снимаю искажение объектива",
        "st3": "Разбираю, кто есть кто", "st4": "Собираю 3D", "st5": "Чищу движение", "st6": "Готово",
        "left": "осталось ~{t}", "failed": "Обработка остановилась с ошибкой — подробности в журнале ниже",
        "stopped": "Остановлено", "actor": "Актёр {i}", "seen": "виден {p}% времени",
        "err": "камеры сходятся с точностью {e} пикс.", "cams": "в среднем {c} камеры на точку",
        "good": "Хорошо", "mid": "Так себе", "bad": "Плохо",
        "gaps": "Пропал из виду: {g}", "jumps": "Резкие скачки (возможно, актёры перепутались): кадры {j}",
        "noissues": "Пропусков и скачков нет", "log": "Журнал",
        "fewer": "Найдено актёров меньше, чем задано: {n}. Проверьте, что все видны хотя бы двум камерам.",
        "device_gpu": "Считаю на видеокарте", "device_cpu": "Считаю на процессоре (медленно)",
        "view": "Просмотр и правка", "markers": "Метки для предметов",
        "live": "живой скелет на камерах", "snd": "Звук дубля", "snd_rec": "● Записать звук", "snd_stop": "■ Остановить звук",
        "snd_on": "Идёт запись звука… Хлопните в ладоши в начале дубля — по хлопку звук встанет точно под движение.",
        "snd_saved": "Звук сохранён: {f}. Подключится к дублю сам при выгрузке для Unity.",
        "snd_empty": "Микрофон ничего не записал. Похоже, Windows не даёт к нему доступ: Параметры → Конфиденциальность "
                     "и защита → Микрофон → включите «Доступ к микрофону» и «Разрешить классическим приложениям».",
        "snd_nomic": "Микрофон не найден",
        "q_title": "Очередь дублей", "q_add": "Добавить эту запись", "q_add_many": "Добавить папку с дублями…",
        "q_del": "Убрать", "q_run": "Запустить очередь", "q_stop": "Остановить очередь", "q_unity": "после каждого — FBX для Unity",
        "q_wait": "ждёт", "q_busy": "считаю…", "q_ok": "готово", "q_fail": "ошибка", "q_unity_busy": "FBX для Unity…",
        "q_done": "Очередь готова: {ok} из {n} без ошибок", "q_hint": "Компьютер не уснёт, пока идёт очередь.",
        "props": "Предметы: {p}", "prop": "метка {id} — видна {s}% времени, остальное по руке{h}",
        "prop_h": ", в {side} руке актёра {a}", "contacts": "Касания: {n} (руки не проходят сквозь тела)",
        "audio": "Звук: {src}, {m}, сдвиг {o:+.2f} с", "swaps": "Ваши перестановки: {s}",
    },
    "en": {
        "title": "Actor processing", "help": "How to use",
        "hint": "Turns a multi-camera recording into a separate skeleton per actor — for Blender and Unity.",
        "folder": "Recording folder", "pick": "Browse…", "nofolder": "Choose a FreeMoCap recording folder",
        "actors": "Actors in the shot", "quality": "Accuracy",
        "q_best": "Best (slower)", "q_mid": "Medium", "q_fast": "Fast (draft)",
        "run": "Process", "stop": "Stop", "open": "Open result folder", "again": "Process again",
        "sync_ok": "Cameras aligned in time ({src}): delays {ms} ms.",
        "sync_none": "Cameras were not aligned in time. Tip: flash a phone torch at the cameras at the start of the "
                     "take — the program finds it and removes the timing mismatch.",
        "src_flash": "by flash", "src_ts": "by frame times",
        "cov_h": "Camera height", "cov_btn": "Check camera placement",
        "cov_title": "Camera placement", "cov_tip": "Height is used until a recording is processed; after that the "
        "floor is found from the actors' feet.", "cov_fail": "Could not check: {e}", "m": " m",
        "unity": "Export for Unity", "unity_busy": "Preparing FBX for Unity…", "unity_ok": "FBX for Unity ready: ",
        "blender": "Build in Blender", "blender_busy": "Building in Blender…", "blender_ok": "Blender scene ready: ",
        "blender_fail": "Blender failed — see the log",
        "ready": "Ready", "need_videos": "No synchronized_videos/*.mp4 in the folder",
        "need_calib": "No camera calibration (*.toml) in the folder or in FreeMoCap",
        "ok_folder": "Cameras: {n}. Calibration: {c}",
        "st0": "Preparing", "st1": "Finding people", "st2": "Removing lens distortion",
        "st3": "Matching who is who", "st4": "Building 3D", "st5": "Cleaning motion", "st6": "Done",
        "left": "~{t} left", "failed": "Processing failed — see the log below",
        "stopped": "Stopped", "actor": "Actor {i}", "seen": "visible {p}% of the time",
        "err": "cameras agree within {e} px", "cams": "{c} cameras per point on average",
        "good": "Good", "mid": "So-so", "bad": "Bad",
        "gaps": "Lost from view: {g}", "jumps": "Sudden jumps (actors may be swapped): frames {j}",
        "noissues": "No gaps or jumps", "log": "Log",
        "fewer": "Found fewer actors than requested: {n}. Make sure everyone is seen by at least two cameras.",
        "device_gpu": "Using the GPU", "device_cpu": "Using the CPU (slow)",
        "view": "Preview and fix", "markers": "Prop markers",
        "live": "live skeleton on cameras", "snd": "Take audio", "snd_rec": "● Record audio", "snd_stop": "■ Stop audio",
        "snd_on": "Recording audio… Clap once at the start of the take — the clap lines the sound up with the motion.",
        "snd_saved": "Audio saved: {f}. It is attached to the take automatically on Unity export.",
        "snd_empty": "The microphone recorded nothing. Windows probably blocks it: Settings → Privacy & security → "
                     "Microphone → turn on “Microphone access” and “Let desktop apps access your microphone”.",
        "snd_nomic": "No microphone found",
        "q_title": "Take queue", "q_add": "Add this recording", "q_add_many": "Add a folder of takes…",
        "q_del": "Remove", "q_run": "Run queue", "q_stop": "Stop queue", "q_unity": "then FBX for Unity",
        "q_wait": "waiting", "q_busy": "processing…", "q_ok": "done", "q_fail": "error", "q_unity_busy": "FBX for Unity…",
        "q_done": "Queue finished: {ok} of {n} without errors", "q_hint": "The computer won't sleep while the queue runs.",
        "props": "Props: {p}", "prop": "marker {id} — seen {s}% of the time, the rest follows the hand{h}",
        "prop_h": ", in actor {a}'s {side} hand", "contacts": "Contacts: {n} (hands don't pass through bodies)",
        "audio": "Audio: {src}, {m}, offset {o:+.2f} s", "swaps": "Your swaps: {s}",
    },
}

CSS = """
QWidget#ActorPanel { background-color: #f5f5f7; }
QWidget#ActorPanel, QWidget#ActorPanel * { font-family: "Segoe UI", sans-serif; }
QWidget#ActorPanel QWidget { background-color: transparent; }
QWidget#ActorPanel QLabel { color: #1d1d1f; font-size: 13px; background-color: transparent; border: none; }
QWidget#ActorPanel QLabel#Title { font-size: 22px; font-weight: 700; color: #1d1d1f; }
QWidget#ActorPanel QLabel#Hint { color: #6e6e73; }
QWidget#ActorPanel QLabel#Status { color: #2e7d32; }
QWidget#ActorPanel QLabel#Muted { color: #6e6e73; }
QWidget#ActorPanel QLabel#Bad { color: #c62828; }
QWidget#ActorPanel QFrame#Card { background-color: #ffffff; border: 1px solid #dcdce0; border-radius: 10px; }
QWidget#ActorPanel QDoubleSpinBox { background-color: #ffffff; color: #1d1d1f; border: 1px solid #c7c7cc;
    border-radius: 6px; padding: 6px 8px; font-size: 13px; min-width: 70px; min-height: 20px; }
QWidget#ActorPanel QDoubleSpinBox::up-button, QWidget#ActorPanel QDoubleSpinBox::down-button {
    background-color: #f0f0f2; border: none; width: 16px; }
QWidget#ActorPanel QLineEdit, QWidget#ActorPanel QComboBox { background-color: #ffffff; color: #1d1d1f;
    border: 1px solid #c7c7cc; border-radius: 6px; padding: 6px 8px; font-size: 13px; min-height: 20px; }
QWidget#ActorPanel QComboBox QAbstractItemView { background-color: #ffffff; color: #1d1d1f;
    selection-background-color: #1a73e8; selection-color: #ffffff; }
QWidget#ActorPanel QPushButton { background-color: #ffffff; color: #1d1d1f; border: 1px solid #c7c7cc;
    border-radius: 6px; padding: 8px 14px; font-size: 13px; min-height: 18px; }
QWidget#ActorPanel QScrollArea, QWidget#ActorPanel QWidget#PanelBody { background: transparent; }
QWidget#ActorPanel QPushButton:hover { border-color: #1a73e8; color: #1a73e8; }
QWidget#ActorPanel QPushButton:disabled { color: #b0b0b5; background-color: #f0f0f2; border-color: #e0e0e4; }
QWidget#ActorPanel QPushButton#Primary { background-color: #1a73e8; color: #ffffff; border: none; font-weight: 700;
    font-size: 15px; padding: 12px; }
QWidget#ActorPanel QPushButton#Primary:hover { background-color: #1557b0; color: #ffffff; }
QWidget#ActorPanel QPushButton#Primary:disabled { background-color: #c5d6f2; color: #ffffff; }
QWidget#ActorPanel QPushButton#Seg { min-width: 44px; font-weight: 700; font-size: 14px; }
QWidget#ActorPanel QPushButton#Seg:checked { background-color: #1a73e8; border-color: #1a73e8; color: #ffffff; }
QWidget#ActorPanel QPushButton#Link { border: none; background-color: transparent; color: #6e6e73;
    text-align: left; padding: 4px 0; }
QWidget#ActorPanel QProgressBar { background-color: #ececf0; border: none; border-radius: 6px; max-height: 12px;
    min-height: 12px; }
QWidget#ActorPanel QProgressBar::chunk { background-color: #1a73e8; border-radius: 6px; }
QWidget#ActorPanel QListWidget { background-color: #ffffff; color: #1d1d1f; border: 1px solid #dcdce0;
    border-radius: 6px; font-size: 12px; }
QWidget#ActorPanel QCheckBox { color: #1d1d1f; font-size: 13px; }
QWidget#ActorPanel QPlainTextEdit { background-color: #ffffff; color: #48484a; border: 1px solid #dcdce0;
    border-radius: 6px; font-family: Consolas, monospace; font-size: 11px; }
"""

VERDICT_COLOR = {"good": "#2e7d32", "mid": "#e67e00", "bad": "#c62828"}


def find_calibration(rec):
    import glob
    c = glob.glob(os.path.join(rec, "*camera_calibration*.toml"))
    if c:
        return c[0]
    last = os.path.join(os.path.expanduser("~"), "freemocap_data", "logs_info_and_settings",
                        "last_successful_calibration.toml")
    return last if os.path.exists(last) else None


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 60} мин {sec % 60:02d} с" if sec >= 60 else f"{sec} с"


class ActorPanel(QWidget):
    finished = Signal(str)  # путь к report.json

    def __init__(self, lang="ru", parent=None):
        super().__init__(parent)
        self.setObjectName("ActorPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(CSS)
        self.lang = lang if lang in T else "ru"
        self.t = T[self.lang]
        self.proc = None
        self.report_path = None
        self._build()
        self._check_folder()

    def _help(self):
        import mocap_help
        mocap_help.show_help(self, self.lang)

    # ----------------------------------------------------------------- вид
    def _card(self):
        f = QFrame()
        f.setObjectName("Card")
        lay = QVBoxLayout(f)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        return f, lay

    def _build(self):
        t = self.t
        # всё — в прокрутке: в низком окне кнопки не сплющиваются, а появляется полоса прокрутки
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("PanelBody")
        scroll.setWidget(body)
        scroll.viewport().setAutoFillBackground(False)
        body.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        outer.addWidget(scroll)
        self._scroll = scroll
        root = QVBoxLayout(body)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(14)
        title = QLabel(t["title"])
        title.setObjectName("Title")
        hint = QLabel(t["hint"])
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        head = QHBoxLayout()
        head.addWidget(title)
        head.addStretch()
        help_btn = QPushButton(t["help"])
        help_btn.clicked.connect(self._help)
        head.addWidget(help_btn)
        root.addLayout(head)
        root.addWidget(hint)

        # что обрабатываем
        card, lay = self._card()
        row = QHBoxLayout()
        lab = QLabel(t["folder"])
        lab.setMinimumWidth(170)
        self.folder = QLineEdit()
        self.folder.setPlaceholderText(t["nofolder"])
        self.folder.textChanged.connect(self._check_folder)
        pick = QPushButton(t["pick"])
        pick.clicked.connect(self._pick)
        row.addWidget(lab)
        row.addWidget(self.folder, 1)
        row.addWidget(pick)
        lay.addLayout(row)
        self.folder_state = QLabel("")
        self.folder_state.setObjectName("Status")
        lay.addWidget(self.folder_state)

        row = QHBoxLayout()
        lab = QLabel(t["actors"])
        lab.setMinimumWidth(170)
        row.addWidget(lab)
        self.actor_group = QButtonGroup(self)
        for n in (1, 2, 3, 4):
            b = QPushButton(str(n))
            b.setObjectName("Seg")
            b.setCheckable(True)
            b.setChecked(n == 2)
            self.actor_group.addButton(b, n)
            row.addWidget(b)
        row.addSpacing(30)
        lab = QLabel(t["quality"])
        row.addWidget(lab)
        self.quality = QComboBox()
        for key, mode in (("q_best", "performance"), ("q_mid", "balanced"), ("q_fast", "lightweight")):
            self.quality.addItem(t[key], mode)
        row.addWidget(self.quality)
        row.addStretch(1)
        lay.addLayout(row)

        row = QHBoxLayout()
        lab = QLabel(t["cov_h"])
        lab.setMinimumWidth(170)
        self.cam_h = QDoubleSpinBox()
        self.cam_h.setRange(0.3, 4.0)
        self.cam_h.setSingleStep(0.1)
        self.cam_h.setDecimals(1)
        self.cam_h.setValue(1.8)
        self.cam_h.setSuffix(t["m"])
        self.cam_h.setToolTip(t["cov_tip"])
        self.cov_btn = QPushButton(t["cov_btn"])
        self.cov_btn.clicked.connect(self._check_coverage)
        row.addWidget(lab)
        row.addWidget(self.cam_h)
        row.addSpacing(12)
        row.addWidget(self.cov_btn)
        self.markers_btn = QPushButton(t["markers"])
        self.markers_btn.clicked.connect(self._print_markers)
        row.addWidget(self.markers_btn)
        row.addStretch(1)
        lay.addLayout(row)

        row = QHBoxLayout()
        lab = QLabel(t["snd"])
        lab.setMinimumWidth(170)
        self.mic = QComboBox()
        self.mic.setMinimumWidth(260)
        self.snd_btn = QPushButton(t["snd_rec"])
        self.snd_btn.clicked.connect(self._toggle_sound)
        row.addWidget(lab)
        row.addWidget(self.mic)
        row.addWidget(self.snd_btn)
        row.addStretch(1)
        self.live_chk = QCheckBox(t["live"])
        self.live_chk.setChecked(True)
        self.live_chk.toggled.connect(self._live_toggled)
        row.addWidget(self.live_chk)
        lay.addLayout(row)
        self.snd_state = QLabel("")
        self.snd_state.setObjectName("Muted")
        self.snd_state.setWordWrap(True)
        self.snd_state.setVisible(False)
        lay.addWidget(self.snd_state)
        self.recorder = None
        self._fill_mics()
        root.addWidget(card)

        # ход работы
        card, lay = self._card()
        self.stage = QLabel(t["ready"])
        self.stage.setStyleSheet("font-size: 15px; font-weight: 600;")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setFormat("")
        self.eta = QLabel("")
        self.eta.setObjectName("Muted")
        lay.addWidget(self.stage)
        lay.addWidget(self.bar)
        lay.addWidget(self.eta)
        root.addWidget(card)

        # итог
        self.result_card, self.result_lay = self._card()
        self.result_card.setVisible(False)
        root.addWidget(self.result_card)

        # очередь дублей
        card, lay = self._card()
        head = QHBoxLayout()
        ql = QLabel(t["q_title"])
        ql.setStyleSheet("font-weight:600; font-size:14px;")
        head.addWidget(ql)
        head.addStretch(1)
        self.q_unity = QCheckBox(t["q_unity"])
        self.q_unity.setChecked(True)
        head.addWidget(self.q_unity)
        lay.addLayout(head)
        self.qlist = QListWidget()
        self.qlist.setMaximumHeight(110)
        lay.addWidget(self.qlist)
        row = QHBoxLayout()
        self.q_add_btn = QPushButton(t["q_add"])
        self.q_add_btn.clicked.connect(lambda: self._queue_add([self.folder.text().strip()]))
        self.q_many_btn = QPushButton(t["q_add_many"])
        self.q_many_btn.clicked.connect(self._queue_add_many)
        self.q_del_btn = QPushButton(t["q_del"])
        self.q_del_btn.clicked.connect(self._queue_del)
        self.q_run_btn = QPushButton(t["q_run"])
        self.q_run_btn.clicked.connect(self._queue_toggle)
        for b in (self.q_add_btn, self.q_many_btn, self.q_del_btn):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.q_run_btn)
        lay.addLayout(row)
        self.q_state = QLabel(t["q_hint"])
        self.q_state.setObjectName("Muted")
        lay.addWidget(self.q_state)
        self.queue, self.q_running, self.q_cur = [], False, -1
        self._queue_refresh()
        root.addWidget(card)

        # журнал (свёрнут)
        self.log_btn = QPushButton("▸ " + t["log"])
        self.log_btn.setObjectName("Link")
        self.log_btn.clicked.connect(self._toggle_log)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setVisible(False)
        self.log.setMaximumBlockCount(3000)
        root.addWidget(self.log_btn)
        root.addWidget(self.log, 1)
        root.addStretch(0)

        row = QHBoxLayout()
        self.open_btn = QPushButton(t["open"])
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self._open_result)
        self.run_btn = QPushButton(t["run"])
        self.run_btn.setObjectName("Primary")
        self.run_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.run_btn.clicked.connect(self._run_or_stop)
        self.blender_btn = QPushButton(t["blender"])
        self.blender_btn.setEnabled(False)
        self.blender_btn.clicked.connect(lambda: self._build_blender(False))
        self.unity_btn = QPushButton(t["unity"])
        self.unity_btn.setEnabled(False)
        self.unity_btn.clicked.connect(lambda: self._build_blender(True))
        self.bproc = None
        self.view_btn = QPushButton(t["view"])
        self.view_btn.setEnabled(False)
        self.view_btn.clicked.connect(self._open_viewer)
        row.addWidget(self.open_btn)
        row.addWidget(self.view_btn)
        row.addWidget(self.unity_btn)
        row.addWidget(self.blender_btn)
        row.addWidget(self.run_btn, 1)
        root.addLayout(row)

    def _toggle_log(self):
        v = not self.log.isVisible()
        self.log.setVisible(v)
        self.log_btn.setText(("▾ " if v else "▸ ") + self.t["log"])

    # ----------------------------------------------------------------- папка
    def set_recording(self, path, autostart=False, actors=None):
        if actors:
            b = self.actor_group.button(int(actors))
            if b:
                b.setChecked(True)
        self.folder.setText(path)
        if autostart and self.run_btn.isEnabled():
            self._start()

    def _pick(self):
        start = self.folder.text() or os.path.join(os.path.expanduser("~"), "freemocap_data", "recording_sessions")
        p = QFileDialog.getExistingDirectory(self, self.t["folder"], start)
        if p:
            self.folder.setText(p)

    def _check_folder(self):
        import glob
        rec = self.folder.text().strip()
        ok, msg = False, self.t["nofolder"]
        if rec and os.path.isdir(rec):
            vids = glob.glob(os.path.join(rec, "synchronized_videos", "*.mp4"))
            calib = find_calibration(rec)
            if not vids:
                msg = self.t["need_videos"]
            elif not calib:
                msg = self.t["need_calib"]
            else:
                ok, msg = True, self.t["ok_folder"].format(n=len(vids), c=os.path.basename(calib))
        self.folder_state.setText(("● " if ok else "✕ ") + msg)
        self.folder_state.setObjectName("Status" if ok else "Bad")
        self.folder_state.setStyle(self.folder_state.style())
        if self.proc is None:
            self.run_btn.setEnabled(ok)
            if self.bproc is None and not getattr(self, "q_running", False) and rec != getattr(self, "_last_rec", rec):
                self.stage.setText(self.t["ready"])
                self.bar.setValue(0)
                self.eta.setText("")
            self._existing_report(rec)
        self._last_rec = rec

    def _existing_report(self, rec):
        rp = os.path.join(rec, "multi_actor", "report.json") if rec else ""
        if rp and os.path.exists(rp):
            self.report_path = rp
            self._show_report()
            self.run_btn.setText(self.t["again"])
        else:
            self.result_card.setVisible(False)
            self.open_btn.setEnabled(False)
            self.blender_btn.setEnabled(False)
            self.unity_btn.setEnabled(False)
            self.view_btn.setEnabled(False)
            self.run_btn.setText(self.t["run"])

    # ----------------------------------------------------------------- запуск
    def _run_or_stop(self):
        if self.proc is not None:
            self.proc.kill()
            return
        self._start()

    def _start(self, rec=None):
        rec = rec or self.folder.text().strip()
        self.log.clear()
        self.result_card.setVisible(False)
        self.open_btn.setEnabled(False)
        self.blender_btn.setEnabled(False)
        self.unity_btn.setEnabled(False)
        self.view_btn.setEnabled(False)
        self.report_path = None
        self.bar.setValue(0)
        self.eta.setText("")
        self.stage.setText(self.t["st0"])
        self._stage = 0
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._done)
        args = ["-u", os.path.join(HERE, "mocap_multi.py"), rec, "--actors", str(self.actor_group.checkedId()),
                "--mode", self.quality.currentData()]
        self.log.appendPlainText("> " + " ".join([PYTHON] + args))
        self.proc.setWorkingDirectory(HERE)
        self.proc.start(PYTHON, args)
        self.run_btn.setText(self.t["stop"])
        self.folder.setEnabled(False)
        self._busy_rec = rec

    # доля полосы на каждый шаг: поиск людей — самый долгий
    SPAN = {0: (0, 20), 1: (20, 850), 2: (850, 860), 3: (860, 900), 4: (900, 960), 5: (960, 995), 6: (1000, 1000)}

    def _set_stage(self, k):
        if k < self._stage:
            return
        self._stage = k
        self.stage.setText(self.t[f"st{k}"])
        self.bar.setValue(self.SPAN[k][0])
        if k != 1:
            self.eta.setText("")

    def _read(self):
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        for line in re.split(r"[\r\n]+", data):
            line = line.strip()
            if not line:
                continue
            if "%|" in line:  # полосы загрузки моделей не засоряют журнал
                continue
            self.log.appendPlainText(line)
            if line.startswith("[0]"):
                self.eta.setText(self.t["device_gpu"] if "видеокарт" in line else self.t["device_cpu"])
            m = re.match(r"\[1\] кадр (\d+)/(\d+)\s+(\d+) с, осталось ~(\d+) с", line)
            if m:
                self._set_stage(1)
                f, n, left = int(m.group(1)), int(m.group(2)), int(m.group(4))
                a, b = self.SPAN[1]
                self.bar.setValue(int(a + (b - a) * (f + 1) / max(n, 1)))
                self.eta.setText(f"{f + 1} / {n}  ·  " + self.t["left"].format(t=fmt_time(left)))
                continue
            m = re.match(r"\[(\d)\]", line)
            if m:
                k = int(m.group(1))
                if k == 1 and "кэш" not in line:
                    continue
                if "Multi-Actor Pipeline" in line:
                    k = 5
                self._set_stage(min(k, 6))
            if "Multi-Actor Pipeline (Stage 5)" in line:
                self._set_stage(5)
            if line.startswith("[6] ГОТОВО"):
                self.report_path = line.split("ГОТОВО", 1)[1].strip()

    def _done(self, code, _status):
        killed = self._stage < 6 and code != 0 and self.proc.exitStatus() == QProcess.ExitStatus.CrashExit
        self.proc = None
        self.folder.setEnabled(True)
        ok = bool(self.report_path and os.path.exists(self.report_path) and code == 0)
        if self.q_running and self.q_cur >= 0:
            if ok and self.q_unity.isChecked() and not killed:
                self.queue[self.q_cur]["state"] = "q_unity_busy"
                self._queue_refresh()
                self._show_report()
                self._build_blender(True)
                return
            self.queue[self.q_cur]["state"] = "q_ok" if ok else "q_fail"
            if killed:
                self._queue_stop()
            else:
                QTimer.singleShot(200, self._queue_next)
        if ok:
            self._set_stage(6)
            self.bar.setValue(1000)
            self._show_report()
            self.run_btn.setText(self.t["again"])
            self.finished.emit(self.report_path)
        else:
            self.stage.setText(self.t["stopped"] if killed else self.t["failed"])
            self.run_btn.setText(self.t["run"])
            if not killed and not self.log.isVisible():
                self._toggle_log()
        self._check_folder()

    # ----------------------------------------------------------------- итог
    def _clear_results(self):
        while self.result_lay.count():
            it = self.result_lay.takeAt(0)
            w = it.widget()
            if w:
                w.hide()          # сразу убрать с экрана: deleteLater срабатывает не мгновенно
                w.setParent(None)
                w.deleteLater()

    def _show_report(self):
        t = self.t
        try:
            with open(self.report_path, encoding="utf-8") as fh:
                rep = json.load(fh)
        except Exception:
            return
        self._clear_results()
        fps = rep.get("fps", 30) or 30
        want = self.actor_group.checkedId()
        if len(rep["actors"]) < want:
            w = QLabel(t["fewer"].format(n=len(rep["actors"])))
            w.setObjectName("Bad")
            w.setWordWrap(True)
            self.result_lay.addWidget(w)
        sync = rep.get("sync") or {}
        src = sync.get("source") or []
        if src:
            names = {"вспышка": t["src_flash"], "время кадров": t["src_ts"]}
            w = QLabel(t["sync_ok"].format(src=", ".join(names.get(x, x) for x in src),
                                           ms=", ".join(f"{x:+.0f}" for x in sync.get("offset_ms", []))))
            w.setObjectName("Muted")
        else:
            w = QLabel(t["sync_none"])
            w.setObjectName("Muted")
        w.setWordWrap(True)
        self.result_lay.addWidget(w)
        extra = []
        if rep.get("props"):
            items = []
            for pr in rep["props"]:
                h = ""
                if pr.get("holder"):
                    side = pr["holder"][1] if self.lang == "ru" else ("left" if pr["holder"][1] == "левой" else "right")
                    h = t["prop_h"].format(a=pr["holder"][0] + 1, side=side)
                items.append(t["prop"].format(id=pr["id"], s=pr["seen_pct"], h=h))
            extra.append(t["props"].format(p="; ".join(items)))
        if rep.get("contacts"):
            extra.append(t["contacts"].format(n=len(rep["contacts"])))
        au = rep.get("audio") or {}
        if au.get("ok"):
            extra.append(t["audio"].format(src=au["source"], m=au["method"], o=au["offset_s"]))
        if rep.get("swaps"):
            extra.append(t["swaps"].format(s=", ".join(f"{x['frame'] / fps:.1f} с: {x['a'] + 1}⇄{x['b'] + 1}"
                                                       for x in rep["swaps"])))
        for line in extra:
            w = QLabel(line)
            w.setObjectName("Muted")
            w.setWordWrap(True)
            self.result_lay.addWidget(w)
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        for r, a in enumerate(rep["actors"]):
            seen, err = a.get("frames_visible_pct", 0), a.get("mean_reproj_px")
            score = "good" if seen >= 95 and err is not None and err < 8 and not a.get("jumps") else \
                ("mid" if seen >= 80 and err is not None and err < 15 else "bad")
            name = QLabel(t["actor"].format(i=a["actor"] + 1))
            name.setStyleSheet("font-weight:700; font-size:14px;")
            verdict = QLabel(t[score])
            verdict.setStyleSheet(f"color:{VERDICT_COLOR[score]}; font-weight:700;")
            parts = [t["seen"].format(p=seen)]
            if err is not None:
                parts.append(t["err"].format(e=err))
            parts.append(t["cams"].format(c=a.get("mean_cams_per_point", 0)))
            info = QLabel(" · ".join(parts))
            issues = []
            if a.get("gaps"):
                issues.append(t["gaps"].format(g=", ".join(f"{g0 / fps:.1f}–{g1 / fps:.1f} с" for g0, g1 in a["gaps"][:6])))
            if a.get("jumps"):
                issues.append(t["jumps"].format(j=", ".join(str(j) for j in a["jumps"][:8])))
            iss = QLabel("\n".join(issues) if issues else t["noissues"])
            iss.setObjectName("Muted" if not issues else "Bad")
            iss.setWordWrap(True)
            grid.addWidget(name, r * 2, 0)
            grid.addWidget(verdict, r * 2, 1)
            grid.addWidget(info, r * 2, 2)
            grid.addWidget(iss, r * 2 + 1, 2)
        grid.setColumnStretch(2, 1)
        holder = QWidget()
        holder.setLayout(grid)
        self.result_lay.addWidget(holder)
        self.result_card.setVisible(True)
        self.open_btn.setEnabled(True)
        self.blender_btn.setEnabled(self.bproc is None)
        self.unity_btn.setEnabled(self.bproc is None)
        self.view_btn.setEnabled(True)

    def _check_coverage(self):
        """Схема сверху: сколько камер видят человека целиком в каждой точке пола (coverage_check.py)."""
        import coverage_check
        rec = self.folder.text().strip()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            out = os.path.join(rec, "camera_coverage.png") if rec and os.path.isdir(rec) else None
            st = coverage_check.run(rec if rec and os.path.isdir(rec) else
                                    os.path.expanduser("~/freemocap_data/logs_info_and_settings"),
                                    cam_height=self.cam_h.value(), out=out, lang=self.lang)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            self.folder_state.setObjectName("Bad")
            self.folder_state.setText(self.t["cov_fail"].format(e=e))
            self.folder_state.style().unpolish(self.folder_state)
            self.folder_state.style().polish(self.folder_state)
            return
        QApplication.restoreOverrideCursor()
        dlg = QDialog(self)
        dlg.setObjectName("ActorPanel")
        dlg.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        dlg.setStyleSheet(CSS)
        dlg.setWindowTitle(self.t["cov_title"])
        v = QVBoxLayout(dlg)
        pic = QLabel()
        pic.setPixmap(QPixmap(st["image"]).scaledToHeight(620, Qt.TransformationMode.SmoothTransformation))
        pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(pic)
        for line in st["advice"]:
            lab = QLabel(line)
            lab.setWordWrap(True)
            v.addWidget(lab)
        btn = QPushButton("OK")
        btn.setObjectName("Primary")
        btn.clicked.connect(dlg.accept)
        v.addWidget(btn)
        self._cov_dialog = dlg
        dlg.open()

    def _build_blender(self, unity_only=False):
        """Скелеты всех актёров -> Blender (дополнение FreeMoCap) -> одна сцена multi_actor/all_actors.blend."""
        rec = os.path.dirname(os.path.dirname(self.report_path)) if self.report_path else ""
        if not rec or self.bproc is not None:
            return
        import blender_path
        blender = blender_path.find() or blender_path.ask(self, self.lang)
        if not blender:
            return
        self.blender_btn.setEnabled(False)
        self.unity_btn.setEnabled(False)
        self.run_btn.setEnabled(False)
        self._unity_only = unity_only
        self._blend_out = ""
        self.stage.setText(self.t["unity_busy" if unity_only else "blender_busy"])
        self.eta.setText("")
        self.bproc = QProcess(self)
        self.bproc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.bproc.setProcessEnvironment(env)
        self.bproc.readyReadStandardOutput.connect(self._read_blender)
        self.bproc.finished.connect(self._blender_done)
        self.bproc.setWorkingDirectory(HERE)
        self.bproc.start(PYTHON, ["-u", os.path.join(HERE, "blender_multi_actor.py"), rec, "--blender", blender]
                         + (["--unity-only"] if unity_only else []))

    def _read_blender(self):
        data = bytes(self.bproc.readAllStandardOutput()).decode("utf-8", "replace")
        for line in data.splitlines():
            line = line.strip()
            if not line or "INFO" in line or "WARNING" in line:
                continue
            self.log.appendPlainText(line)
            if line.startswith("["):
                busy = self.t["unity_busy" if getattr(self, "_unity_only", False) else "blender_busy"]
                self.stage.setText(busy + "  " + line.split("]", 1)[0] + "]")
            if line.startswith("ГОТОВО"):
                self._blend_out = line[len("ГОТОВО"):].strip()

    def _blender_done(self, code, _status):
        self.bproc = None
        if self.q_running and self.q_cur >= 0 and self.queue[self.q_cur]["state"] == "q_unity_busy":
            ok = code == 0 and bool(getattr(self, "_blend_out", ""))
            self.queue[self.q_cur]["state"] = "q_ok" if ok else "q_fail"
            self.run_btn.setEnabled(True)
            self.blender_btn.setEnabled(True)
            self.unity_btn.setEnabled(True)
            self.stage.setText(self.t["unity_ok"] + self._blend_out if ok else self.t["blender_fail"])
            if self.report_path:
                self._show_report()
            QTimer.singleShot(200, self._queue_next)
            return
        self.run_btn.setEnabled(True)
        self.blender_btn.setEnabled(True)
        self.unity_btn.setEnabled(True)
        out = getattr(self, "_blend_out", "")
        if code == 0 and out:
            if getattr(self, "_unity_only", False):
                self.stage.setText(self.t["unity_ok"] + out)
                QDesktopServices.openUrl(QUrl.fromLocalFile(out))
            else:
                self.stage.setText(self.t["blender_ok"] + os.path.basename(out))
                QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(out)))
        else:
            self.stage.setText(self.t["blender_fail"])
            self.log.setVisible(True)

    # ----------------------------------------------------------------- просмотр, метки
    def _open_viewer(self):
        if not self.report_path:
            return
        import take_viewer
        rec = os.path.dirname(os.path.dirname(self.report_path))
        try:
            self._viewer = take_viewer.TakeViewer(rec, lang=self.lang, css=CSS, parent=self)
        except Exception as e:
            self.stage.setText(str(e))
            return
        self._viewer.applied.connect(self._show_report)
        self._viewer.show()

    def _live_toggled(self, on):
        try:
            import live_skeleton
            if live_skeleton.get() is not None:
                live_skeleton.get().enabled = bool(on)
        except Exception:
            pass

    def _print_markers(self):
        import props
        d = props.print_markers([0, 1, 2, 3, 4, 5, *props.BADGES], os.path.join(HERE, "markers"))
        QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    # ----------------------------------------------------------------- звук
    def _fill_mics(self):
        try:
            from PySide6.QtMultimedia import QMediaDevices
            devs = QMediaDevices.audioInputs()
        except Exception:
            devs = []
        self.mic.clear()
        for d in devs:
            self.mic.addItem(d.description(), d)
        if not devs:
            self.mic.addItem(self.t["snd_nomic"], None)
            self.snd_btn.setEnabled(False)

    def _toggle_sound(self):
        from PySide6.QtMultimedia import QAudioInput, QMediaCaptureSession, QMediaFormat, QMediaRecorder
        import datetime
        import take_audio
        if self.recorder is not None:
            self.recorder.stop()
            return
        dev = self.mic.currentData()
        if dev is None:
            return
        os.makedirs(take_audio.POOL, exist_ok=True)
        self._snd_file = os.path.join(take_audio.POOL, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".wav")
        self._snd_session = QMediaCaptureSession()
        self._snd_input = QAudioInput(dev)
        self._snd_session.setAudioInput(self._snd_input)
        self.recorder = QMediaRecorder()
        self._snd_session.setRecorder(self.recorder)
        fmt = QMediaFormat(QMediaFormat.FileFormat.Wave)
        fmt.setAudioCodec(QMediaFormat.AudioCodec.Wave)
        self.recorder.setMediaFormat(fmt)
        self.recorder.setOutputLocation(QUrl.fromLocalFile(self._snd_file))
        self.recorder.recorderStateChanged.connect(self._sound_state)
        self.recorder.record()
        self.snd_btn.setText(self.t["snd_stop"])
        self.snd_state.setText(self.t["snd_on"])
        self.snd_state.setObjectName("Muted")
        self.snd_state.setVisible(True)
        self.mic.setEnabled(False)

    def _sound_state(self, st):
        from PySide6.QtMultimedia import QMediaRecorder
        if st != QMediaRecorder.RecorderState.StoppedState:
            return
        path = self.recorder.actualLocation().toLocalFile() or self._snd_file
        self.recorder = None
        self.snd_btn.setText(self.t["snd_rec"])
        self.mic.setEnabled(True)
        size = os.path.getsize(path) if os.path.isfile(path) else 0
        if size < 4000:   # только заголовок — звука не было
            self.snd_state.setText(self.t["snd_empty"])
            self.snd_state.setObjectName("Bad")
            try:
                os.remove(path)
            except OSError:
                pass
        else:
            self.snd_state.setText(self.t["snd_saved"].format(f=os.path.basename(path)))
            self.snd_state.setObjectName("Muted")
        self.snd_state.style().unpolish(self.snd_state)
        self.snd_state.style().polish(self.snd_state)

    # ----------------------------------------------------------------- очередь
    def _queue_refresh(self):
        self.qlist.clear()
        for it in self.queue:
            st = self.t[it["state"]]
            QListWidgetItem(f"{st:>12}   {it['rec']}", self.qlist)
        busy = self.q_running
        self.q_run_btn.setText(self.t["q_stop"] if busy else self.t["q_run"])
        self.q_run_btn.setEnabled(busy or any(i["state"] == "q_wait" for i in self.queue))
        self.q_del_btn.setEnabled(not busy and bool(self.queue))

    def _queue_add(self, recs):
        import glob
        have = {i["rec"] for i in self.queue}
        for r in recs:
            r = os.path.normpath(r) if r else ""
            if r and r not in have and glob.glob(os.path.join(r, "synchronized_videos", "*.mp4")) and find_calibration(r):
                self.queue.append({"rec": r, "state": "q_wait"})
                have.add(r)
        self._queue_refresh()

    def _queue_add_many(self):
        start = self.folder.text() or os.path.join(os.path.expanduser("~"), "freemocap_data", "recording_sessions")
        p = QFileDialog.getExistingDirectory(self, self.t["q_add_many"], start)
        if not p:
            return
        subs = [os.path.join(p, d) for d in sorted(os.listdir(p)) if os.path.isdir(os.path.join(p, d))]
        self._queue_add([p] + subs)

    def _queue_del(self):
        row = self.qlist.currentRow()
        if 0 <= row < len(self.queue) and not self.q_running:
            self.queue.pop(row)
            self._queue_refresh()

    def _queue_toggle(self):
        if self.q_running:
            self._queue_stop()
            if self.proc is not None:
                self.proc.kill()
            return
        self.q_running = True
        self._keep_awake(True)
        self._queue_next()

    def _queue_next(self):
        if not self.q_running:
            return
        nxt = [k for k, it in enumerate(self.queue) if it["state"] == "q_wait"]
        if not nxt:
            ok = sum(1 for i in self.queue if i["state"] == "q_ok")
            self.q_state.setText(self.t["q_done"].format(ok=ok, n=len(self.queue)))
            self._queue_stop()
            return
        self.q_cur = nxt[0]
        self.queue[self.q_cur]["state"] = "q_busy"
        self._queue_refresh()
        rec = self.queue[self.q_cur]["rec"]
        self.folder.blockSignals(True)
        self.folder.setText(rec)
        self.folder.blockSignals(False)
        self._start(rec)

    def _queue_stop(self):
        self.q_running = False
        self.q_cur = -1
        for it in self.queue:
            if it["state"] in ("q_busy", "q_unity_busy"):
                it["state"] = "q_wait"
        self._keep_awake(False)
        self._queue_refresh()

    @staticmethod
    def _keep_awake(on):
        """не давать Windows уснуть, пока идёт очередь"""
        try:
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
        except Exception:
            pass

    def _open_result(self):
        if self.report_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(self.report_path)))


def main():
    app = QApplication(sys.argv)
    w = ActorPanel("ru")
    w.setWindowTitle("FreeMoCap — несколько актёров")
    w.resize(1000, 940)
    if len(sys.argv) > 1:
        w.set_recording(sys.argv[1])
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
