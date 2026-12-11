"""
FreeMoCap Enhanced — launcher that patches MainWindow with dual-actor mode selection.

Usage:
    python run_freemocap_enhanced.py

This script monkey-patches FreeMoCap's MainWindow to add mode selection
(single/dual actor) before starting a new recording session. All existing
FreeMoCap functionality is preserved unchanged.
"""
import sys
import os
import json
import logging
import signal
import multiprocessing

from PySide6.QtCore import QObject, Signal, QTimer

# ── Path setup ──────────────────────────────────────────────────────────
ENHANCED_DIR = os.path.dirname(os.path.abspath(__file__))
ENHANCED_VERSION = "v4.0"   # версия мода: окно приветствия и заголовок
sys.path.insert(0, ENHANCED_DIR)

# Тёмные камеры: включить авто-выдержку, если выдержка FreeMoCap даёт чёрный кадр. Вне main() — камеры живут
# в дочерних процессах, а они на Windows заново выполняют этот файл.
import camera_exposure  # noqa: E402
camera_exposure.install()

logger = logging.getLogger(__name__)

# ── Global state: which actor mode is selected ──────────────────────────
class ActorModeState:
    mode: str = "single"
    settings: dict = {}

actor_mode_state = ActorModeState()

# ── Inline i18n (avoids importlib — loads JSON directly) ────────────────
_I18N_DIR = os.path.join(ENHANCED_DIR, "gui", "i18n")

class _InlineLocaleManager(QObject):
    """Minimal locale manager — loads strings from JSON files using absolute paths.

    Inherits QObject so that GUI widgets can connect to language_changed signal.
    Must be instantiated AFTER QApplication exists.
    """

    language_changed = Signal(str)

    def __init__(self, lang="en", parent=None):
        super().__init__(parent)
        self._language = lang
        self._strings = {}
        self._load(lang)

    def _load(self, lang):
        path = os.path.join(_I18N_DIR, f"strings_{lang}.json")
        if not os.path.exists(path):
            logger.warning(f"String bundle not found: {path} — using empty dict")
            self._strings = {}
            return
        with open(path, "r", encoding="utf-8") as f:
            self._strings = json.load(f)

    @property
    def language(self):
        return self._language

    def set_language(self, lang):
        if lang == self._language:
            return
        self._load(lang)
        self._language = lang
        self.language_changed.emit(lang)

    def t(self, key, **kwargs):
        template = self._strings.get(key)
        if template is None:
            return f"[MISSING:{key}]"
        if kwargs:
            try:
                return template.format(**kwargs)
            except (KeyError, IndexError):
                return template
        return template


# ── Dialog definition ───────────────────────────────────────────────────
def _make_dialog_class(locale):
    """Create the ModeSelectionDialog class with a specific locale."""
    from PySide6.QtWidgets import (
        QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFrame,
    )
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont

    class ModeSelectionDialog(QDialog):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("FreeMoCap")
            self.setMinimumSize(700, 450)
            self.setModal(True)
            self._selected = None
            self.actor_count = 2
            self._locale = locale
            self._setup_ui()
            self._refresh_text()
            self._select_mode("single")       # выбор по умолчанию: кнопка «Далее» сразу активна
            self._switch_lang(self._locale.language)

        def _setup_ui(self):
            from PySide6.QtGui import QPalette, QColor

            self.setAutoFillBackground(True)
            palette = self.palette()
            palette.setColor(QPalette.ColorRole.Window, QColor("#2b2b2b"))
            palette.setColor(QPalette.ColorRole.WindowText, QColor("#ffffff"))
            palette.setColor(QPalette.ColorRole.Base, QColor("#2b2b2b"))
            palette.setColor(QPalette.ColorRole.Text, QColor("#ffffff"))
            palette.setColor(QPalette.ColorRole.Button, QColor("#3a3a3a"))
            palette.setColor(QPalette.ColorRole.ButtonText, QColor("#ffffff"))
            self.setPalette(palette)

            root = QVBoxLayout(self)
            root.setContentsMargins(30, 20, 30, 20)
            root.setSpacing(16)

            self.setStyleSheet("""
                QDialog { background-color: #2b2b2b; }
                QLabel { color: #ffffff; background-color: #2b2b2b; }
            """)

            title = QLabel()
            title.setFont(QFont("Segoe UI", 18, QFont.Weight.Bold))
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title.setStyleSheet("color: #ffffff; background-color: #2b2b2b; font-size: 18px; font-weight: bold;")
            self._title = title
            root.addWidget(title)

            subtitle = QLabel()
            subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
            subtitle.setStyleSheet("color: #aaaaaa; font-size: 13px; background-color: #2b2b2b;")
            self._subtitle = subtitle
            root.addWidget(subtitle)

            tiles_row = QHBoxLayout()
            tiles_row.setSpacing(16)
            self._single_tile = self._build_tile("single", show_badge=False)
            self._dual_tile = self._build_tile("dual", show_badge=True)
            tiles_row.addWidget(self._single_tile, 1)
            tiles_row.addWidget(self._dual_tile, 1)
            root.addLayout(tiles_row)

            root.addStretch()

            lang_row = QHBoxLayout()
            lang_row.addStretch()
            self._lang_ru = QPushButton("RU")
            self._lang_en = QPushButton("EN")
            for btn, lang in [(self._lang_ru, "ru"), (self._lang_en, "en")]:
                btn.setFixedSize(36, 28)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda checked=False, l=lang: self._switch_lang(l))
            lang_row.addWidget(self._lang_ru)
            lang_row.addWidget(self._lang_en)
            root.addLayout(lang_row)

            btn_row = QHBoxLayout()
            btn_row.addStretch()
            cancel_btn = QPushButton()
            cancel_btn.setFixedSize(100, 36)
            cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            cancel_btn.setStyleSheet("""
                QPushButton {
                    background-color: transparent;
                    color: #aaaaaa;
                    border: 1px solid #555555;
                    border-radius: 6px;
                    font-size: 14px;
                    padding: 0 20px;
                }
                QPushButton:hover {
                    border-color: #1a73e8;
                    color: #1a73e8;
                }
            """)
            cancel_btn.clicked.connect(self.reject)
            self._cancel_btn = cancel_btn
            btn_row.addWidget(cancel_btn)

            ok_btn = QPushButton()
            ok_btn.setMinimumSize(160, 36)
            ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            ok_btn.setEnabled(False)
            ok_btn.setStyleSheet("""
                QPushButton {
                    background-color: #1a73e8; color: white;
                    border: none; border-radius: 6px;
                    font-size: 14px; font-weight: bold; padding: 0 20px;
                }
                QPushButton:hover { background-color: #1557b0; }
                QPushButton:disabled { background-color: #444; color: #888; }
            """)
            ok_btn.clicked.connect(self._on_ok)
            self._ok_btn = ok_btn
            btn_row.addWidget(ok_btn)
            root.addLayout(btn_row)

        def _build_tile(self, mode_id, show_badge=False):
            tile = QFrame()
            tile.setObjectName("Tile")
            tile.setCursor(Qt.CursorShape.PointingHandCursor)
            tile.setMinimumHeight(160)
            tile.setStyleSheet("""
                QFrame#Tile { background-color: #3a3a3a; border: 2px solid #555555; border-radius: 10px; }
                QFrame#Tile:hover { border-color: #1a73e8; }
            """)
            inner = QVBoxLayout(tile)
            inner.setContentsMargins(16, 12, 16, 12)
            inner.setSpacing(6)

            title_row = QHBoxLayout()
            title_lbl = QLabel()
            title_lbl.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
            title_lbl.setStyleSheet("background-color: #3a3a3a; color: #ffffff;")
            title_row.addWidget(title_lbl)
            setattr(self, f"_tile_title_{mode_id}", title_lbl)

            if show_badge:
                badge = QLabel("BETA")
                badge.setStyleSheet("""
                    background-color: #ff6b35; color: white;
                    border-radius: 4px; padding: 2px 8px;
                    font-size: 11px; font-weight: bold;
                """)
                badge.setFixedHeight(22)
                title_row.addWidget(badge)

            title_row.addStretch()
            inner.addLayout(title_row)

            desc = QLabel()
            desc.setWordWrap(True)
            desc.setStyleSheet("color: #aaaaaa; background-color: #3a3a3a; font-size: 12px;")
            inner.addWidget(desc)
            setattr(self, f"_tile_desc_{mode_id}", desc)
            inner.addStretch()
            if mode_id == "dual":
                row = QHBoxLayout()
                row.setSpacing(6)
                self._count_btns = {}
                for n in (2, 3, 4):
                    bt = QPushButton(str(n))
                    bt.setFixedSize(44, 34)
                    bt.setCursor(Qt.CursorShape.PointingHandCursor)
                    bt.clicked.connect(lambda checked=False, k=n: self._set_count(k))
                    row.addWidget(bt)
                    self._count_btns[n] = bt
                self._count_hint = QLabel()
                self._count_hint.setStyleSheet("background: transparent; color: #cccccc; font-size: 12px;")
                row.addWidget(self._count_hint)
                row.addStretch()
                inner.addLayout(row)

            tile._mode_id = mode_id
            tile.mousePressEvent = lambda e, m=mode_id: self._select_mode(m)
            # двойной щелчок по карточке — сразу дальше
            tile.mouseDoubleClickEvent = lambda e, m=mode_id: (self._select_mode(m), self._on_ok())
            setattr(self, f"_tile_{mode_id}", tile)
            return tile

        def _select_mode(self, mode_id):
            self._selected = mode_id
            self._ok_btn.setEnabled(True)
            for mid, tile in [("single", self._single_tile), ("dual", self._dual_tile)]:
                title_lbl = getattr(self, f"_tile_title_{mid}")
                desc_lbl = getattr(self, f"_tile_desc_{mid}")
                if mid == mode_id:
                    tile.setStyleSheet("""
                        QFrame#Tile { background-color: #1a73e8; border: 2px solid #1a73e8; border-radius: 10px; }
                    """)
                    title_lbl.setStyleSheet("background-color: #1a73e8; color: #ffffff;")
                    desc_lbl.setStyleSheet("color: #ffffff; background-color: #1a73e8; font-size: 12px;")
                else:
                    tile.setStyleSheet("""
                        QFrame#Tile { background-color: #3a3a3a; border: 2px solid #555555; border-radius: 10px; }
                        QFrame#Tile:hover { border-color: #1a73e8; }
                    """)
                    title_lbl.setStyleSheet("background-color: #3a3a3a; color: #ffffff;")
                    desc_lbl.setStyleSheet("color: #aaaaaa; background-color: #3a3a3a; font-size: 12px;")
            self._style_count()
            if hasattr(self, "_count_hint"):
                self._count_hint.setText("актёров в кадре" if self._locale.language == "ru" else "actors in the shot")

        def _set_count(self, n):
            self.actor_count = n
            self._select_mode("dual")

        def _style_count(self):
            dual = self._selected == "dual"
            for n, bt in getattr(self, "_count_btns", {}).items():
                on = n == getattr(self, "actor_count", 2)
                if on and dual:
                    st = "background:#ffffff; color:#1a73e8; border:none; border-radius:6px; font-size:15px; font-weight:bold;"
                elif dual:
                    st = "background:transparent; color:#ffffff; border:1px solid #ffffff; border-radius:6px; font-size:15px;"
                else:
                    st = ("background:#3a3a3a; color:#ffffff; border:1px solid #888888; border-radius:6px; font-size:15px; font-weight:bold;"
                          if on else "background:#3a3a3a; color:#999999; border:1px solid #555555; border-radius:6px; font-size:15px;")
                bt.setStyleSheet(st)

        def _on_ok(self):
            actor_mode_state.mode = self._selected or "single"
            self.accept()

        def _switch_lang(self, lang):
            self._locale.set_language(lang)
            try:
                import mocap_help as _mh
                _mh.set_lang(lang)
            except Exception:
                pass
            self._refresh_text()
            cur = self._locale.language
            for btn, l in [(self._lang_ru, "ru"), (self._lang_en, "en")]:
                color = "#1a73e8" if l == cur else "#666666"
                btn.setStyleSheet(f"""
                    QPushButton {{
                        border: 1px solid {color}; border-radius: 4px;
                        color: {color}; font-size: 12px; font-weight: bold;
                        background-color: #2b2b2b;
                    }}
                """)

        def _refresh_text(self):
            t = self._locale.t
            self._title.setText(t("mode_selector_title"))
            self._subtitle.setText(t("mode_selector_subtitle"))
            self._tile_title_single.setText(t("single_actor_tile"))
            self._tile_desc_single.setText(t("single_actor_desc"))
            self._tile_title_dual.setText(t("dual_actor_tile"))
            self._tile_desc_dual.setText(t("dual_actor_desc"))
            self._ok_btn.setText(t("btn_start"))
            self._cancel_btn.setText(t("btn_back"))

    return ModeSelectionDialog


# ── Settings wrapper dialog ────────────────────────────────────────────
def _make_settings_dialog_class():
    """Create a QDialog that wraps a settings widget (Screen 2 or 3)."""
    from PySide6.QtWidgets import QDialog, QVBoxLayout

    class SettingsDialog(QDialog):
        def __init__(self, widget, parent=None):
            super().__init__(parent)
            self.setWindowTitle("FreeMoCap — Settings")
            self.setMinimumSize(720, 520)
            self.setModal(True)
            self.setStyleSheet("QDialog { background-color: #1e1e1e; }")

            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(widget)

            # Connect widget signals to dialog accept/reject
            widget.continue_clicked.connect(self.accept)
            widget.back_clicked.connect(self.reject)

        def reject(self):
            """Back button pressed — go back to mode selection."""
            super().reject()

    return SettingsDialog


# ── Monkey-patch ────────────────────────────────────────────────────────
def _patched_handle_start_new_session(self):
    """Patched: shows mode selector, then settings, then proceeds to cameras."""
    from PySide6.QtWidgets import QDialog

    # Ensure our modules are importable (FreeMoCap may alter sys.path at runtime)
    if ENHANCED_DIR not in sys.path:
        sys.path.insert(0, ENHANCED_DIR)

    try:
        import mocap_help as _mh
        locale = _InlineLocaleManager(_mh.get_lang())
        DialogClass = _make_dialog_class(locale)
        SettingsDialog = _make_settings_dialog_class()

        # Step 1: Mode selection
        dialog = DialogClass(parent=self)
        result = dialog.exec()

        if result != QDialog.DialogCode.Accepted:
            logger.info("User cancelled mode selection")
            return

        logger.info(f"Actor mode selected: {actor_mode_state.mode}")

        # Step 2: отдельное окно настроек больше не показываем — число актёров выбрано в карточке
        actor_mode_state.settings = {"actor_count": getattr(dialog, "actor_count", 2)}
        while False:
            try:
                import importlib.util
                import types
                _screens_dir = os.path.join(ENHANCED_DIR, "gui", "screens")
                _i18n_dir = os.path.join(ENHANCED_DIR, "gui", "i18n")
                _gui_dir = os.path.join(ENHANCED_DIR, "gui")

                # Temporarily inject our gui package into sys.modules so that
                # internal imports like `from gui.i18n.locale_manager import ...`
                # resolve to our code instead of FreeMoCap's gui package.
                _saved_modules = {}
                for _key in list(sys.modules.keys()):
                    if _key == "gui" or _key.startswith("gui."):
                        _saved_modules[_key] = sys.modules.pop(_key)

                # Create our gui package modules and register them
                _gui_pkg = types.ModuleType("gui")
                _gui_pkg.__path__ = [_gui_dir]
                _gui_pkg.__package__ = "gui"
                sys.modules["gui"] = _gui_pkg

                _gui_i18n = types.ModuleType("gui.i18n")
                _gui_i18n.__path__ = [_i18n_dir]
                _gui_i18n.__package__ = "gui.i18n"
                sys.modules["gui.i18n"] = _gui_i18n

                # Load locale_manager properly
                _lm_spec = importlib.util.spec_from_file_location(
                    "gui.i18n.locale_manager",
                    os.path.join(_i18n_dir, "locale_manager.py"),
                )
                _lm_mod = importlib.util.module_from_spec(_lm_spec)
                sys.modules["gui.i18n.locale_manager"] = _lm_mod
                _lm_spec.loader.exec_module(_lm_mod)

                # Load the settings screen module
                if actor_mode_state.mode == "single":
                    _spec = importlib.util.spec_from_file_location(
                        "single_actor_settings",
                        os.path.join(_screens_dir, "single_actor_settings.py"),
                    )
                    _mod = importlib.util.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    settings_widget = _mod.SingleActorSettings(locale=locale)
                else:
                    _spec = importlib.util.spec_from_file_location(
                        "dual_actor_settings",
                        os.path.join(_screens_dir, "dual_actor_settings.py"),
                    )
                    _mod = importlib.util.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    settings_widget = _mod.DualActorSettings(locale=locale)
                logger.info(f"Settings widget created for mode: {actor_mode_state.mode}")
            except Exception as e:
                logger.error(f"Failed to create settings widget: {e}", exc_info=True)
                import traceback
                traceback.print_exc()
                break
            finally:
                # Restore original FreeMoCap gui modules
                for _key in list(sys.modules.keys()):
                    if _key == "gui" or _key.startswith("gui."):
                        if _key in _saved_modules:
                            sys.modules[_key] = _saved_modules[_key]
                        elif _key not in ("gui.screens",):
                            sys.modules.pop(_key, None)

            settings_dialog = SettingsDialog(settings_widget, parent=self)
            settings_result = settings_dialog.exec()
            logger.info(f"Settings dialog result: {settings_result}")

            if settings_result == QDialog.DialogCode.Accepted:
                actor_mode_state.settings = settings_widget.settings
                logger.info(f"Settings confirmed: {actor_mode_state.settings}")
                break
            else:
                logger.info("User went back to mode selection")
                dialog = DialogClass(parent=self)
                result = dialog.exec()
                if result != QDialog.DialogCode.Accepted:
                    logger.info("User cancelled mode selection (on second pass)")
                    return

        # Step 3: панель «Обработка актёров» (вместо прежних экранов 4–5 с выдуманными цифрами).
        # Запись больше не уводит с камер; после обработки FreeMoCap запись сама уходит в панель.
        try:
            if ENHANCED_DIR not in sys.path:
                sys.path.insert(0, ENHANCED_DIR)
            import actor_panel as _ap
            panel = getattr(self, "_enhanced_actor_panel", None)
            if panel is None:
                panel = _ap.ActorPanel(lang=getattr(locale, "language", "ru") or "ru")
                self._enhanced_actor_panel = panel
                self._central_tab_widget.addTab(panel, "Актёры" if (getattr(locale, "language", "ru") or "ru") == "ru" else "Actors")

                def _enhanced_on_processing_finished():
                    try:
                        rec_info = self._active_recording_info_widget.get_active_recording_info()
                        path = str(rec_info.path) if rec_info is not None and hasattr(rec_info, "path") else None
                    except Exception as e:
                        logger.error(f"Enhanced: failed to get recording path: {e}")
                        path = None
                    if not path:
                        return
                    multi = actor_mode_state.mode != "single"
                    n = int(actor_mode_state.settings.get("actor_count", 2)) if multi else 1
                    panel.set_recording(path, autostart=multi, actors=n)
                    if multi:
                        self._central_tab_widget.setCurrentWidget(panel)
                    logger.info(f"Enhanced: recording {path} -> actor panel (autostart={multi}, actors={n})")

                # живой скелет поверх камер: сразу видно, если кого-то не видно
                try:
                    import live_skeleton as _ls
                    _ls.install(lambda: int(actor_mode_state.settings.get("actor_count", 2))
                                if actor_mode_state.mode != "single" else 1)
                except Exception as e:
                    logger.error(f"Enhanced: live skeleton failed: {e}")
                try:
                    self._process_motion_capture_data_panel.processing_finished_signal.connect(
                        _enhanced_on_processing_finished)
                except Exception as e:
                    logger.error(f"Enhanced: failed to connect processing_finished_signal: {e}")
        except Exception as e:
            logger.error(f"Enhanced: actor panel failed: {e}", exc_info=True)

        # Step 5: Proceed to cameras tab
        self._central_tab_widget.set_welcome_tab_enabled(True)
        self._central_tab_widget.set_camera_view_tab_enabled(True)
        self._central_tab_widget.setCurrentIndex(1)
        self._controller_group_box.show()
        self._skellycam_widget.detect_available_cameras()

    except Exception as e:
        logger.error(f"CRITICAL ERROR in patched handler: {e}", exc_info=True)
        import traceback
        tb = traceback.format_exc()
        print(tb)
        try:
            with open(os.path.join(ENHANCED_DIR, "_last_error.txt"), "w") as f:
                f.write(f"ERROR: {e}\n\n{tb}")
        except Exception:
            pass


# ── Launch ──────────────────────────────────────────────────────────────
def sigint_handler(*args):
    QApplication.quit()

def main():
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFont

    from freemocap.gui.qt.main_window.freemocap_main_window import MainWindow, EXIT_CODE_REBOOT
    from freemocap.gui.qt.utilities.get_qt_app import get_qt_app
    from freemocap.system.paths_and_filenames.path_getters import get_freemocap_data_folder_path
    from freemocap.system.user_data.pipedream_pings import PipedreamPings

    # Apply monkey-patch BEFORE app starts (so Actions.__init__ sees it)
    from PySide6.QtGui import QAction as QActionType
    MainWindow.handle_start_new_session_action = _patched_handle_start_new_session
    logger.info("Patched MainWindow class with dual-actor mode selector")

    signal.signal(signal.SIGINT, sigint_handler)
    app = get_qt_app()
    timer = QTimer()
    timer.start(500)

    pipedream_pings = PipedreamPings()

    while True:
        main_window = MainWindow(
            freemocap_data_folder_path=get_freemocap_data_folder_path(),
            pipedream_pings=pipedream_pings,
        )

        # ── Also patch instance + reconnect signal as safety net ──────
        bound = _patched_handle_start_new_session.__get__(main_window, type(main_window))
        main_window.handle_start_new_session_action = bound

        for action in main_window.findChildren(QActionType):
            txt = action.text()
            if "New Recording" in txt or "recording" in txt.lower():
                try:
                    action.triggered.disconnect()
                except (RuntimeError, TypeError):
                    pass
                action.triggered.connect(bound)
                logger.info(f"Reconnected action '{txt}' to patched handler")
                break

        logger.info("FreeMoCap Enhanced ready")

        # ── Patch home screen logo to use custom PNG ──────────────────
        custom_logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "FREEMOCAP-BETA.png")
        if os.path.isfile(custom_logo_path):
            from PySide6.QtWidgets import QLabel
            from PySide6.QtGui import QPixmap
            from PySide6.QtCore import Qt as Qt2, QSize

            class _ResizableLogoLabel(QLabel):
                """QLabel that rescales its pixmap to fit current width, capped at max size."""
                def __init__(self, original_pixmap, parent=None):
                    super().__init__(parent)
                    self._original_pixmap = original_pixmap
                    self.setAlignment(Qt2.AlignmentFlag.AlignCenter)
                    self._max_w = min(original_pixmap.width(), 800)
                    self._max_h = min(original_pixmap.height(), 400)
                    self.setMaximumSize(self._max_w, self._max_h)
                    self._update_pixmap()

                def _update_pixmap(self):
                    top = self.window()
                    pw = top.width() if top else 800
                    pw = max(pw - 80, 200)
                    target_w = min(pw, self._max_w)
                    ratio = self._original_pixmap.height() / self._original_pixmap.width()
                    target_h = int(target_w * ratio)
                    target_h = min(target_h, self._max_h)
                    scaled = self._original_pixmap.scaled(
                        QSize(target_w, target_h),
                        Qt2.AspectRatioMode.KeepAspectRatio,
                        Qt2.TransformationMode.SmoothTransformation,
                    )
                    self.setPixmap(scaled)

                def resizeEvent(self, event):
                    super().resizeEvent(event)
                    self._update_pixmap()

            original_add_logo = main_window._home_widget._add_freemocap_logo

            def _custom_add_freemocap_logo(self):
                # Remove any existing logo widgets
                for i in reversed(range(self._layout.count())):
                    item = self._layout.itemAt(i)
                    w = item.widget()
                    if w is not None and w.__class__.__name__ in ("LogoSvgWidget", "QLabel"):
                        if not isinstance(w, QLabel) or w.pixmap() is not None:
                            w.setParent(None)

                pixmap = QPixmap(custom_logo_path)
                if not pixmap.isNull():
                    logo_label = _ResizableLogoLabel(pixmap)
                else:
                    logo_label = QLabel()

                from PySide6.QtWidgets import QHBoxLayout as _HBL
                _center_row = _HBL()
                _center_row.addStretch(1)
                _center_row.addWidget(logo_label)
                _center_row.addStretch(1)

                self._layout.addStretch(1)
                self._layout.addLayout(_center_row)
                self._layout.addStretch(1)

            main_window._home_widget._add_freemocap_logo = _custom_add_freemocap_logo.__get__(
                main_window._home_widget, type(main_window._home_widget)
            )
            # Re-run to apply immediately
            main_window._home_widget._add_freemocap_logo()
            logger.info("Enhanced: patched home screen logo to custom PNG")
        else:
            logger.warning(f"Enhanced: custom logo not found at {custom_logo_path}")

        main_window.show()

        # ── Patch welcome dialog: replace content with our updates ──────
        from freemocap.gui.qt.widgets.welcome_screen_dialog import WelcomeScreenDialog as _OrigWSD

        _welcome_strings = {
            "en": {
                "title": "FreeMoCap Enhanced " + ENHANCED_VERSION,
                "subtitle": "2–4 actors in one take → clean skeletons, Blender and Unity, a ready cutscene",
                "sections": [
                    ("Capture", [
                        "2–4 actors at once with ordinary cameras (RTMPose, 133 points per person)",
                        "Actors keep their identity: crossing, walking in and out of the room",
                        "Optional chest badges (ArUco 40–43) pin “Actor 1”, “Actor 2”…",
                        "Live skeleton while recording, and a warning when someone is not seen",
                        "Camera sync check and a floor coverage planner",
                    ]),
                    ("Cleanup", [
                        "Constant bone lengths, smooth motion without lag",
                        "Legs and feet: bad ankles rebuilt, feet planted on the floor, no sliding",
                        "Fingers and wrists joined, contacts between actors kept",
                        "One shared floor and scene frame for all actors",
                    ]),
                    ("Props, fights, face", [
                        "Weapons and props tracked by ArUco markers, followed by the hand when hidden",
                        "Hits found automatically: who, whom, with what, where",
                        "Face from a phone (52 ARKit channels), neutral face, lips from the voice",
                        "Take audio recorded or attached afterwards",
                    ]),
                    ("Review and export", [
                        "Take viewer: 3D next to the videos, fix swaps, trim, cut game clips",
                        "Preview on your own character",
                        "Blender: every actor in one file",
                        "Unity: Humanoid animations and one button to build a Timeline cutscene with camera shots",
                    ]),
                    ("Checked", [
                        "CMU Panoptic, 4 cameras, 3 people: 98% found, ~7 cm joint error, 0 identity switches",
                        "About 170 automatic tests",
                    ]),
                ],
                "lang_btn": "RU",
                "help_btn": "How to use",
            },
            "ru": {
                "title": "FreeMoCap Enhanced " + ENHANCED_VERSION,
                "subtitle": "2–4 актёра в одном дубле → чистые скелеты, Blender и Unity, готовая кат-сцена",
                "sections": [
                    ("Съёмка", [
                        "2–4 актёра сразу обычными камерами (RTMPose, 133 точки на человека)",
                        "Актёры не путаются: проходят друг за другом, входят и выходят из комнаты",
                        "По желанию метки на груди (ArUco 40–43) закрепляют «Актёр 1», «Актёр 2»…",
                        "Живой скелет во время записи и предупреждение, если кого-то не видно",
                        "Проверка синхронности камер и план, где на полу актёра видно",
                    ]),
                    ("Чистка", [
                        "Кости одной длины, плавное движение без задержки",
                        "Ноги и стопы: кривые щиколотки достраиваются, стопы стоят на полу и не скользят",
                        "Пальцы и запястья состыкованы, касания между актёрами сохраняются",
                        "Общий пол и общая система координат для всех актёров",
                    ]),
                    ("Предметы, бой, лицо", [
                        "Оружие и предметы по меткам ArUco, если метку не видно — идут за рукой",
                        "Удары находятся сами: кто, кого, чем и куда",
                        "Лицо с телефона (52 канала ARKit), спокойное лицо, губы по голосу",
                        "Звук дубля: записывается вместе или подкладывается потом",
                    ]),
                    ("Просмотр и выгрузка", [
                        "Просмотрщик дубля: 3D рядом с видео, правка путаницы, обрезка, куски для игры",
                        "Примерка на своего героя",
                        "Blender: все актёры в одном файле",
                        "Unity: анимации Humanoid и одна кнопка — кат-сцена на Timeline с планами камеры",
                    ]),
                    ("Проверено", [
                        "CMU Panoptic, 4 камеры, 3 человека: найдено 98%, ошибка суставов ~7 см, 0 путаниц",
                        "Около 170 автоматических тестов",
                    ]),
                ],
                "lang_btn": "EN",
                "help_btn": "Как пользоваться",
            },
        }

        def _patched_open_welcome():
            from PySide6.QtWidgets import QLabel as _QLabel, QScrollArea, QWidget, QVBoxLayout, QHBoxLayout, QPushButton
            from PySide6.QtCore import Qt

            main_window._welcome_screen_dialog = _OrigWSD(
                gui_state=main_window._gui_state,
                kill_thread_event=main_window._kill_thread_event,
                parent=main_window,
            )
            dlg = main_window._welcome_screen_dialog
            dlg.setWindowTitle("Welcome to FreeMoCap Enhanced!")
            dlg.setMinimumSize(650, 500)
            layout = dlg.layout()
            if not layout:
                return

            while layout.count():
                item = layout.takeAt(0)
                w = item.widget()
                if w:
                    w.setParent(None)
                    w.deleteLater()

            import mocap_help as _mh
            current_lang = {"lang": _mh.get_lang()}

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            container = QWidget()
            cl = QVBoxLayout(container)

            title_label = _QLabel()
            title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #1a237e; padding: 8px;")
            cl.addWidget(title_label)

            subtitle_label = _QLabel()
            subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            subtitle_label.setStyleSheet("font-size: 13px; color: #555; padding-bottom: 10px;")
            cl.addWidget(subtitle_label)

            n_sec = len(_welcome_strings["en"]["sections"])
            sec_widgets = []          # [(заголовок, [строки])] — тексты ставит _refresh
            for k in range(n_sec):
                h = _QLabel()
                h.setStyleSheet("font-size: 14px; color: #1565c0; padding-top: 10px;")
                cl.addWidget(h)
                rows = []
                for _ in range(max(len(_welcome_strings[lg]["sections"][k][1]) for lg in _welcome_strings)):
                    lbl = _QLabel()
                    lbl.setWordWrap(True)
                    lbl.setStyleSheet("font-size: 12px; color: #333; padding: 1px 0 1px 8px;")
                    cl.addWidget(lbl)
                    rows.append(lbl)
                sec_widgets.append((h, rows))

            cl.addStretch(1)
            scroll.setWidget(container)
            layout.addWidget(scroll)

            def _refresh():
                s = _welcome_strings[current_lang["lang"]]
                title_label.setText(s["title"])
                subtitle_label.setText(s["subtitle"])
                for (h, rows), (head, items) in zip(sec_widgets, s["sections"]):
                    h.setText(f"<b>{head}</b>")
                    for k, lbl in enumerate(rows):
                        lbl.setText("•  " + items[k] if k < len(items) else "")
                        lbl.setVisible(k < len(items))
                lang_btn.setText(s["lang_btn"])
                help_btn.setText(s["help_btn"])

            def _toggle_lang():
                current_lang["lang"] = "ru" if current_lang["lang"] == "en" else "en"
                _mh.set_lang(current_lang["lang"])
                _refresh()

            lang_btn = QPushButton()
            lang_btn.setFixedWidth(50)
            lang_btn.setStyleSheet("font-size: 13px; font-weight: bold; padding: 4px 8px; background-color: #e3f2fd; border: 1px solid #1565c0; border-radius: 4px;")
            lang_btn.clicked.connect(_toggle_lang)

            help_btn = QPushButton()
            help_btn.setStyleSheet("font-size: 13px; font-weight: bold; padding: 6px 16px; color: white; "
                                   "background-color: #1565c0; border: none; border-radius: 4px;")

            def _open_help():
                def _sync(code):            # язык сменили в инструкции — приветствие следом
                    current_lang["lang"] = code
                    _refresh()
                _mh.show_help(dlg, current_lang["lang"], on_lang=_sync)
            help_btn.clicked.connect(_open_help)

            btn_bar = QHBoxLayout()
            btn_bar.addWidget(help_btn)
            btn_bar.addStretch(1)
            btn_bar.addWidget(lang_btn)
            layout.addLayout(btn_bar)

            _refresh()
            dlg.exec()

        # ── Patch window title to show Enhanced version ────────────────
        main_window.setWindowTitle(f"FreeMoCap Enhanced {ENHANCED_VERSION}  \U0001f480 \U00002728")

        # 1. Original FreeMoCap welcome dialog (force show)
        main_window._gui_state.show_welcome_screen = True
        main_window.open_welcome_screen_dialog()
        main_window._gui_state.show_welcome_screen = False

        # 2. Our enhanced welcome dialog
        _patched_open_welcome()

        # 3. Release notes + OpenCV conflict (welcome suppressed)
        main_window._gui_state.show_welcome_screen = False
        from freemocap.gui.qt.freemocap_main import handle_pop_ups
        handle_pop_ups(main_window)

        timer.timeout.connect(main_window.update)
        error_code = app.exec()
        main_window.close()

        if error_code != EXIT_CODE_REBOOT:
            break

        logger.info("Rebooting...")

    for p in multiprocessing.active_children():
        p.terminate()
    sys.exit()


if __name__ == "__main__":
    main()
