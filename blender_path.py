"""Где Blender: переменная BLENDER → выбранный в программе путь (enhanced_prefs.json) → поиск FreeMoCap → Steam → PATH.

Нужен для «Собрать в Blender», «Выгрузить для Unity» и примерки на героя.
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
PREFS = os.path.join(HERE, "enhanced_prefs.json")
STEAM = [r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
         r"C:\Program Files\Steam\steamapps\common\Blender\blender.exe"]


def _prefs():
    try:
        with open(PREFS, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def find():
    """путь к blender.exe или None"""
    for p in (os.environ.get("BLENDER"), _prefs().get("blender")):
        if p and os.path.isfile(p):
            return p
    try:
        from freemocap.core_processes.export_data.blender_stuff.get_best_guess_of_blender_path import \
            get_best_guess_of_blender_path
        p = get_best_guess_of_blender_path()
        if p and os.path.isfile(str(p)):
            return str(p)
    except Exception:
        pass
    for p in STEAM:
        if os.path.isfile(p):
            return p
    return shutil.which("blender")


def remember(path):
    d = _prefs()
    d["blender"] = path
    with open(PREFS, "w", encoding="utf-8") as fh:
        json.dump(d, fh, ensure_ascii=False, indent=1)


def ask(parent, lang="ru"):
    """Blender не найден — попросить показать blender.exe. Возвращает путь или None."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    ru = lang == "ru"
    QMessageBox.information(
        parent, "Blender",
        "Для этого нужен Blender (бесплатный, blender.org), а он не найден.\n"
        "Если он установлен — покажите файл blender.exe, программа его запомнит."
        if ru else
        "This needs Blender (free, blender.org), and it was not found.\n"
        "If it is installed, point to blender.exe; the app will remember it.")
    p, _ = QFileDialog.getOpenFileName(parent, "blender.exe", r"C:\Program Files",
                                       "blender.exe (blender.exe);;*.exe")
    if p and os.path.isfile(p):
        remember(p)
        return p
    return None
