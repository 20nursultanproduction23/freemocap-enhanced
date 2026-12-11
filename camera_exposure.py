"""Тёмная камера в FreeMoCap: своя выдержка по умолчанию (-6) у многих вебкамер даёт почти чёрный кадр.

FreeMoCap (skellycam) при подключении ставит камере ручную выдержку из настроек. Дешёвые вебкамеры и камеры
ноутбуков в обычной комнате при -6 дают кадр яркостью ~5 из 255 — скелет ищется хуже или не ищется вовсе.

install() подменяет skellycam apply_configuration: после обычной настройки при ПЕРВОМ подключении камеры
смотрим яркость кадра; если кадр почти чёрный — включаем автоматическую выдержку. Если человек потом сам
меняет выдержку в настройках камеры — его выбор не трогаем.

Камеры skellycam работают в отдельных процессах, а на Windows дочерний процесс заново выполняет главный файл
программы — поэтому install() вызывается в самом верху run_freemocap_enhanced.py, вне main().
"""
import logging

logger = logging.getLogger(__name__)

DARK_MEAN = 35          # средняя яркость кадра (0..255), ниже которой кадр считается «чёрным»
WARM_FRAMES = 8         # кадров на то, чтобы камера применила новую выдержку
AUTO_DSHOW = 0.75       # DirectShow: 0.75 — автоматическая выдержка, 0.25 — ручная

_checked = set()


def _mean_brightness(cap, n=WARM_FRAMES):
    img = None
    for _ in range(n):
        ok, frame = cap.read()
        if ok and frame is not None:
            img = frame
    return None if img is None else float(img.mean())


def fix_dark(cap, camera_id):
    """Если кадр почти чёрный — включить автоматическую выдержку. Возвращает (было, стало) или None."""
    import cv2
    before = _mean_brightness(cap)
    if before is None or before >= DARK_MEAN:
        return None
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_DSHOW)
    after = _mean_brightness(cap, WARM_FRAMES * 2)
    logger.warning(f"Камера {camera_id}: кадр почти чёрный при выдержке из настроек (яркость {before:.0f}) — "
                   f"включена автоматическая выдержка (яркость {after if after is None else round(after)})")
    return before, after


def _patch(ac, ict):
    if getattr(ac.apply_configuration, "_enhanced", False):
        return
    orig = ac.apply_configuration

    def apply_configuration(cap, config):
        orig(cap, config)
        cid = str(getattr(config, "camera_id", "?"))
        if cid in _checked:
            return
        _checked.add(cid)
        try:
            if cap.isOpened():
                fix_dark(cap, cid)
        except Exception as e:      # проверка яркости никогда не должна ломать подключение камеры
            logger.debug(f"Камера {cid}: проверка яркости не удалась: {e}")

    apply_configuration._enhanced = True
    ac.apply_configuration = apply_configuration
    ict.apply_configuration = apply_configuration


_TARGET = "skellycam.opencv.camera.internal_camera_thread"


class _Finder:
    """Ждёт, пока FreeMoCap САМ загрузит модуль камеры, и правит его сразу после загрузки.
    Сами skellycam не импортируем: если загрузить его раньше freemocap, freemocap падает при запуске
    (круговой импорт логгера)."""

    def find_spec(self, name, path=None, target=None):
        if name != _TARGET:
            return None
        import importlib.machinery
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            try:
                import skellycam.opencv.config.apply_config as ac
                _patch(ac, module)
            except Exception as e:
                logger.debug(f"camera_exposure: не удалось подключить проверку яркости: {e}")

        loader.exec_module = exec_module
        return spec


def install():
    """Подключить проверку тёмного кадра. Ничего не импортирует сразу — только ставит ловушку на загрузку."""
    import sys
    if _TARGET in sys.modules:                # модуль камеры уже загружен — правим сразу
        import skellycam.opencv.config.apply_config as ac
        _patch(ac, sys.modules[_TARGET])
        return True
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    return True
