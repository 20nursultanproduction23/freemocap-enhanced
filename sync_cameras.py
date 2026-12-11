"""
Точная синхронизация камер (доли кадра).

Веб-камеры не снимают строго одновременно: кадр №k у одной камеры может быть снят на 5–30 мс раньше, чем у
другой. При быстром движении (рука ~3 м/с) это 1.5–10 см ошибки в 3D. Здесь мы узнаём, на сколько каждая
камера «опаздывает», и пересчитываем её 2D-точки на общий момент времени — до сборки 3D.

Два источника:
  1. Время кадров, которое пишет FreeMoCap (synchronized_videos/timestamps/Camera_XXX_synchronized_binary.npy,
     наносекунды). Даёт сдвиг каждого кадра, но это время, когда кадр пришёл в компьютер, а не когда снят.
  2. Вспышка (фонарик телефона, хлопок светом) в начале дубля. Видна всем камерам в один и тот же миг — по ней
     узнаём настоящий сдвиг каждой камеры, включая задержку USB. Доля кадра — по тому, насколько ярким
     получился «полувспыхнувший» кадр.

Итог — sample[c, f]: в какой (дробный) кадр камеры c попадает общий момент f. 0 = сдвига нет.
"""
import glob
import os
import re

import numpy as np


def load_timestamps(rec, videos):
    """(C, F) время кадров в секундах или None."""
    tdir = os.path.join(rec, "synchronized_videos", "timestamps")
    if not os.path.isdir(tdir):
        return None
    out = []
    for v in videos:
        m = re.search(r"(Camera_\d+)", os.path.basename(v))
        if not m:
            return None
        f = glob.glob(os.path.join(tdir, m.group(1) + "*_binary.npy"))
        if not f:
            return None
        out.append(np.load(f[0]).astype(np.float64) / 1e9)
    n = min(len(t) for t in out)
    return np.stack([t[:n] for t in out])


def brightness(video, max_s=20.0, step=1):
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT), max_s * fps))
    b = np.zeros(n)
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            b = b[:i]
            break
        small = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA)
        b[i] = small.mean()
    cap.release()
    return b, fps


def flash_onset(b, min_jump=25.0):
    """Дробный кадр начала вспышки или None. Вспышка — самый большой скачок яркости, выше фона в разы."""
    if len(b) < 6:
        return None
    d = np.diff(b)
    k = int(np.argmax(d))
    noise = np.median(np.abs(d - np.median(d))) * 1.4826 + 1e-6
    if d[k] < max(min_jump, 8 * noise):
        return None
    before = np.median(b[max(0, k - 5):k + 1])
    after = b[k + 1:k + 4].max()
    if after - before < min_jump:
        return None
    # первый кадр, где свет уже есть (он может быть засвечен лишь частично)
    i = k + 1
    while i - 1 > max(0, k - 2) and b[i - 1] > before + 0.04 * (after - before):
        i -= 1
    frac = float(np.clip((b[i] - before) / (after - before), 0, 1))
    # вспышка началась внутри выдержки кадра i: чем больше он засвечен, тем раньше она началась
    return i + 0.5 - frac


def find_flash(videos, max_s=20.0):
    """Дробные кадры вспышки по камерам (C,) или None, если хоть одна камера её не увидела."""
    on = []
    for v in videos:
        b, _ = brightness(v, max_s)
        o = flash_onset(b)
        if o is None:
            return None
        on.append(o)
    on = np.array(on)
    if np.ptp(on) > 15:  # вспышки разнесены больше чем на полсекунды — это не одна вспышка
        return None
    return on


def sample_positions(n_frames, n_cams, timestamps=None, flash=None, fps=30.0):
    """sample[c, f] — дробный кадр камеры c для общего момента f, плюс отчёт."""
    sample = np.tile(np.arange(n_frames, dtype=float), (n_cams, 1))
    info = {"source": [], "offset_ms": [0.0] * n_cams}
    if timestamps is not None:
        T = timestamps[:, :n_frames]
        nf = T.shape[1]
        ref = np.median(T, axis=0)                   # общий момент кадра f
        period = np.median(np.diff(ref)) if nf > 1 else 1.0 / fps
        lag = (ref[None, :] - T) / period            # на сколько кадров камера отстаёт
        if flash is not None:
            lag -= lag.mean(1, keepdims=True)        # постоянную часть берём со вспышки
        sample[:, :nf] += lag
        info["source"].append("время кадров")
        # «+» = камера снимает позже общего момента
        info["offset_ms"] = [round(float(-np.mean(lag[c]) * period * 1000), 1) for c in range(n_cams)]
        info["jitter_ms"] = [round(float(np.std(lag[c]) * period * 1000), 1) for c in range(n_cams)]
    if flash is not None:
        const = flash - np.median(flash)             # камера увидела вспышку позже -> её кадры сняты раньше
        sample += const[:, None]
        info["source"].append("вспышка")
        info["flash_frame"] = [round(float(x), 2) for x in flash]
        info["offset_ms"] = [round(float(info["offset_ms"][c] - const[c] * 1000 / fps), 1) for c in range(n_cams)]
    return sample, info


def _centers(k):
    """(n,133,3) -> (n,2) центр тела по уверенным точкам 0..16."""
    if len(k) == 0:
        return np.zeros((0, 2))
    body = k[:, :17]
    w = (body[..., 2] > 0.3).astype(float) + 1e-6
    return (body[..., :2] * w[..., None]).sum(1) / w.sum(1)[:, None]


def resample_dets(dets, sample, max_jump_px=120.0):
    """dets[c][f] = (bboxes, kpts(n,133,3)) -> те же детекции, пересчитанные в дробный кадр sample[c, f].
    Человека в соседнем кадре ищем по ближайшему центру тела; не нашли — оставляем как есть."""
    C = len(dets)
    out = [[None] * len(dets[c]) for c in range(C)]
    for c in range(C):
        F = len(dets[c])
        for f in range(F):
            s = sample[c, f] if f < sample.shape[1] else f
            a = int(np.clip(np.floor(s), 0, F - 1))
            b = min(a + 1, F - 1)
            w = float(np.clip(s - a, 0, 1))
            if abs(s - f) < 1e-3:
                out[c][f] = dets[c][f]
                continue
            ba, ka = dets[c][a]
            bb, kb = dets[c][b]
            if w < 1e-3 or len(kb) == 0 or a == b:
                out[c][f] = dets[c][a]
                continue
            if w > 1 - 1e-3 or len(ka) == 0:
                out[c][f] = dets[c][b]
                continue
            ca, cb = _centers(ka), _centers(kb)
            kn = ka.copy()
            bn = np.asarray(ba, float).copy()
            for i in range(len(ka)):
                d = np.linalg.norm(cb - ca[i], axis=1)
                j = int(np.argmin(d))
                if d[j] > max_jump_px:
                    continue
                kn[i, :, :2] = (1 - w) * ka[i, :, :2] + w * kb[j, :, :2]
                kn[i, :, 2] = np.minimum(ka[i, :, 2], kb[j, :, 2])
                if bn.ndim == 2 and len(bb) > j:
                    bn[i, :4] = (1 - w) * bn[i, :4] + w * np.asarray(bb[j], float)[:4]
            out[c][f] = (bn, kn)
    return out
