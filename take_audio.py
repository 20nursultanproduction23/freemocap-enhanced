"""
Звук с дублем: голос пишется вместе с движением, чтобы потом подогнать рот.

FreeMoCap сам микрофон не пишет. Поэтому:
  * запись: кнопка в панели пишет микрофон (ffmpeg, DirectShow) в ~/freemocap_data/audio/<время>.wav,
    пока идёт съёмка во FreeMoCap;
  * источник звука для дубля (по порядку): файл звука в папке записи (диктофон телефона, *.wav/*.m4a/*.mp3),
    файл из ~/freemocap_data/audio, который шёл во время съёмки, звук внутри самих видео;
  * выравнивание: ХЛОПОК в ладоши в начале дубля. В звуке — резкий щелчок, в движении — момент, когда ладони
    актёра сходятся на скорости. Совпадение двух моментов и есть сдвиг. Без хлопка — по часам компьютера
    (точность ~0.1 с) или ноль, если звук из самих видео.
Результат: multi_actor/unity/take_audio.wav, начинается ровно с первого кадра мокапа, той же длины.
"""
import datetime
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import wave

import numpy as np

POOL = os.path.join(os.path.expanduser("~"), "freemocap_data", "audio")
SR = 48000
EXT = (".wav", ".m4a", ".mp3", ".aac", ".flac", ".ogg")


def ffmpeg():
    return shutil.which("ffmpeg") or "ffmpeg"


def list_mics():
    """[(имя для людей, имя для ffmpeg)] — ffmpeg на Windows не понимает русские имена, берём «запасное» имя"""
    r = subprocess.run([ffmpeg(), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    mics, last = [], None
    for line in r.stderr.splitlines():
        m = re.search(r'"(.+)" \(audio\)', line)
        if m:
            last = m.group(1)
            mics.append([last, last])
            continue
        m = re.search(r'Alternative name "(.+)"', line)
        if m and last is not None and mics and mics[-1][0] == last:
            mics[-1][1] = m.group(1)
            last = None
    return [tuple(x) for x in mics]


def record_cmd(mic, out=None):
    if isinstance(mic, (tuple, list)):
        mic = mic[1]
    """команда записи (запускается панелью как QProcess; остановка — 'q' в stdin)"""
    os.makedirs(POOL, exist_ok=True)
    out = out or os.path.join(POOL, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".wav")
    return [ffmpeg(), "-hide_banner", "-y", "-f", "dshow", "-i", f"audio={mic}", "-ac", "1", "-ar", str(SR), out], out


def read_audio(path):
    """-> моно float32, SR"""
    r = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True)
    return np.frombuffer(r.stdout, np.float32).copy()


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def has_audio_stream(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", video],
                       capture_output=True, text=True)
    return bool(r.stdout.strip())


def _start_time_from_name(path):
    m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})", os.path.basename(path))
    if m:
        return datetime.datetime.strptime(m.group(1) + " " + m.group(2), "%Y-%m-%d %H-%M-%S").timestamp()
    return None


def find_source(rec, n_frames, fps):
    """-> (путь, способ, примерная задержка начала звука относительно кадра 0 в секундах или None)"""
    for d in (rec, os.path.join(rec, "audio")):
        for p in sorted(glob.glob(os.path.join(d, "*"))):
            if p.lower().endswith(EXT) and os.path.isfile(p):
                return p, "файл в папке записи", None
    vids = sorted(glob.glob(os.path.join(rec, "synchronized_videos", "*.mp4")))
    if vids:
        # видео кончилось в момент изменения файла; начало = конец - длина
        v_end = os.path.getmtime(vids[0])
        v_start = v_end - n_frames / fps
        best = None
        for p in glob.glob(os.path.join(POOL, "*.wav")):
            a0 = _start_time_from_name(p)
            if a0 is None:
                continue
            a1 = os.path.getmtime(p)
            ov = min(a1, v_end) - max(a0, v_start)
            if ov > 0.5 * (v_end - v_start) and (best is None or ov > best[0]):
                best = (ov, p, a0 - v_start)
        if best:
            return best[1], "микрофон панели", best[2]
        for v in vids:
            if has_audio_stream(v):
                return v, "звук из видео", 0.0
    return None, None, None


def clap_audio(x, search_s=30.0):
    """времена резких щелчков (с) в первых search_s секундах, по убыванию силы"""
    n = int(SR * 0.005)
    x = x[: int(SR * search_s)]
    if len(x) < n * 10:
        return []
    env = np.sqrt(np.convolve(x ** 2, np.ones(n) / n, mode="same"))[::n]
    base = np.median(env) + 1e-6
    rise = env[2:] - env[:-2]
    cand = []
    for i in np.argsort(-rise)[:40]:
        if env[i + 2] > 12 * base and rise[i] > 6 * base and all(abs(i - j) > 40 for j, _ in cand):
            cand.append((i, rise[i]))
    return [(i + 1) * n / SR for i, _ in cand[:5]]


def clap_motion(multi, fps, search_s=30.0):
    """кадры (дробные), где ладони актёра сошлись на скорости, по актёрам"""
    out = []
    hands = []
    tp = os.path.join(multi, "tracks.npz")
    if os.path.isfile(tp):
        # по сырым следам ДО обрезки: хлопок обычно как раз в отрезанном начале
        sk = np.load(tp)["skeleton"]
        for a in range(sk.shape[0]):
            with np.errstate(all="ignore"):
                hands.append((np.nanmean(sk[a][:, [91, 100]], 1), np.nanmean(sk[a][:, [112, 121]], 1)))
    else:
        for d in sorted(glob.glob(os.path.join(multi, "actor_*"))):
            od = os.path.join(d, "output_data")
            try:
                lh = np.load(os.path.join(od, "mediapipe_left_hand_3d_xyz.npy"))
                rh = np.load(os.path.join(od, "mediapipe_right_hand_3d_xyz.npy"))
            except FileNotFoundError:
                continue
            hands.append((lh[:, [0, 9]].mean(1), rh[:, [0, 9]].mean(1)))
    for pl_all, pr_all in hands:
        lim = min(len(pl_all), int(search_s * fps))
        pl, pr = pl_all[:lim], pr_all[:lim]
        dist = np.linalg.norm(pl - pr, axis=1)
        speed = -np.gradient(dist) * fps                         # мм/с сближения
        k = max(2, int(0.15 * fps))
        for f in range(k, lim - 1):
            if not np.isfinite(dist[f]) or dist[f] > 90:
                continue
            w = dist[max(0, f - k):f + k + 1]
            if np.nanmin(w) < dist[f]:
                continue
            if np.nanmax(speed[f - k:f]) > 900 and np.nanmax(dist[f - k:f]) > dist[f] + 120:
                out.append(float(f))
                break
    return out


def attach(rec, out_wav=None):
    multi = os.path.join(rec, "multi_actor")
    with open(os.path.join(multi, "report.json"), encoding="utf-8") as fh:
        rep = json.load(fh)
    fps, nf = float(rep["fps"]), int(rep["frames"])
    src, how, lag = find_source(rec, nf, fps)
    if not src:
        return {"ok": False, "why": "звука нет: ни файла в папке, ни записи микрофона, ни звука в видео"}
    x = read_audio(src)
    claps_a = clap_audio(x)
    claps_v = clap_motion(multi, fps)
    method = how
    offset = lag if lag is not None else 0.0      # звук начался на offset секунд позже кадра 0
    if claps_a and claps_v:
        tv = claps_v[0] / fps
        # из щелчков звука берём тот, что ближе к ожиданию (по часам), иначе — самый ранний сильный
        pick = min(claps_a, key=lambda t: abs((tv - t) - offset)) if lag is not None else min(claps_a)
        offset = tv - pick
        method += " + хлопок"
    elif how == "файл в папке записи":
        method += " (без хлопка — начало звука = начало видео)"
    t0 = (rep.get("trim") or [0])[0]                # обрезка: первый кадр результата = кадр t0 записи
    start = int(round((t0 / fps - offset) * SR))   # отсчёт звука, соответствующий первому кадру результата
    length = int(round(nf / fps * SR))
    y = np.zeros(length, np.float32)
    s0, d0 = max(0, start), max(0, -start)
    n = max(0, min(len(x) - s0, length - d0))
    if n:
        y[d0:d0 + n] = x[s0:s0 + n]
    out_wav = out_wav or os.path.join(multi, "unity", "take_audio.wav")
    os.makedirs(os.path.dirname(out_wav), exist_ok=True)
    write_wav(out_wav, y)
    info = {"ok": True, "source": os.path.basename(src), "method": method, "offset_s": round(float(offset), 3),
            "out": out_wav}
    rep["audio"] = info
    with open(os.path.join(multi, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    return info


if __name__ == "__main__":
    if sys.argv[1:2] == ["--mics"]:
        print("\n".join(m[0] for m in list_mics()))
    else:
        print(json.dumps(attach(os.path.abspath(sys.argv[1])), ensure_ascii=False))
