"""
Лицо с телефона на голове (программа записи лица, формат сессии — ниже) -> на актёра дубля.

face_capture пишет сессию: blendshapes.csv (52 выражения ARKit на кадр + perf_ns — время кадра по часам компьютера)
и meta.json (номер актёра). FreeMoCap пишет время своих кадров по тем же часам (synchronized_videos/timestamps),
поэтому лицо ложится на кадры дубля без хлопка — по времени. Если камеры дубля пересинхронизированы
(sync_sample.npy) или дубль обрезан — это учитывается.

Где ищутся сессии: папка записи/face, потом папки из переменной FACE_CAPTURE_RECORDINGS (через ;),
а если её нет — face_capture/output/recordings рядом с папкой мода.
Результат: actor_i/output_data/face_blendshapes.npy (F,52) 0..1, NaN — лица не было; имена — FACE_NAMES.
"""
import csv
import glob
import json
import os

import numpy as np

FACE_ROOTS = [p for p in os.environ.get("FACE_CAPTURE_RECORDINGS", "").split(";") if p]


def _face_roots():
    """Папки записей программы лица: переменная FACE_CAPTURE_RECORDINGS; папка, которую программа лица
    сама записала в ~/.face_capture/recordings_dir.txt при запуске (где бы она ни лежала); соседние папки
    face_capture / face-capture рядом с модом."""
    roots = list(FACE_ROOTS)
    try:
        with open(os.path.join(os.path.expanduser("~"), ".face_capture", "recordings_dir.txt"), encoding="utf-8") as fh:
            roots.append(fh.read().strip())
    except OSError:
        pass
    up = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        for d in sorted(os.listdir(up)):
            if "face" in d.lower() and "capture" in d.lower():
                roots.append(os.path.join(up, d, "output", "recordings"))
    except OSError:
        pass
    out = []
    for r in roots:
        if r and os.path.isdir(r) and os.path.normcase(os.path.abspath(r)) not in [os.path.normcase(os.path.abspath(x)) for x in out]:
            out.append(r)
    return out
FACE_NAMES = [
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft",
    "eyeWideLeft", "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
    "eyeSquintRight", "eyeWideRight", "jawForward", "jawLeft", "jawRight", "jawOpen", "mouthClose", "mouthFunnel",
    "mouthPucker", "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "browDownLeft",
    "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft",
    "cheekSquintRight", "noseSneerLeft", "noseSneerRight", "tongueOut"]
MAX_GAP_S = 0.3          # дольше лица не было — значит не было (не дорисовываем)
CALM_S = 2.0             # спокойное лицо в начале записи: столько секунд актёр не двигает лицом
CALM_SEARCH_S = 15.0
RANGE_MAX_GAIN = 4.0     # во сколько раз самое большее усиливается слабое выражение     # где его искать — в первых секундах записи


def load_session(d):
    """-> dict(actor, ns (N,), found (N,) bool, values (N,52)) или None, если это не сессия для дубля"""
    p = os.path.join(d, "blendshapes.csv")
    mp = os.path.join(d, "meta.json")
    if not os.path.isfile(p):
        return None
    meta = json.load(open(mp, encoding="utf-8")) if os.path.isfile(mp) else {}
    with open(p, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 3 or "perf_ns" not in rows[0]:
        return None                          # старая сессия без времени кадров — к дублю не привязать
    head = rows[0]
    ip, ifound = head.index("perf_ns"), head.index("face_found")
    cols = [head.index(n) if n in head else -1 for n in FACE_NAMES]
    ns, found, vals = [], [], []
    for r in rows[1:]:
        try:
            ns.append(int(r[ip]))
            found.append(r[ifound] == "1")
            vals.append([float(r[c]) if c >= 0 and r[c] != "" else 0.0 for c in cols])
        except (ValueError, IndexError):
            continue
    s = {"dir": d, "actor": int(meta.get("actor", 1)) - 1, "ns": np.array(ns, np.int64),
         "found": np.array(found), "values": np.array(vals, np.float32), "neutral": None}
    if not meta.get("calibrated"):
        s["neutral"] = find_neutral(s)
        if s["neutral"] is not None:
            s["values"] = subtract_neutral(s["values"], s["neutral"])
    s["gain"] = None
    if meta.get("auto_range", True):
        s["values"], s["gain"] = auto_range(s["values"], s["found"])
    return s


def auto_range(v, ok):
    """MediaPipe занижает выражения (особенно с очками, бородой, при слабом свете): моргание доходит до 0.3,
    рот до 0.15. Самое сильное выражение актёра в записи делаем полным: усиление по каждому выражению
    (не больше RANGE_MAX_GAIN), моргание — от уровня открытого глаза до пика. Взгляд не трогаем — это углы."""
    v = np.array(v, np.float32)
    gain = {}
    if ok.sum() < 30:
        return v, gain
    for k, n in enumerate(FACE_NAMES):
        if n.startswith("eyeLook") or n == "tongueOut":
            continue
        x = v[ok, k]
        hi = float(np.percentile(x, 99.5))
        if n.startswith("eyeBlink"):
            lo = float(np.median(x))                  # глаз открыт большую часть времени
            if hi - lo < 0.04:
                continue
            g = min(2 * RANGE_MAX_GAIN, 1.0 / (0.8 * (hi - lo)))     # от открытого глаза до закрытого
            v[:, k] = np.clip((v[:, k] - lo) * g, 0, 1)
            gain[n] = round(g, 2)
            continue
        if hi < 0.04:                                 # выражения в записи нет — шум не усиливаем
            continue
        g = min(RANGE_MAX_GAIN, max(1.0, 0.8 / hi))
        if g > 1.01:
            v[:, k] = np.clip(v[:, k] * g, 0, 1)
            gain[n] = round(g, 2)
    return v, gain


def find_neutral(s):
    """спокойное лицо: в первых CALM_SEARCH_S секундах окно CALM_S с наименьшим движением -> (52,) или None"""
    ns, ok, v = s["ns"], s["found"], s["values"]
    if len(ns) < 10:
        return None
    t = (ns - ns[0]) / 1e9
    dt = np.median(np.diff(t)) if len(t) > 1 else 1 / 30
    w = max(3, int(round(CALM_S / max(dt, 1e-3))))
    lim = int(np.searchsorted(t, CALM_SEARCH_S))
    if lim < w:
        return None
    motion = np.r_[0, np.abs(np.diff(v, axis=0)).sum(1)]
    best, bi = None, -1
    for i in range(0, lim - w + 1):
        if not ok[i:i + w].all():
            continue
        m = motion[i + 1:i + w].mean() + 0.5 * v[i:i + w].sum(1).mean() / 52   # тихо и без сильной гримасы
        if best is None or m < best:
            best, bi = m, i
    if bi < 0:
        return None
    return np.median(v[bi:bi + w], axis=0)


def subtract_neutral(v, n):
    """спокойное лицо -> ноль, полное выражение остаётся полным"""
    n = np.clip(n, 0, 0.8)
    return np.clip((v - n) / (1 - n), 0, 1).astype(np.float32)


def find_sessions(rec):
    roots = [os.path.join(rec, "face")] + _face_roots()
    out = []
    for r in roots:
        for d in sorted(glob.glob(os.path.join(r, "*"))):
            if os.path.isdir(d):
                s = load_session(d)
                if s is not None and len(s["ns"]):
                    out.append(s)
    return out


def take_frame_ns(rec, multi, n_frames):
    """время (perf_ns) каждого кадра результата дубля или None"""
    ts = sorted(glob.glob(os.path.join(rec, "synchronized_videos", "timestamps", "*_synchronized_binary.npy")))
    if not ts:
        return None
    t = np.load(ts[0]).astype(np.float64)
    src = np.arange(len(t), dtype=np.float64)
    ss = os.path.join(multi, "sync_sample.npy")
    if os.path.isfile(ss):
        src = np.load(ss)[0].astype(np.float64)
    rp = os.path.join(multi, "report.json")
    t0 = 0
    if os.path.isfile(rp):
        t0 = (json.load(open(rp, encoding="utf-8")).get("trim") or [0])[0]
    idx = src[t0:t0 + n_frames]
    return np.interp(idx, np.arange(len(t)), t)


def resample(sess, frame_ns):
    """значения сессии на кадрах дубля (F,52); NaN — лица в этот момент нет"""
    ns, ok = sess["ns"].astype(np.float64), sess["found"]
    F = len(frame_ns)
    out = np.full((F, len(FACE_NAMES)), np.nan, np.float32)
    if ok.sum() < 2:
        return out
    t, v = ns[ok], sess["values"][ok]
    j = np.searchsorted(t, frame_ns)
    inside = (j > 0) & (j < len(t))
    jj = np.clip(j, 1, len(t) - 1)
    gap = t[jj] - t[jj - 1]
    inside &= gap <= MAX_GAP_S * 1e9
    w = np.clip((frame_ns - t[jj - 1]) / np.maximum(gap, 1), 0, 1)[:, None]
    val = v[jj - 1] * (1 - w) + v[jj] * w
    out[inside] = val[inside]
    return out


def attach(rec, multi=None, n_actors=None):
    """лицо на актёров дубля. -> список {actor, session, coverage}"""
    multi = multi or os.path.join(rec, "multi_actor")
    rp = os.path.join(multi, "report.json")
    rep = json.load(open(rp, encoding="utf-8")) if os.path.isfile(rp) else {}
    F = int(rep.get("frames") or 0)
    na = n_actors if n_actors is not None else len(rep.get("actors", []))
    info = []
    for i in range(na):
        p = os.path.join(multi, f"actor_{i}", "output_data", "face_blendshapes.npy")
        if os.path.isfile(p):
            os.remove(p)
    fns = take_frame_ns(rec, multi, F) if F else None
    if fns is None:
        return info
    best = {}
    for s in find_sessions(rec):
        if not (0 <= s["actor"] < na):
            continue
        vals = resample(s, fns)
        cov = float(np.isfinite(vals[:, 0]).mean())
        if cov > 0.3 and cov > best.get(s["actor"], (0,))[0]:
            best[s["actor"]] = (cov, s, vals)
    for a, (cov, s, vals) in sorted(best.items()):
        od = os.path.join(multi, f"actor_{a}", "output_data")
        os.makedirs(od, exist_ok=True)
        np.save(os.path.join(od, "face_blendshapes.npy"), vals)
        x = {"actor": a, "session": s["dir"], "coverage_pct": round(100 * cov, 1)}
        if s.get("neutral") is not None:     # что было у актёра на спокойном лице (вычтено)
            top = np.argsort(-s["neutral"])[:3]
            x["neutral"] = {FACE_NAMES[k]: round(float(s["neutral"][k]), 2) for k in top if s["neutral"][k] > 0.05}
        if s.get("gain"):
            x["gain"] = dict(sorted(s["gain"].items(), key=lambda kv: -kv[1])[:6])
        info.append(x)
    return info


def voice_mouth(y, sr, fps, F):
    """рот по голосу: (F,52) — челюсть по громкости, растянутые губы на шипящих, сомкнутые на паузах"""
    out = np.zeros((F, len(FACE_NAMES)), np.float32)
    hop = sr / fps
    rms, zcr = np.zeros(F), np.zeros(F)
    for i in range(F):
        a, b = int(i * hop), int((i + 1) * hop)
        seg = y[a:b]
        if len(seg) < 4:
            continue
        rms[i] = np.sqrt(np.mean(seg ** 2))
        zcr[i] = np.mean(np.abs(np.diff(np.sign(seg)))) / 2
    if rms.max() <= 0:
        return out, np.zeros(F, bool)
    floor = np.percentile(rms, 20)
    loud = rms > max(2.5 * floor, 1e-3)
    if not loud.any():
        return out, loud
    ref = np.percentile(rms[loud], 90)
    env = np.clip((rms - floor) / max(ref - floor, 1e-6), 0, 1)
    sm = np.zeros(F)                                      # рот открывается быстро, закрывается чуть медленнее
    up, down = 1 - np.exp(-1 / (0.03 * fps)), 1 - np.exp(-1 / (0.08 * fps))
    for i in range(F):
        prev = sm[i - 1] if i else 0.0
        sm[i] = prev + (up if env[i] > prev else down) * (env[i] - prev)
    hiss = np.clip((zcr - 0.12) / 0.2, 0, 1) * (sm > 0.05)   # «с», «ш», «ф»: зубы почти сомкнуты, губы растянуты
    J = FACE_NAMES.index
    out[:, J("jawOpen")] = 0.55 * sm * (1 - 0.7 * hiss)
    out[:, J("mouthStretchLeft")] = out[:, J("mouthStretchRight")] = 0.35 * hiss
    out[:, J("mouthFunnel")] = 0.2 * sm * (1 - hiss) * (0.5 + 0.5 * np.sin(np.arange(F) * 2.1))   # «о»/«у» вперемешку
    out[:, J("mouthLowerDownLeft")] = out[:, J("mouthLowerDownRight")] = 0.25 * sm
    return out, loud


def _speakers(multi, unity_dir, na, F, fps):
    """-> (F,) кто говорит (-1 никто) и (F,52) рот по голосу, или (None, None) без звука"""
    wav = os.path.join(unity_dir, "take_audio.wav")
    if not os.path.isfile(wav) or F < 2:
        return None, None
    import shots
    import take_audio
    y = take_audio.read_audio(wav)
    mouth, loud = voice_mouth(y, take_audio.SR, fps, F)
    if na == 1:
        who = np.where(loud, 0, -1)
    else:
        mouths = []
        for i in range(na):
            p = os.path.join(multi, f"actor_{i}", "output_data", "raw_triangulated_133.npy")
            r = np.load(p)[:F] if os.path.isfile(p) else None
            mouths.append(np.linalg.norm(r[:, 23 + 62] - r[:, 23 + 66], axis=-1) if r is not None else np.full(F, np.nan))
        rms = np.array([float(np.sqrt(np.mean(y[int(i * take_audio.SR / fps):int((i + 1) * take_audio.SR / fps)] ** 2)))
                        if int(i * take_audio.SR / fps) < len(y) else 0.0 for i in range(F)])
        who = shots.speaker_track(mouths, rms, fps)
    return who, mouth


def export_unity(multi, unity_dir):
    """unity/face_actor_i.json: {fps, names, values (F*52, 0..1; без лица — 0)} -> список путей.
    Где лица с телефона нет, а актёр говорит — рот по голосу (если у дубля есть звук)."""
    rp = os.path.join(multi, "report.json")
    rep = json.load(open(rp, encoding="utf-8")) if os.path.isfile(rp) else {}
    fps = float(rep.get("fps") or 30)
    F = int(rep.get("frames") or 0)
    na = len(rep.get("actors", []))
    for old in glob.glob(os.path.join(unity_dir, "face_actor_*.json")):
        os.remove(old)
    try:
        who, voice = _speakers(multi, unity_dir, na, F, fps)
    except Exception as e:
        print(f"    губы по голосу не сделаны: {e}", flush=True)
        who, voice = None, None
    out = []
    for a in range(max(na, 1)):
        p = os.path.join(multi, f"actor_{a}", "output_data", "face_blendshapes.npy")
        v = np.load(p) if os.path.isfile(p) else None
        if who is not None and (who == a).any():
            if v is None:                         # лица с телефона нет совсем: молчит — рот спокоен
                v = np.zeros((F, len(FACE_NAMES)), np.float32)
                v[who[:F] == a] = np.nan
            talk = (who[:len(v)] == a) & ~np.isfinite(v[:, 0])
            v[talk] = voice[:len(v)][talk]
        if v is None:
            continue
        v = np.nan_to_num(_fade_gaps(v, fps), nan=0.0)
        q = os.path.join(unity_dir, f"face_actor_{a}.json")
        with open(q, "w", encoding="utf-8") as fh:
            json.dump({"fps": fps, "names": FACE_NAMES, "frames": len(v),
                       "values": [round(float(x), 3) for x in v.reshape(-1)]}, fh, separators=(",", ":"))
        out.append(q)
    return out


def _fade_gaps(v, fps):
    """где лица нет — плавно (0.2 с) к спокойному лицу, а не скачком"""
    v = np.array(v, np.float32)
    ok = np.isfinite(v[:, 0])
    if ok.all() or not ok.any():
        return v
    k = max(1, int(0.2 * fps))
    F = len(v)
    out = np.where(np.isfinite(v), v, 0.0)
    for f in np.where(~ok)[0]:
        lo, hi = max(0, f - k), min(F, f + k + 1)
        nb = np.where(ok[lo:hi])[0]
        if len(nb):
            g = nb[np.argmin(np.abs(nb + lo - f))] + lo
            w = 1 - abs(g - f) / (k + 1)
            out[f] = v[g] * w
    return out
