"""
Нарезка дубля на игровые движения (удар, блок, перекат, стойка…).

Куски хранятся в multi_actor/edits.json -> "clips": [{"name", "actor", "start", "end", "loop"}],
кадры — как у перестановок, в кадрах ЗАПИСИ (до обрезки). Для Unity пишется multi_actor/unity/clips.json:
по каждому actor_i_humanoid.fbx — список кусков в кадрах самого FBX (после обрезки). MocapImporter делает из них
отдельные анимации в том же FBX: у повторяющихся — петля без рывка, у остальных — старт в нуле лицом вперёд.
"""
import json
import os

import numpy as np

# MediaPipe: таз 23/24, плечи 11/12, локти 13/14, запястья 15/16, колени 25/26, лодыжки 27/28, носки 31/32
MOVING = [13, 14, 15, 16, 25, 26, 27, 28, 31, 32]
POSE = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]


def _load_edits(multi):
    p = os.path.join(multi, "edits.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def save_clips(multi, clips):
    ed = _load_edits(multi)
    ed["clips"] = clips
    with open(os.path.join(multi, "edits.json"), "w", encoding="utf-8") as fh:
        json.dump(ed, fh, ensure_ascii=False, indent=1)
    return export_json(multi)


def _energy(body, fps):
    """насколько актёр движется в каждый кадр (м/с), сглажено ~0.2 с; таз вычтен — стоящий на месте с руками в движении тоже «движется»"""
    b = np.asarray(body, float) / 1000.0
    hip = np.nanmean(b[:, [23, 24]], 1)
    rel = b[:, MOVING] - hip[:, None]
    v = np.zeros(len(b))
    d = np.linalg.norm(np.diff(rel, axis=0), axis=-1) * fps
    dh = np.linalg.norm(np.diff(hip, axis=0), axis=-1) * fps
    v[1:] = np.nanmean(d, 1) + 0.5 * np.nan_to_num(dh)
    v = np.nan_to_num(v)
    k = max(1, int(round(0.1 * fps)))
    w = np.ones(2 * k + 1) / (2 * k + 1)
    return np.convolve(np.pad(v, k, mode="edge"), w, mode="valid")


def _runs(m):
    out, f0 = [], None
    for f, x in enumerate(np.append(m, False)):
        if x and f0 is None:
            f0 = f
        elif not x and f0 is not None:
            out.append((f0, f - 1))
            f0 = None
    return out


def auto_split(body, fps, quiet=None, min_move=0.4, min_rest=1.0, pad=0.15):
    """Куски сами: движения между паузами и долгие стойки (как петли). body (F,33,3) мм -> [(start, end, loop)]"""
    e = _energy(body, fps)
    F = len(e)
    if quiet is None:   # у трекера своя «дрожь покоя» — порог от неё, а не одно число на всех
        quiet = max(0.25, 1.6 * float(np.percentile(e, 10)))
    still = e < quiet
    out = []
    moves = []
    for a, b in _runs(~still):
        # длинная связка ударов — режем по глубоким провалам скорости между ними
        cuts = [a]
        if (b - a + 1) / fps > 2.5:
            seg = e[a:b + 1]
            lim = 0.6 * float(np.median(seg))
            gap = int(round(0.5 * fps))
            for i in range(1, len(seg) - 1):
                f = a + i
                if seg[i] < lim and seg[i] <= seg[i - 1] and seg[i] <= seg[i + 1] and f - cuts[-1] >= gap and b - f >= gap:
                    cuts.append(f)
        cuts.append(b)
        moves += list(zip(cuts[:-1], cuts[1:]))
    for a, b in moves:
        if (b - a + 1) / fps >= min_move:
            p = int(round(pad * fps))
            out.append((max(0, a - p), min(F - 1, b + p), False))
    for a, b in _runs(still):
        if (b - a + 1) / fps >= min_rest:
            m = int(round(0.1 * fps))
            s, t = a + m, b - m
            if t - s >= fps * 0.8:
                out.append((s, best_loop_end(body, s, t, fps), True))
    return sorted(out)


def _pose(body, f):
    b = np.asarray(body[f], float)
    hip = np.nanmean(b[[23, 24]], 0)
    return b[POSE] - hip


def best_loop_end(body, start, end, fps, search=0.3):
    """конец петли рядом с end, где поза и скорость ближе всего к началу (чтобы на стыке не дёргалось)"""
    F = len(body)
    k = int(round(search * fps))
    p0 = _pose(body, start)
    v0 = _pose(body, min(start + 1, F - 1)) - p0
    best, bf = np.inf, end
    for f in range(max(start + int(fps * 0.5), end - k), min(F - 2, end + k) + 1):
        p = _pose(body, f)
        v = _pose(body, f + 1) - p
        d = np.nanmean(np.linalg.norm(p - p0, axis=-1)) + 2.0 * np.nanmean(np.linalg.norm(v - v0, axis=-1))
        if d < best:
            best, bf = d, f
    return int(bf)


def export_json(multi):
    """multi/unity/clips.json для MocapImporter. -> путь или None (если выгрузки для Unity ещё нет)"""
    ud = os.path.join(multi, "unity")
    if not os.path.isdir(ud):
        return None
    ed = _load_edits(multi)
    rp = os.path.join(multi, "report.json")
    rep = json.load(open(rp, encoding="utf-8")) if os.path.isfile(rp) else {}
    t0 = (rep.get("trim") or [0])[0]
    n = int(rep.get("frames") or 0)
    per = {}
    for c in ed.get("clips", []):
        a, b = int(c["start"]) - t0, int(c["end"]) - t0
        a, b = max(0, a), min(n - 1, b) if n else b
        if b - a < 2:
            continue
        per.setdefault(f"actor_{int(c['actor'])}_humanoid", []).append(
            {"name": c["name"], "first": a, "last": b, "loop": bool(c.get("loop"))})
    out = {"fps": rep.get("fps", 30), "files": [{"file": k, "clips": v} for k, v in sorted(per.items())]}
    p = os.path.join(ud, "clips.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    return p
