"""
Удары и попадания: когда кулак, стопа или предмет в руке одного актёра на скорости доходит до тела другого.

Вход — готовые скелеты (F,553,3) мм (после касаний и ног), предметы props/prop_*.npz.
Выход — multi_actor/hits.json: [{"frame", "time", "attacker", "victim", "by", "by_key", "part", "part_key", "speed"}],
кадры — кадры результата (после обрезки). В Unity из этого получаются метки «Удар» на шкале кат-сцены и наезды камеры.
"""
import glob
import json
import os

import numpy as np

from contacts import CAPS, _pt, _seg_closest

PART_OF = ["torso", "head", "arm", "arm", "arm", "arm", "leg", "leg", "leg", "leg"]
PART_RU = {"torso": "корпус", "head": "голову", "arm": "руку", "leg": "ногу"}   # «удар в …»
HANDSHAKE_MM = 100.0     # кисти рядом — это рукопожатие/хват, а не удар
REACH_MM = 60.0          # до поверхности тела (точки кисти и стопы трекера — не край кулака)
MIN_SPEED = 1.2          # м/с — навстречу телу
DEBOUNCE_S = 0.4


def _strikers(sk):
    """(ключ, подпись, (F,n,3) мм — точки, которыми бьют)"""
    return [("fist_r", "правый кулак", sk[:, [16] + list(range(33, 54))]),
            ("fist_l", "левый кулак", sk[:, [15] + list(range(54, 75))]),
            ("foot_r", "правая нога", sk[:, [28, 30, 32]]),
            ("foot_l", "левая нога", sk[:, [27, 29, 31]])]


def _surface(P, sk):
    """P (F,n,3) -> по ближайшей к телу точке: (расстояние до поверхности (F,), номер капсулы (F,),
    сама точка (F,3), ближайшая точка оси (F,3))"""
    F, n = P.shape[:2]
    best = np.full(F, np.inf)
    idx = np.full(F, -1)
    p_best = np.full((F, 3), np.nan)
    q_best = np.full((F, 3), np.nan)
    for m in range(n):
        d, k, q = _surface1(P[:, m], sk)
        upd = d < best
        best[upd], idx[upd], p_best[upd], q_best[upd] = d[upd], k[upd], P[upd, m], q[upd]
    return best, idx, p_best, q_best


def _surface1(p, sk):
    F = len(p)
    best = np.full(F, np.inf)
    idx = np.full(F, -1)
    q_best = np.full((F, 3), np.nan)
    for k, (a_k, b_k, r) in enumerate(CAPS):
        a, b = _pt(sk, a_k)[:F], _pt(sk, b_k)[:F]
        q = _seg_closest(p[:, None], a, b)[:, 0]
        d = np.linalg.norm(p - q, axis=-1) - r
        d = np.where(np.isfinite(d), d, np.inf)
        upd = d < best
        best[upd], idx[upd], q_best[upd] = d[upd], k, q[upd]
    return best, idx, q_best


def detect(fulls, fps, props=None):
    """props — [(подпись, (F,3) мм, (F,) номер актёра-держателя или -1)]"""
    fulls = [np.asarray(x, float) for x in fulls]
    F = min(len(x) for x in fulls)
    lag = max(1, int(round(0.1 * fps)))
    deb = int(round(DEBOUNCE_S * fps))
    events = []
    for i, A in enumerate(fulls):
        sources = [(k, ru, p[:F], np.full(F, True)) for k, ru, p in _strikers(A)]
        for name, pos, holder in (props or []):
            sources.append(("prop", name, np.asarray(pos, float)[:F, None], np.asarray(holder)[:F] == i))
        for j, B in enumerate(fulls):
            if i == j:
                continue
            for key, ru, p, mine in sources:
                d, cap, p, q = _surface(p, B[:F])
                # скорость навстречу телу: сдвиг точки относительно ближайшей точки тела за ~0.1 с
                rel = p - q
                n = rel / np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1e-6)
                v = np.zeros(F)
                v[lag:] = -((rel[lag:] - rel[:-lag]) * n[lag:]).sum(-1) / lag * fps / 1000.0
                v = np.nan_to_num(v)
                hit = (d <= REACH_MM) & mine & (np.nan_to_num(d, nan=1e9) < 1e8)
                last = -10 ** 9
                for f in np.where(hit & ~np.roll(hit, 1))[0]:
                    sp = float(v[max(0, f - lag):f + 1].max())
                    if sp < MIN_SPEED or f - last < deb:
                        continue
                    last = f
                    part = PART_OF[int(cap[f])]
                    if key.startswith("fist") and part == "arm":
                        vh = np.concatenate([B[f, [15, 16]], B[f, 33:75]])
                        ah = _strikers(A)[0 if key == "fist_r" else 1][2][f]
                        dd = np.linalg.norm(ah[:, None] - vh[None], axis=-1)
                        if np.isfinite(dd).any() and np.nanmin(dd) < HANDSHAKE_MM:
                            continue
                    events.append({"frame": int(f), "time": round(f / fps, 3), "attacker": i, "victim": j,
                                   "by": ru, "by_key": key, "part": PART_RU[part], "part_key": part,
                                   "speed": round(sp, 2)})
    events.sort(key=lambda e: e["frame"])
    return events


def load_props(multi):
    out = []
    for p in sorted(glob.glob(os.path.join(multi, "props", "prop_*.npz"))):
        z = np.load(p)
        out.append((f"предмет {os.path.basename(p)[5:-4]}", z["pos"], z["holder"][:, 0]))
    return out


def process(multi, fulls, fps):
    ev = detect(fulls, fps, load_props(multi))
    with open(os.path.join(multi, "hits.json"), "w", encoding="utf-8") as fh:
        json.dump({"fps": fps, "hits": ev}, fh, ensure_ascii=False, indent=1)
    return ev
