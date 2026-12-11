"""
Ноги стоят на полу.

Для каждой стопы каждого актёра (точки пятки и носка, MediaPipe 29/31 левая, 30/32 правая):
  * опора — точка у пола (выше пола не больше 4 см) и почти не движется (медленнее 0.3 м/с),
    не короче 0.15 с. Пятка и носок — отдельно: перекат с пятки на носок остаётся;
  * на опоре точка прибивается к одному месту на полу (среднее по опоре), вход и выход — плавно;
  * стопа сдвигается целиком (лодыжка, пятка, носок), колено пересчитывается так, чтобы длины бедра и голени
    не поменялись (бедро/таз на месте);
  * в любой момент стопа не уходит под пол.
Пол и «верх» — общие для всех актёров (scene_frame.py). Вход/выход — (F,553,3) мм в осях калибровки.
"""
import numpy as np

import scene_frame
from contacts import _two_bone

FOOT = {"L": dict(hip=23, knee=25, ankle=27, heel=29, toe=31), "R": dict(hip=24, knee=26, ankle=28, heel=30, toe=32)}
MAX_H = 0.04          # м над полом
MAX_V = 0.30          # м/с
MIN_S = 0.15          # с
BLEND_S = 0.12        # с — плавный вход/выход


def _runs(m):
    out, f0 = [], None
    for f, v in enumerate(np.append(m, False)):
        if v and f0 is None:
            f0 = f
        elif not v and f0 is not None:
            out.append((f0, f - 1))
            f0 = None
    return out


def _smooth(p, k):
    if k < 1 or len(p) < 2 * k + 1:
        return p
    w = np.ones(2 * k + 1) / (2 * k + 1)
    pad = np.pad(p, ((k, k), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], w, mode="valid") for i in range(p.shape[1])], 1)


def _speed(p, fps):
    """скорость по сглаженной (~0.1 с) траектории — дрожь трекера не рвёт опору"""
    q = _smooth(np.nan_to_num(p, nan=0.0), max(1, int(round(0.05 * fps))))
    v = np.zeros(len(p))
    d = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) * fps
    v[1:] = d
    v[:-1] = np.maximum(v[:-1], d) if len(d) else v[:-1]
    v[~np.isfinite(p).all(1)] = 1e9
    return v


def _slide(p, mask):
    """средний сдвиг точки за опору, мм (насколько «едет» стоящая нога)"""
    tot = []
    for f0, f1 in _runs(mask):
        seg = p[f0:f1 + 1, :2]
        tot.append(np.nanmax(np.linalg.norm(seg - np.nanmedian(seg, 0), axis=1)) * 1000)
    return float(np.mean(tot)) if tot else 0.0


def plant(fulls, fps):
    W = scene_frame.compute_from_bodies([f[:, :33] for f in fulls], fps)
    out = [np.array(f, copy=True) for f in fulls]
    k = max(1, int(round(BLEND_S * fps)))
    min_n = max(2, int(round(MIN_S * fps)))
    stats = {"contact": [], "slide_b": [], "slide_a": [], "below_b": [], "below_a": []}
    for ai, full in enumerate(out):
        body_m = scene_frame.apply(W, full[:, :33])            # метры сцены, z — над полом
        F = len(body_m)
        floor_off = scene_frame.SOLE                          # пятка/носок на опоре — на высоте подошвы
        for side, J in FOOT.items():
            pts = {n: body_m[:, J[n]].copy() for n in ("ankle", "heel", "toe")}
            if not np.isfinite(pts["heel"]).any():
                continue
            offs = np.zeros((F, 3))
            wsum = np.zeros(F)
            own = {n: (np.zeros((F, 3)), np.zeros(F)) for n in ("heel", "toe")}
            masks = {}
            contact_any = np.zeros(F, bool)
            for n in ("heel", "toe"):
                p = pts[n]
                h = p[:, 2] - floor_off
                v = _speed(p, fps)
                # «стоячая» высота этой точки у этого актёра (у трекера пятка бывает на 3–5 см выше пола)
                slow = (v < MAX_V) & np.isfinite(h)
                rest = float(np.clip(np.percentile(h[slow], 15), 0.0, 0.06)) if slow.sum() > 5 else 0.0
                c = (np.nan_to_num(h, nan=1.0) < rest + MAX_H) & (v < MAX_V)
                # короткие разрывы опоры (дрожь) — склеить, если стопа осталась на месте
                runs = _runs(c)
                for (a0, b0), (a1, b1) in zip(runs[:-1], runs[1:]):
                    if a1 - b0 - 1 <= max(k, int(round(0.25 * fps))) and np.linalg.norm(np.nanmedian(p[a0:b0 + 1, :2], 0) -
                                                           np.nanmedian(p[a1:b1 + 1, :2], 0)) < 0.04:
                        c[b0 + 1:a1] = True
                keep = np.zeros(F, bool)
                for a, b in _runs(c):
                    if b - a + 1 >= min_n:
                        keep[a:b + 1] = True
                c = keep
                stats["slide_b"].append(_slide(p, c))
                masks[n] = c
                contact_any |= c
                for f0, f1 in _runs(c):
                    target = np.nanmedian(p[f0:f1 + 1], 0)
                    target[2] = floor_off + rest
                    lo, hi = max(0, f0 - k), min(F - 1, f1 + k)
                    for f in range(lo, hi + 1):
                        if f < f0:
                            w = (f - lo + 1) / (f0 - lo + 1)
                        elif f > f1:
                            w = (hi - f + 1) / (hi - f1 + 1)
                        else:
                            w = 1.0
                        w = w * w * (3 - 2 * w)                  # плавно
                        if not np.isfinite(p[f]).all():
                            continue
                        offs[f] += w * (target - p[f])
                        wsum[f] += w
                        own[n][0][f] = target - p[f]
                        own[n][1][f] = max(own[n][1][f], w)
            # если на опоре и пятка, и носок — сдвиг средний; вес не больше 1
            avg = offs / np.maximum(wsum, 1.0)[:, None]
            pts["ankle"] = pts["ankle"] + avg
            for n in ("heel", "toe"):                       # точка на опоре — точно в свою цель, иначе со стопой
                o, w = own[n]
                pts[n] = pts[n] + w[:, None] * o + (1 - w[:, None]) * avg
            # не ниже пола (с учётом подошвы)
            low = np.minimum(pts["heel"][:, 2], pts["toe"][:, 2]) - floor_off
            stats["below_b"].append(float(max(0.0, -np.nanmin(body_m[:, [J["heel"], J["toe"]], 2] - floor_off)) * 1000))
            lift = np.where(np.nan_to_num(low, nan=0) < 0, -low, 0)
            for n in ("ankle", "heel", "toe"):
                pts[n][:, 2] += np.nan_to_num(lift)
            stats["below_a"].append(float(max(0.0, -np.nanmin(np.minimum(pts["heel"][:, 2], pts["toe"][:, 2]) - floor_off)) * 1000))
            # колено — двухкостно, бедро на месте
            hip, knee = body_m[:, J["hip"]], body_m[:, J["knee"]]
            ok = np.isfinite(hip).all(1) & np.isfinite(knee).all(1) & np.isfinite(pts["ankle"]).all(1)
            l1 = np.nanmedian(np.linalg.norm(knee - hip, axis=1))
            l2 = np.nanmedian(np.linalg.norm(body_m[:, J["ankle"]] - knee, axis=1))
            moved = ok & (np.linalg.norm(np.nan_to_num(avg), axis=1) + lift > 1e-4)
            new_knee = knee.copy()
            if moved.any():
                new_knee[moved] = _two_bone(hip[moved], knee[moved], pts["ankle"][moved], l1, l2)
                # лодыжку туда, куда реально дотянулась нога (если цель дальше длины ноги)
                d = pts["ankle"][moved] - new_knee[moved]
                pts_ank = new_knee[moved] + d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9) * l2
                shift = pts_ank - pts["ankle"][moved]
                for n in ("ankle", "heel", "toe"):
                    pts[n][moved] += shift
            for n in ("heel", "toe"):
                c2 = masks.get(n, np.zeros(F, bool)) & np.isfinite(pts[n]).all(1)
                stats["slide_a"].append(_slide(pts[n], c2))
            stats["contact"].append(float(contact_any.mean()))
            upd = {J["knee"]: new_knee, J["ankle"]: pts["ankle"], J["heel"]: pts["heel"], J["toe"]: pts["toe"]}
            for j, v in upd.items():
                good = np.isfinite(v).all(1)
                full[good, j] = scene_frame.inverse(W, v[good])
    m = lambda x: round(float(np.mean(x)), 1) if x else 0.0
    return out, {"contact_pct": round(100 * float(np.mean(stats["contact"])), 1) if stats["contact"] else 0.0, "slide_before_mm": m(stats["slide_b"]),
                 "slide_after_mm": m(stats["slide_a"]), "below_before_mm": m(stats["below_b"]),
                 "below_after_mm": m(stats["below_a"])}
