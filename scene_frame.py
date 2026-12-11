"""
Общая система координат сцены для всех актёров и предметов.

Раньше каждый актёр выгружался в свою систему (свой пол, своё «вперёд», свой ноль) — в Unity двое
стояли в одной точке и смотрели в одну сторону, взаимное положение терялось. Теперь одна сцена на всех:
  верх — средний «таз -> плечи» всех актёров, пол — самые низкие ступни всех, ноль — между актёрами
  на старте дубля, лицом (к -Y Blender, к +Z Unity) — главный актёр (actor_0) на старте.

    W = scene_frame.load(multi_dir, fps)          # считается один раз, лежит в multi_dir/scene_frame.json
    pts_blender_m = scene_frame.apply(W, pts_mm)  # мм калибровки -> метры Blender (Z вверх)

Только numpy — импортируется и из Blender.
"""
import glob
import json
import os

import numpy as np

LSH, RSH, LHIP, RHIP = 11, 12, 23, 24
FEET = [27, 28, 29, 30, 31, 32]


def _n(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-9, 1, n)


SOLE = 0.015     # м: пятка/носок трекера — на столько выше пола (подошва)


def compute(multi_dir, fps=30.0):
    bodies = []
    for d in sorted(glob.glob(os.path.join(multi_dir, "actor_*")), key=lambda p: int(p.rsplit("_", 1)[1])):
        p = os.path.join(d, "output_data", "mediapipe_body_3d_xyz.npy")
        if os.path.isfile(p):
            bodies.append(np.load(p))
    if not bodies:
        raise FileNotFoundError("нет актёров в " + multi_dir)
    return compute_from_bodies(bodies, fps)


def compute_from_bodies(bodies_mm, fps=30.0):
    """bodies_mm — список (F,33,3) мм в осях калибровки"""
    bodies = [np.asarray(b)[:, :33] / 1000.0 for b in bodies_mm]
    with np.errstate(all="ignore"):
        ups = [np.nanmedian(_n((b[:, LSH] + b[:, RSH]) / 2 - (b[:, LHIP] + b[:, RHIP]) / 2), 0) for b in bodies]
        w = [np.isfinite(b[:, LHIP, 0]).sum() for b in bodies]
        up = _n(np.nansum([u * wi for u, wi in zip(ups, w)], 0))
        b0 = bodies[0]
        right = np.nanmedian(_n(b0[:, RHIP] - b0[:, LHIP] + b0[:, RSH] - b0[:, LSH]), 0)
        right = _n(right - (right @ up) * up)
        fwd = np.cross(up, right)
        M = np.stack([-right, -fwd, up])                  # мир калибровки -> Blender
        feet = np.concatenate([(b[:, FEET] @ M.T)[..., 2].ravel() for b in bodies])
        floor = float(np.nanpercentile(feet[np.isfinite(feet)], 2) - SOLE)
        k = max(1, min(len(b0), int(fps)))
        r0 = np.nanmean((b0[:k, RHIP] - b0[:k, LHIP]) @ M.T, 0)
        yaw = float(np.arctan2(-r0[1], -r0[0]))
        c, s = np.cos(-yaw), np.sin(-yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        starts = []
        for b in bodies:
            hc = (b[:, LHIP] + b[:, RHIP]) / 2 @ M.T
            ok = np.where(np.isfinite(hc[:, 0]))[0]
            if len(ok):
                starts.append(np.nanmean(hc[ok[:k]], 0))
        x0 = np.mean(starts, 0) * np.array([1, 1, 0])
    R = Rz @ M
    t = -(Rz @ (x0 + np.array([0, 0, floor])))
    return {"R": R.tolist(), "t": t.tolist(), "actors": len(bodies),
            "note": "blender_m = R @ (calib_mm / 1000) + t"}


def load(multi_dir, fps=30.0, refresh=False):
    p = os.path.join(multi_dir, "scene_frame.json")
    if not refresh and os.path.isfile(p):
        with open(p, encoding="utf-8") as fh:
            W = json.load(fh)
    else:
        W = compute(multi_dir, fps)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(W, fh, indent=1)
    return W


def inverse(W, pts_m):
    """метры сцены -> мм калибровки"""
    R, t = np.asarray(W["R"]), np.asarray(W["t"])
    return ((np.asarray(pts_m) - t) @ R) * 1000.0


def apply(W, pts_mm):
    R, t = np.asarray(W["R"]), np.asarray(W["t"])
    return (np.asarray(pts_mm) / 1000.0) @ R.T + t
