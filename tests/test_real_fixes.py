"""Исправления по настоящей съёмке (CMU Panoptic): пустая комната, лодыжки у края кадра, перескок следа."""
import os
import sys

import numpy as np

sys.argv = sys.argv[:1]
import mocap_multi as mm  # noqa: E402


def _person(F, x, fps=30, thigh=400.0):
    sk = np.full((F, 133, 3), np.nan)
    base = np.array([x, 0.0, 0.0])
    pts = {0: (0, 0, 1650), 5: (-180, 0, 1450), 6: (180, 0, 1450), 11: (-100, 0, 950), 12: (100, 0, 950),
           13: (-100, 0, 950 - thigh), 14: (100, 0, 950 - thigh), 15: (-100, 0, 950 - 2 * thigh), 16: (100, 0, 950 - 2 * thigh)}
    for j in range(17):
        sk[:, j] = base + np.array(pts.get(j, (0, 0, 1500)))
    return sk


def test_presence_empty_room():
    sk = _person(300, 0)
    sk[:120] = np.nan                       # 4 с пустая комната
    sk[200:260] = np.nan                    # 2 с ушёл (дольше ABSENT_S)
    p = mm.presence(sk, 30)
    assert not p[:100].any() and p[130:190].all()
    assert not p[215:245].any() and p[270:].all()
    sk2 = _person(300, 0)
    sk2[150:160] = np.nan                   # заслонили на 1/3 с — он всё ещё в кадре
    assert mm.presence(sk2, 30).all()


def test_reject_ankle_at_frame_edge():
    sk = _person(100, 0)
    sk[40:60, 15] = sk[40:60, 13] + [0, 0, -180]      # лодыжка «на краю кадра»: голень 0.45 бедра
    n = mm.reject_bad_legs(sk)
    assert n == 20 and np.isnan(sk[40:60, 15]).all() and np.isfinite(sk[:40, 15]).all()


def test_fill_legs_shin_down_when_never_seen():
    full = np.zeros((50, 33, 3))
    full[:, 11], full[:, 12] = [-180, 0, 1450], [180, 0, 1450]
    full[:, 23], full[:, 24] = [-100, 0, 950], [100, 0, 950]
    full[:, 25], full[:, 26] = [-100, 0, 550], [100, 0, 550]
    full[:, 27:] = np.nan
    seen = np.isfinite(full).all(-1)
    out = mm.fill_legs(full, seen, 30)
    assert np.allclose(out[:, 27], [-100, 0, 550 - 412], atol=1)     # голень вниз, длиной ~бедро


def test_split_and_stitch_track_jumping_to_newcomer():
    """след A (человек 1) теряется на секунду и «продолжается» на входящем человеке 2 в 1.3 м;
    человек 1 тем временем найден новым следом B. Итог: человек 1 = A+B, человек 2 — отдельно."""
    F = 120
    p1, p2 = _person(F, 0), _person(F, 1300)
    A = np.full((F, 133, 3), np.nan); A[:40] = p1[:40]; A[70:] = p2[70:]
    B = np.full((F, 133, 3), np.nan); B[60:] = p1[60:]
    tri = {0: {"skeleton": A, "error": np.zeros((F, 133)), "ncams": np.zeros((F, 133), np.int8)},
           1: {"skeleton": B, "error": np.zeros((F, 133)), "ncams": np.zeros((F, 133), np.int8)}}
    tri, n = mm.split_jumps(tri, 30)
    assert n >= 1
    tri = mm.stitch_tracks(tri, 30)
    xs = []
    for t in tri.values():
        pel = mm._pelvis(t["skeleton"])
        v = np.isfinite(pel[:, 0])
        xs.append(set(np.round(pel[v, 0] / 1300).astype(int)))
    assert sorted(map(sorted, xs)) == [[0], [1]]          # ни один след не содержит обоих людей
