"""Пальцы (постоянная длина, меньше дрожи) и ноги (опора не едет, не под полом)."""
import numpy as np

import feet
import fingers


def make_hand(F=120, noise=4.0, seed=0):
    rng = np.random.default_rng(seed)
    base = np.zeros((21, 3))
    for k, ch in enumerate(fingers.CHAINS):
        y = (k - 2) * 20.0
        base[ch[0]] = [70 if k else 25, y, 0 if k else -15]
        for j, idx in enumerate(ch[1:]):
            base[idx] = base[ch[0]] + [(j + 1) * 25.0, 0, 0]
    t = np.arange(F) / 30.0
    h = np.zeros((F, 21, 3))
    for f in range(F):
        a = 0.6 * np.sin(t[f] * 2)                     # сгиб пальцев
        c, s = np.cos(a), np.sin(a)
        p = base.copy()
        for ch in fingers.CHAINS[1:]:
            for j, idx in enumerate(ch[1:]):
                r = p[idx] - p[ch[0]]
                p[idx] = p[ch[0]] + [r[0] * c, r[1], -r[0] * s]
        h[f] = p + [300 * t[f], 0, 1000]
    return h, h + rng.normal(0, noise, h.shape)


def cv(h, a, b):
    L = np.linalg.norm(h[:, b] - h[:, a], axis=-1)
    return np.std(L) / np.mean(L) * 100


def test_fingers_steady():
    clean, noisy = make_hand()
    out = fingers.steady_hand(noisy, 30)
    assert cv(out, 9, 10) < 0.5 and cv(out, 0, 9) < 0.5           # длины постоянные
    assert cv(noisy, 9, 10) > 5
    e_in = np.linalg.norm(noisy - clean, axis=-1).mean()
    e_out = np.linalg.norm(out - clean, axis=-1).mean()
    assert e_out < e_in * 0.75, (e_in, e_out)                   # ближе к правде, чем шумные точки


def walker(F=150, fps=30.0, seed=1):
    """человек стоит на месте: стопы на полу с дрожью и уходом, одна нога в середине делает шаг"""
    rng = np.random.default_rng(seed)
    sk = np.full((F, 553, 3), np.nan)
    P = {11: (-180, 0, 1450), 12: (180, 0, 1450), 23: (-100, 0, 950), 24: (100, 0, 950),
         25: (-100, 30, 520), 26: (100, 30, 520), 27: (-100, 0, 95), 28: (100, 0, 95),
         29: (-100, -60, 15), 30: (100, -60, 15), 31: (-100, 140, 15), 32: (100, 140, 15),
         7: (-70, 0, 1650), 8: (70, 0, 1650), 13: (-200, 0, 1150), 14: (200, 0, 1150), 15: (-200, 0, 900),
         16: (200, 0, 900), 0: (0, 80, 1600)}
    for k, v in P.items():
        sk[:, k] = v
    drift = np.cumsum(rng.normal(0, 1.5, (F, 3)), 0) * [1, 1, 0]
    for j in (27, 29, 31):
        sk[:, j] += drift + rng.normal(0, 4, (F, 3))
    sk[:, [29, 31], 2] -= 12                                     # левая стопа ушла под пол
    # правая нога: шаг вперёд на 30 см в кадрах 60–80
    st = np.clip((np.arange(F) - 60) / 20, 0, 1)
    lift = np.sin(np.pi * st) * 120
    for j in (26, 28, 30, 32):
        sk[:, j, 1] += 300 * st
        sk[:, j, 2] += lift * (0.5 if j == 26 else 1)
    return sk


def test_feet_planted():
    sk = walker()
    out, info = feet.plant([sk], 30.0)
    o = out[0]
    # стоящая левая стопа почти не едет
    before = np.ptp(sk[:, 29, :2], axis=0).max()
    after = np.ptp(o[10:140, 29, :2], axis=0).max()
    assert after < 0.25 * before, (before, after)
    # шаг правой сохранился
    assert o[100, 30, 1] - o[30, 30, 1] > 250
    assert o[70, 30, 2] > o[30, 30, 2] + 60
    # длины бедра и голени после правки — как были
    for a, b in ((23, 25), (25, 27)):                  # стоящая нога: длины как были
        L0 = np.linalg.norm(sk[0, b] - sk[0, a]); L = np.linalg.norm(o[:, b] - o[:, a], axis=1)
        assert np.abs(L - np.median(L)).max() < 0.05 * L0
    assert info["slide_after_mm"] < info["slide_before_mm"]
