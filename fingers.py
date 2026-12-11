"""
Пальцы без дрожания.

Кисть (21 точка MediaPipe: 0 запястье, 1–4 большой, 5–8 указательный, 9–12 средний, 13–16 безымянный, 17–20 мизинец):
  1. ладонь (запястье и основания пальцев 0,1,5,9,13,17) — жёсткая: её форма одна на весь дубль (средняя по
     кадрам), в каждом кадре она только поворачивается и сдвигается под измеренные точки (без «дыхания»);
  2. пальцы сглаживаются в осях ладони (движение кисти целиком не запаздывает, гасится только дрожь);
  3. фаланги ставятся заново от основания пальца с постоянной длиной (средняя по дублю), направление — по
     сглаженным точкам.
Вход/выход — (F,21,3), мм.
"""
import numpy as np

PALM = [0, 1, 5, 9, 13, 17]
CHAINS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]


def _basis(h):
    """оси ладони (F,3,3), столбцы: к среднему пальцу, поперёк ладони, из ладони"""
    x = h[:, 9] - h[:, 0]
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    y = h[:, 17] - h[:, 5]
    y = y - (y * x).sum(-1, keepdims=True) * x
    y /= np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-9)
    return np.stack([x, y, np.cross(x, y)], -1)


def _kabsch(A, B):
    """R, t: B ≈ A @ R.T + t (A,B — (n,3))"""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cb - ca @ R.T


def _gauss(x, sigma):
    """сглаживание по времени (F,...) с пропусками"""
    if sigma < 0.5:
        return x
    r = int(3 * sigma)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    flat = x.reshape(len(x), -1)
    out = np.full_like(flat, np.nan)
    ok = np.isfinite(flat)
    for j in range(flat.shape[1]):
        v = np.where(ok[:, j], flat[:, j], 0.0)
        num = np.convolve(np.pad(v, r, mode="edge"), w, mode="valid")
        den = np.convolve(np.pad(ok[:, j].astype(float), r, mode="edge"), w, mode="valid")
        out[:, j] = np.where(den > 0.3, num / np.maximum(den, 1e-9), np.nan)
    return out.reshape(x.shape)


def _orth(M):
    U, _, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def steady_hand(hand, fps):
    h = np.array(hand, dtype=np.float64, copy=True)
    F = len(h)
    ok = np.isfinite(h).all((1, 2))
    if ok.sum() < 3:
        return h
    sig = max(0.6, fps / 20.0)
    # 1. форма ладони — одна на дубль (в осях ладони, от запястья)
    B0 = _basis(h)
    local0 = np.einsum("fji,fnj->fni", B0, h - h[:, :1])
    tmpl = np.nanmedian(local0[ok][:, PALM], 0)
    tmpl -= tmpl.mean(0)
    # 2. положение ладони в каждом кадре — по всем её точкам (жёстко), потом сглаженное по времени
    R = np.full((F, 3, 3), np.nan)
    t = np.full((F, 3), np.nan)
    for f in np.where(ok)[0]:
        R[f], t[f] = _kabsch(tmpl, h[f, PALM])
    Rs, ts = _gauss(R, sig), _gauss(t, sig)
    out = h.copy()
    lens = {}
    for ch in CHAINS:
        for a, b in zip(ch[:-1], ch[1:]):
            lens[(a, b)] = np.nanmedian(np.linalg.norm(h[ok, b] - h[ok, a], axis=-1))
    # 3. пальцы — в осях (сглаженной) ладони, сглаженные, и фаланги постоянной длины
    good = ok & np.isfinite(Rs).all((1, 2)) & np.isfinite(ts).all(1)
    Ro = np.array([_orth(Rs[f]) if good[f] else np.eye(3) for f in range(F)])
    loc = np.einsum("fji,fnj->fni", Ro, h - ts[:, None])
    loc = _gauss(loc, sig)
    for f in np.where(good)[0]:
        palm = tmpl @ Ro[f].T + ts[f]
        out[f, PALM] = palm
        src = loc[f] @ Ro[f].T + ts[f] if np.isfinite(loc[f]).all() else h[f]
        for ch in CHAINS:
            prev = out[f, ch[0]]
            for a, b in zip(ch[:-1], ch[1:]):
                d = src[b] - src[a]
                n = np.linalg.norm(d)
                if n < 1e-6:
                    continue
                out[f, b] = prev + d / n * lens[(a, b)]
                prev = out[f, b]
    return out
