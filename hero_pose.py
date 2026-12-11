"""
Герой вместо палочек: модель (heroes/<имя>.npz, её делает hero_bake_blender.py) ставится в позу актёра.

Кости героя поворачиваются так, чтобы смотреть туда же, куда соответствующие отрезки скелета актёра
(таз и грудь — целиком по двум направлениям, голова — по ушам и носу, руки/ноги — от поворота родителя).
Пропорции остаются героя, как и в Unity. Кожа — обычное смешивание по весам костей.
Все координаты — метры общей сцены (Z вверх).
"""
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HERO_DIR = os.path.join(HERE, "heroes")
def _blender():
    p = os.environ.get("BLENDER")
    if p and os.path.isfile(p):
        return p
    try:
        from freemocap.core_processes.export_data.blender_stuff.get_best_guess_of_blender_path import \
            get_best_guess_of_blender_path
        p = get_best_guess_of_blender_path()
        if p:
            return p
    except Exception:
        pass
    import shutil
    return shutil.which("blender") or r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe"


BLENDER = _blender()

# MediaPipe-тело: 0 нос, 7/8 уши, 11/12 плечи, 13/14 локти, 15/16 запястья, 23/24 таз, 25/26 колени,
# 27/28 лодыжки, 31/32 носки, 19/20 указательный палец
ALIASES = {
    "Hips": ["hips", "pelvis"], "Spine": ["spine"], "Spine1": ["spine1", "chest"], "Spine2": ["spine2", "upperchest"],
    "Neck": ["neck"], "Head": ["head"],
    "LeftShoulder": ["leftshoulder", "clavicle_l", "l_clavicle"], "LeftArm": ["leftarm", "upperarm_l", "l_upperarm"],
    "LeftForeArm": ["leftforearm", "lowerarm_l", "l_forearm"], "LeftHand": ["lefthand", "hand_l", "l_hand"],
    "RightShoulder": ["rightshoulder", "clavicle_r", "r_clavicle"], "RightArm": ["rightarm", "upperarm_r", "r_upperarm"],
    "RightForeArm": ["rightforearm", "lowerarm_r", "r_forearm"], "RightHand": ["righthand", "hand_r", "r_hand"],
    "LeftUpLeg": ["leftupleg", "thigh_l", "l_thigh"], "LeftLeg": ["leftleg", "calf_l", "l_calf"],
    "LeftFoot": ["leftfoot", "foot_l", "l_foot"], "RightUpLeg": ["rightupleg", "thigh_r", "r_thigh"],
    "RightLeg": ["rightleg", "calf_r", "r_calf"], "RightFoot": ["rightfoot", "foot_r", "r_foot"],
}
# кость -> (откуда, куда) в точках актёра: число — точка тела, "shc"/"hipc" — середины, ("lh"/"rh", k) — точка кисти
LIMBS = {"LeftShoulder": ("shc", 11), "LeftArm": (11, 13), "LeftForeArm": (13, 15), "LeftHand": (15, ("lh", 9)),
         "RightShoulder": ("shc", 12), "RightArm": (12, 14), "RightForeArm": (14, 16), "RightHand": (16, ("rh", 9)),
         "LeftUpLeg": (23, 25), "LeftLeg": (25, 27), "LeftFoot": (27, 31),
         "RightUpLeg": (24, 26), "RightLeg": (26, 28), "RightFoot": (28, 32), "Neck": ("shc", "earc")}


def bake(fbx, name=None):
    """FBX героя -> heroes/<имя>.npz (один раз; ~10 с в Blender)"""
    os.makedirs(HERO_DIR, exist_ok=True)
    name = name or os.path.splitext(os.path.basename(fbx))[0]
    out = os.path.join(HERO_DIR, name + ".npz")
    if os.path.isfile(out) and os.path.getmtime(out) >= os.path.getmtime(fbx):
        return out
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "-P", os.path.join(HERE, "hero_bake_blender.py"), "--",
                        fbx, out], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if not os.path.isfile(out):
        raise RuntimeError("Blender не запёк героя: " + (r.stdout + r.stderr)[-600:])
    return out


def _norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _frame(right, up):
    """(...,3,3) столбцы: вправо, вверх (ортогонализован), вперёд"""
    r = _norm(right)
    u = _norm(up - (up * r).sum(-1, keepdims=True) * r)
    return np.stack([r, u, np.cross(r, u)], -1)


def _swing(a, b):
    """поворот (…,3,3), переводящий направление a в b по кратчайшему пути"""
    a, b = _norm(a), _norm(b)
    v = np.cross(a, b)
    c = (a * b).sum(-1)
    s = np.linalg.norm(v, axis=-1)
    k = v / np.maximum(s, 1e-9)[..., None]
    K = np.zeros(a.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    ang = np.arctan2(s, c)[..., None, None]
    I = np.broadcast_to(np.eye(3), K.shape)
    R = I + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
    return np.where((s < 1e-8)[..., None, None] & (c > 0)[..., None, None], I, R)


def _slerp_R(A, B, t):
    """между поворотами A и B (…,3,3) на долю t"""
    D = np.swapaxes(A, -1, -2) @ B
    ang = np.arccos(np.clip((np.trace(D, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    ax = np.stack([D[..., 2, 1] - D[..., 1, 2], D[..., 0, 2] - D[..., 2, 0], D[..., 1, 0] - D[..., 0, 1]], -1)
    ax = _norm(ax)
    a = (ang * t)[..., None, None]
    K = np.zeros(D.shape)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -ax[..., 2], ax[..., 1], ax[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -ax[..., 0], -ax[..., 1], ax[..., 0]
    I = np.broadcast_to(np.eye(3), D.shape)
    return A @ (I + np.sin(a) * K + (1 - np.cos(a)) * (K @ K))


class Hero:
    def __init__(self, npz):
        z = np.load(npz)
        self.name = os.path.splitext(os.path.basename(npz))[0]
        self.verts = z["verts"].astype(np.float64)
        self.faces = z["faces"]
        self.widx, self.wval = z["widx"].astype(int), z["wval"].astype(np.float64)
        self.vcol = z["vcol"]
        self.names = [str(n) for n in z["names"]]
        self.parents = z["parents"]
        self.head0 = z["head"].astype(np.float64)
        self.tail0 = z["tail"].astype(np.float64)
        low = {n.lower().split(":")[-1].replace("mixamorig", "").replace(" ", ""): i for i, n in enumerate(self.names)}
        self.map = {}
        for k, al in ALIASES.items():
            for a in [k.lower()] + al:
                if a in low:
                    self.map[k] = low[a]
                    break
        need = ["Hips", "LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg", "Head"]
        miss = [k for k in need if k not in self.map]
        if miss:
            raise ValueError("у модели не найдены кости: " + ", ".join(miss))
        h = self.head0
        m = self.map
        self.rest_hip_frame = _frame(h[m["RightUpLeg"]] - h[m["LeftUpLeg"]],
                                     h[m.get("Spine", m["Head"])] - h[m["Hips"]])
        top = m.get("Neck", m["Head"])
        self.rest_chest_frame = _frame(h[m["RightArm"]] - h[m["LeftArm"]], h[top] - h[m.get("Spine", m["Hips"])])
        self.rest_head_frame = _frame(h[m["RightArm"]] - h[m["LeftArm"]], self.tail0[m["Head"]] - h[m["Head"]])
        self.hip_h = float(h[m["Hips"]][2] - self.verts[:, 2].min())
        self.order = np.argsort([self._depth(i) for i in range(len(self.names))], kind="stable")

    def _depth(self, i):
        d = 0
        while self.parents[i] >= 0:
            i = self.parents[i]
            d += 1
        return d

    def pose(self, body, lh=None, rh=None, floor_z=0.0):
        """body (33,3) метры сцены одного кадра -> вершины (V,3) или None, если актёра в кадре нет"""
        b = np.asarray(body, float)
        if not np.isfinite(b[[11, 12, 23, 24]]).all():
            return None
        P = {"shc": (b[11] + b[12]) / 2, "hipc": (b[23] + b[24]) / 2}
        P["earc"] = (b[7] + b[8]) / 2 if np.isfinite(b[[7, 8]]).all() else P["shc"] + (P["shc"] - P["hipc"]) * 0.35
        hands = {"lh": lh, "rh": rh}

        def pt(k):
            if isinstance(k, tuple):
                h = hands[k[0]]
                if h is not None and np.isfinite(h[k[1]]).all():
                    return h[k[1]]
                return b[19 if k[0] == "lh" else 20]
            return P[k] if isinstance(k, str) else b[k]

        m, h0 = self.map, self.head0
        B = len(self.names)
        R = np.tile(np.eye(3), (B, 1, 1))
        done = np.zeros(B, bool)
        up_body = P["shc"] - P["hipc"]
        Rh = _frame(b[24] - b[23], up_body) @ self.rest_hip_frame.T
        Rc = _frame(b[12] - b[11], up_body) @ self.rest_chest_frame.T
        R[m["Hips"]] = Rh
        done[m["Hips"]] = True
        spine = [m[k] for k in ("Spine", "Spine1", "Spine2") if k in m]
        for k, i in enumerate(spine):
            R[i] = _slerp_R(Rh, Rc, (k + 1) / len(spine))
            done[i] = True
        for i in self.order:
            if done[i]:
                continue
            nm = next((k for k, v in m.items() if v == i), None)
            p = self.parents[i]
            Rp = R[p] if p >= 0 else np.eye(3)
            if nm == "Head":
                if np.isfinite(b[[0, 7, 8]]).all():
                    right = b[8] - b[7]
                    fwd = b[0] - (b[7] + b[8]) / 2
                    R[i] = _frame(right, np.cross(right, fwd)) @ self.rest_head_frame.T
                else:
                    R[i] = Rp
            elif nm in LIMBS:
                a, c = (pt(x) for x in LIMBS[nm])
                d1 = c - a
                d0 = Rp @ (self.tail0[i] - h0[i])
                R[i] = (_swing(d0, d1) @ Rp) if np.isfinite(d1).all() and np.linalg.norm(d1) > 1e-6 else Rp
            else:
                R[i] = Rp
            done[i] = True
        # суставы — по пропорциям героя; таз — над тем же местом пола, на высоте таза героя
        H = np.zeros((B, 3))
        root = m["Hips"]
        hc = P["hipc"].copy()
        hc[2] = floor_z + self.hip_h * self._stand_ratio(b, floor_z)
        for i in self.order:
            p = self.parents[i]
            if i == root or p < 0:
                H[i] = hc if i == root else hc + Rh @ (h0[i] - h0[root])
            else:
                H[i] = H[p] + R[p] @ (h0[i] - h0[p])
        # кожа
        V = self.verts
        out = np.zeros_like(V)
        for k in range(4):
            j = self.widx[:, k]
            w = self.wval[:, k][:, None]
            out += w * (np.einsum("vij,vj->vi", R[j], V - h0[j]) + H[j])
        return out

    def _stand_ratio(self, b, floor_z):
        """высота таза актёра сейчас относительно его ноги (присел — таз ниже)"""
        leg = (np.linalg.norm(b[23] - b[25]) + np.linalg.norm(b[25] - b[27]) +
               np.linalg.norm(b[24] - b[26]) + np.linalg.norm(b[26] - b[28])) / 2
        hz = (b[23][2] + b[24][2]) / 2 - floor_z
        if not np.isfinite(leg) or leg < 0.2:
            return 1.0
        return float(np.clip(hz / (leg + 0.06), 0.2, 1.1))


def available():
    if not os.path.isdir(HERO_DIR):
        return []
    return sorted(os.path.splitext(f)[0] for f in os.listdir(HERO_DIR) if f.endswith(".npz"))
