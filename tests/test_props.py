"""Предмет по метке: синтетические видео 3 камер (настоящая калибровка), метка движется и вращается,
часть кадров закрыта — там предмет должен идти вместе с кистью."""
import glob
import os
import shutil

import cv2
import numpy as np
import pytest

import props
from calibration_loader import load_calibration_toml

SRC = os.path.join(os.environ.get("FREEMOCAP_TEST_DATA", ""), "freemocap_test_data")
F, FPS, SIZE = 90, 30.0, 120.0
HIDE = range(40, 56)


def rot(axis, a):
    return cv2.Rodrigues(np.asarray(axis, float) * a)[0]


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    found = glob.glob(os.path.join(SRC, "*camera_calibration*.toml"))
    if not found:
        pytest.skip("нужна тестовая запись FreeMoCap: переменная FREEMOCAP_TEST_DATA")
    calib_p = found[0]
    cal = load_calibration_toml(calib_p)
    rec = str(tmp_path_factory.mktemp("rec"))
    shutil.copy(calib_p, rec)
    multi = os.path.join(rec, "multi_actor")
    os.makedirs(os.path.join(multi, "actor_0", "output_data"))
    os.makedirs(os.path.join(rec, "synchronized_videos"))
    wr = np.load(os.path.join(SRC, "multi_actor", "actor_0", "output_data", "raw_triangulated_133.npy"))[:, 9]
    base = np.nanmedian(wr, 0)                                 # туда, где камеры точно видят руку
    E = cal["extrinsic_matrices"]
    centers = [-e[:, :3].T @ e[:, 3] for e in E]
    n0 = np.mean(centers, 0) - base
    n0 /= np.linalg.norm(n0)
    x0 = np.cross(n0, [0, 0, 1.0]) if abs(n0[2]) < 0.9 else np.cross(n0, [1.0, 0, 0])
    x0 /= np.linalg.norm(x0)
    R0 = np.stack([x0, np.cross(n0, x0), n0], 1)               # столбцы: x, y, z(нормаль к камерам)
    t = np.arange(F) / FPS
    pos = base + np.stack([150 * np.sin(t * 2), 80 * np.cos(t * 3), 60 * np.sin(t * 1.3)], 1)
    Rs = np.stack([R0 @ rot([0, 1, 0], 0.4 * np.sin(t_ * 1.7)) @ rot([1, 0, 0], 0.3 * np.cos(t_ * 1.1)) for t_ in t])
    h = SIZE / 2
    loc = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])   # порядок углов ArUco
    card = np.array([[-1.6 * h, 1.6 * h, 0], [1.6 * h, 1.6 * h, 0], [1.6 * h, -1.6 * h, 0], [-1.6 * h, -1.6 * h, 0]])
    mk = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(props.DICT), 7, 300)
    src = np.float32([[0, 0], [299, 0], [299, 299], [0, 299]])
    for c, (K, D, Ex, sz) in enumerate(zip(cal["camera_matrices"], cal["distortions"], E, cal["image_sizes"])):
        w_, h_ = int(sz[0]), int(sz[1])
        vw = cv2.VideoWriter(os.path.join(rec, "synchronized_videos", f"Cam{c}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w_, h_))
        rv = cv2.Rodrigues(Ex[:, :3])[0]
        for f in range(F):
            img = np.full((h_, w_, 3), 110, np.uint8)
            if f not in HIDE:
                pc = cv2.projectPoints((pos[f] + loc @ Rs[f].T), rv, Ex[:, 3], K, D)[0].reshape(4, 2)
                pk = cv2.projectPoints((pos[f] + card @ Rs[f].T), rv, Ex[:, 3], K, D)[0].reshape(4, 2)
                cv2.fillConvexPoly(img, pk.astype(np.int32), (255, 255, 255), cv2.LINE_AA)
                Hm = cv2.getPerspectiveTransform(src, np.float32(pc))
                warp = cv2.warpPerspective(mk, Hm, (w_, h_), flags=cv2.INTER_LINEAR, borderValue=255)
                msk = cv2.warpPerspective(np.full_like(mk, 255), Hm, (w_, h_)) > 128
                img[msk] = warp[msk][:, None]
            vw.write(img)
        vw.release()
    # кисть держит предмет: опорная система кисти жёстко связана с меткой
    hand = np.full((F, 21, 3), np.nan)
    grip = np.array([0, -90.0, -40.0])
    for f in range(F):
        hp = pos[f] + Rs[f] @ grip
        hand[f, 0] = hp - Rs[f] @ [0, 0, 0] - Rs[f][:, 1] * 40        # запястье
        hand[f, 9] = hp + Rs[f][:, 1] * 40                             # средний палец
        hand[f, 5] = hand[f, 9] - Rs[f][:, 0] * 30
        hand[f, 17] = hand[f, 9] + Rs[f][:, 0] * 30
    od = os.path.join(multi, "actor_0", "output_data")
    np.save(os.path.join(od, "mediapipe_right_hand_3d_xyz.npy"), hand)
    np.save(os.path.join(od, "mediapipe_left_hand_3d_xyz.npy"), hand + 2000)
    np.savez(os.path.join(multi, "tracks.npz"), skeleton=np.zeros((1, F, 133, 3)), fps=FPS, cameras=3)
    info = props.process(multi)
    z = np.load(os.path.join(multi, "props", "prop_7.npz"))
    return info, z, pos, Rs


def test_found_and_held(scene):
    info, z, pos, Rs = scene
    assert len(info) == 1 and info[0]["id"] == 7
    assert info[0]["holder"] == [0, "правой"]
    assert abs(info[0]["marker_mm"] - SIZE) < 3


def test_position_accuracy(scene):
    info, z, pos, Rs = scene
    seen = z["seen"]
    assert seen.sum() >= (F - len(HIDE)) * 0.9
    e = np.linalg.norm(z["pos"] - pos, axis=1)
    print("ТОЧНОСТЬ мм", np.median(e[seen]).round(2), "видно", seen.sum())
    assert np.median(e[seen]) < 4, np.median(e[seen])
    ang = [np.degrees(np.arccos(np.clip((np.trace(z["rot"][f].T @ Rs[f]) - 1) / 2, -1, 1))) for f in np.where(seen)[0]]
    assert np.median(ang) < 2.5, np.median(ang)


def test_hidden_follows_hand(scene):
    info, z, pos, Rs = scene
    hid = np.array(list(HIDE))
    assert not z["seen"][hid].any() and z["filled"][hid].all()
    e = np.linalg.norm(z["pos"][hid] - pos[hid], axis=1)
    print("ПО РУКЕ мм макс", e.max().round(2))
    assert e.max() < 12, e.max()


def test_badges_keep_actor_numbers():
    """трекер перепутал двоих в кадре 50 — метки на груди возвращают каждому его номер"""
    F, A = 100, 2
    sk = np.full((A, F, 133, 3), np.nan)
    pa = np.array([0, 0, 1300.0]); pb = np.array([1000, 0, 1300.0])
    for t in range(A):
        for j in (5, 6, 11, 12):
            sk[t, :, j] = (pa if t == 0 else pb) + [0, 0, 150 if j in (5, 6) else -200]
    sk[:, 50:] = sk[::-1, 50:]                       # путаница: следы поменялись местами
    badge = {41: np.tile(pa + [0, -60, 60], (F, 1)), 40: np.tile(pb + [0, -60, 60], (F, 1))}
    badge[40][20:35] = np.nan                        # метку закрывали
    perm, ids = props.assign_badges(badge, sk, 30.0)
    assert ids == [40, 41]
    out = np.stack([sk[perm[:, a], np.arange(F)] for a in range(A)])
    chest = props._chest(out[0])
    assert np.allclose(chest[:, 0], 1000) and np.allclose(props._chest(out[1])[:, 0], 0)   # 40 — всегда тот, кто справа
