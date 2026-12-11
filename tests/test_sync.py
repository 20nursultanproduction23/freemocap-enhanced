"""
Проверка выравнивания камер по времени на искусственной записи с известными сдвигами.

Берём настоящее движение человека (3 камеры FreeMoCap), растягиваем до 30 кадров/с, и снимаем его
«камерами», у которых кадры сняты не одновременно: камера 2 на 0.5 кадра (17 мс) позже, камера 3 на 0.4 кадра раньше.
Затем считаем 3D с выравниванием и без и сравниваем с правдой.

  случай 1: время кадров FreeMoCap (timestamps/*.npy)
  случай 2: только вспышка в начале (крошечные видео, где в кадре 60.3 включается свет)

    python test_sync.py
"""
import os

import pytest
import shutil
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "verification"))
from make_two_actor_test_take import to_coco  # noqa: E402

SRC = os.path.join(os.environ.get("FREEMOCAP_TEST_DATA", ""), "freemocap_test_data")
pytestmark = pytest.mark.skipif(not os.path.isdir(SRC), reason="нужна тестовая запись FreeMoCap: переменная FREEMOCAP_TEST_DATA")
OUT = os.path.join(os.path.dirname(SRC), "sync_test")
OFFSETS = np.array([0.0, 0.5, -0.4])   # в кадрах: камера c снимает кадр f в момент f + OFFSETS[c]
FPS, UP, NF = 30.0, 5, 400
FLASH_AT = 60.3


def truth_at(A, t):
    """Положение суставов в дробный момент t (кадры 30 к/с), кубически между исходными кадрами 6 к/с."""
    from scipy.interpolate import CubicSpline
    src_t = np.arange(len(A)) * UP
    out = np.full((len(t),) + A.shape[1:], np.nan)
    for j in range(A.shape[1]):
        ok = np.isfinite(A[:, j, 0])
        if ok.sum() < 4:
            continue
        cs = CubicSpline(src_t[ok], A[ok, j])
        out[:, j] = cs(t)
    return out


def make(case):
    import tomllib
    calib_path = [os.path.join(SRC, f) for f in os.listdir(SRC) if f.endswith("camera_calibration.toml")][0]
    raw = tomllib.load(open(calib_path, "rb"))
    cams = [raw[k] for k in sorted(raw) if k.startswith("cam_")]
    A = to_coco(np.load(os.path.join(SRC, "output_data", "raw_data",
                                     "mediapipe3dData_numFrames_numTrackedPoints_spatialXYZ.npy")))
    rng = np.random.default_rng(3)
    out = OUT + "_" + case
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "synchronized_videos", "timestamps"))
    os.makedirs(os.path.join(out, "multi_actor"))
    shutil.copy(calib_path, out)
    vids = [f"Camera_{c:03d}_synchronized.mp4" for c in range(len(cams))]
    dets = np.empty((len(cams), NF), dtype=object)
    for c, cam in enumerate(cams):
        K, D = np.array(cam["matrix"], float), np.array(cam["distortions"], float)
        rv, tv = np.array(cam["rotation"], float), np.array(cam["translation"], float)
        X = truth_at(A, np.arange(NF) + OFFSETS[c])
        for f in range(NF):
            ok = np.isfinite(X[f, :, 0])
            k = np.zeros((133, 3))
            if ok.sum() >= 5:
                p, _ = cv2.projectPoints(X[f, ok].reshape(-1, 1, 3), rv, tv, K, D)
                k[ok, :2] = p.reshape(-1, 2) + rng.normal(0, 1.0, (ok.sum(), 2))
                k[ok, 2] = 0.9
                b = k[ok, :2]
                dets[c, f] = (np.array([[b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()]]), k[None])
            else:
                dets[c, f] = (np.zeros((0, 4)), np.zeros((0, 133, 3)))
        path = os.path.join(out, "synchronized_videos", vids[c])
        if case == "flash":
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 36))
            for f in range(NF):
                lo, hi = f + OFFSETS[c] - 0.5, f + OFFSETS[c] + 0.5   # выдержка кадра
                lit = np.clip(hi - max(lo, FLASH_AT), 0, 1)
                vw.write(np.full((36, 64, 3), 40 + 170 * lit, np.uint8))
            vw.release()
        else:
            open(path, "wb").close()
            T = (np.arange(NF) + OFFSETS[c]) / FPS + 1000.0
            np.save(os.path.join(out, "synchronized_videos", "timestamps", f"Camera_{c:03d}_synchronized_binary.npy"),
                    T * 1e9)
    np.savez(os.path.join(out, "multi_actor", "detections.npz"), dets=dets, videos=np.array(vids), fps=FPS,
             max_frames=-1)
    return out, truth_at(A, np.arange(NF).astype(float))


def run(folder, extra):
    r = subprocess.run([sys.executable, os.path.join(HERE, "mocap_multi.py"), folder, "--actors", "1", "--no-clean"]
                       + extra, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    line = [l for l in r.stdout.splitlines() if "выровнены" in l or "выравнивание" in l]
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])
        sys.exit("обработка упала")
    got = np.load(os.path.join(folder, "multi_actor", "actor_0", "output_data", "raw_triangulated_133.npy"))
    return got, (line[0] if line else "")


def err(got, truth, joints):
    d = np.linalg.norm(got[:, joints] - truth[:len(got), joints], axis=2)
    return np.nanmedian(d), np.nanpercentile(d, 95)


def main():
    wrists, body = [9, 10], list(range(17))
    for case in ("timestamps", "flash"):
        folder, truth = make(case)
        a, _ = run(folder, ["--no-sync"])
        b, line = run(folder, [])
        print(f"\n=== {case}: {line}")
        for name, j in (("тело", body), ("кисти", wrists)):
            (m0, p0), (m1, p1) = err(a, truth, j), err(b, truth, j)
            print(f"  {name:6s} без выравнивания: {m0:5.1f} мм (95%: {p0:5.1f})   с выравниванием: {m1:5.1f} мм "
                  f"(95%: {p1:5.1f})")


if __name__ == "__main__":
    main()
