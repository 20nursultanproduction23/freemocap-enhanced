"""Лицо с телефона ложится на кадры дубля по часам компьютера, с учётом обрезки; пропуски лица — NaN."""
import csv
import json
import os

import numpy as np

import face


def make(tmp, offset_s=0.5, trim=None):
    rec = tmp / "rec"
    (rec / "synchronized_videos" / "timestamps").mkdir(parents=True)
    multi = rec / "multi_actor"
    (multi / "actor_0" / "output_data").mkdir(parents=True)
    fps, F = 30.0, 120
    t0 = 7e13
    np.save(rec / "synchronized_videos" / "timestamps" / "Camera_000_synchronized_binary.npy", t0 + np.arange(F) * 1e9 / fps)
    n = F if not trim else trim[1] - trim[0] + 1
    json.dump({"fps": fps, "frames": n, "actors": [{}], "trim": trim}, open(multi / "report.json", "w"))
    # лицо: начинается на offset_s позже первого кадра дубля, 60 к/с, jawOpen = номер кадра лица / 1000
    fd = rec / "face" / "s1"
    fd.mkdir(parents=True)
    json.dump({"actor": 1, "auto_range": False}, open(fd / "meta.json", "w"))
    with open(fd / "blendshapes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_s", "frame_id", "wall_time", "perf_ns", "face_found"] + face.FACE_NAMES)
        for k in range(200):
            found = not (100 <= k < 140)                       # 0.66 с без лица
            vals = [0.0] * 52
            vals[face.FACE_NAMES.index("jawOpen")] = k / 1000
            w.writerow([k / 60, k, "", int(t0 + offset_s * 1e9 + k * 1e9 / 60), int(found)] + vals)
    return rec, multi


def test_face_lands_on_take_frames(tmp_path):
    rec, multi = make(tmp_path)
    info = face.attach(str(rec), str(multi), 1)
    assert info and info[0]["actor"] == 0
    v = np.load(multi / "actor_0" / "output_data" / "face_blendshapes.npy")
    jaw = v[:, face.FACE_NAMES.index("jawOpen")]
    # кадр дубля 30 (1.0 с) = 0.5 с лица = кадр лица 30
    assert abs(jaw[30] - 0.030) < 1e-3
    assert np.isnan(jaw[:15]).all()                            # до начала лица
    assert np.isnan(jaw[70]) and np.isfinite(jaw[60])          # пропуск лица 100..140 (кадры дубля 65..85)


def test_trimmed_take(tmp_path):
    rec, multi = make(tmp_path, trim=[30, 89])
    face.attach(str(rec), str(multi), 1)
    v = np.load(multi / "actor_0" / "output_data" / "face_blendshapes.npy")
    assert len(v) == 60 and abs(v[0, face.FACE_NAMES.index("jawOpen")] - 0.030) < 1e-3


def _session_with_smile(tmp, calibrated):
    fd = tmp / "s"
    fd.mkdir()
    json.dump({"actor": 1, "calibrated": calibrated}, open(fd / "meta.json", "w"))
    rng = np.random.default_rng(1)
    with open(fd / "blendshapes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_s", "frame_id", "wall_time", "perf_ns", "face_found"] + face.FACE_NAMES)
        for k in range(300):                            # 30 к/с, 10 с
            vals = list(np.abs(rng.normal(0, 0.005, 52)))
            # у актёра «вечная улыбка» 0.3; с 2 с — гримасы, с 6 с — сильная улыбка 0.9
            vals[face.FACE_NAMES.index("mouthSmileLeft")] = 0.3 if k < 180 else 0.9
            if 60 <= k < 180:
                vals[face.FACE_NAMES.index("jawOpen")] = 0.5 + 0.4 * np.sin(k)
            w.writerow([k / 30, k, "", int(1e12 + k * 1e9 / 30), 1] + vals)
    return fd


def test_neutral_face_subtracted(tmp_path):
    s = face.load_session(str(_session_with_smile(tmp_path, False)))
    smile = s["values"][:, face.FACE_NAMES.index("mouthSmileLeft")]
    assert smile[:50].max() < 0.03                      # спокойное лицо -> ноль
    assert abs(smile[250] - (0.9 - 0.3) / 0.7) < 0.03   # сильная улыбка остаётся сильной
    assert abs(s["neutral"][face.FACE_NAMES.index("mouthSmileLeft")] - 0.3) < 0.02


def test_neutral_skipped_when_calibrated(tmp_path):
    s = face.load_session(str(_session_with_smile(tmp_path, True)))
    assert s["neutral"] is None
    assert abs(s["values"][10, face.FACE_NAMES.index("mouthSmileLeft")] - 0.3) < 1e-6


def _speech(sr):
    t = np.arange(int(sr * 1.0)) / sr
    vowel = 0.5 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
    hiss = 0.25 * np.random.default_rng(0).normal(0, 1, int(sr * 0.6))
    return np.concatenate([np.zeros(sr), vowel, np.zeros(sr // 2), hiss, np.zeros(sr)]).astype(np.float32)


def test_voice_mouth():
    import take_audio
    fps = 30
    y = _speech(take_audio.SR)
    F = int(len(y) / take_audio.SR * fps)
    m, loud = face.voice_mouth(y, take_audio.SR, fps, F)
    jaw = m[:, face.FACE_NAMES.index("jawOpen")]
    st = m[:, face.FACE_NAMES.index("mouthStretchLeft")]
    assert jaw[5:25].max() < 0.02                       # тишина — рот закрыт
    assert jaw[35:55].mean() > 0.2                      # гласная — рот открыт
    assert st[80:95].mean() > 0.15 and jaw[80:95].mean() < jaw[35:55].mean()   # шипение — губы растянуты, челюсть меньше


def test_voice_fills_missing_face(tmp_path):
    import take_audio
    fps = 30
    y = _speech(take_audio.SR)
    F = int(len(y) / take_audio.SR * fps)
    multi = tmp_path / "multi_actor"
    ud = multi / "unity"
    ud.mkdir(parents=True)
    json.dump({"fps": fps, "frames": F, "actors": [{}]}, open(multi / "report.json", "w"))
    take_audio.write_wav(str(ud / "take_audio.wav"), y)
    out = face.export_unity(str(multi), str(ud))
    assert len(out) == 1
    d = json.load(open(out[0]))
    v = np.array(d["values"]).reshape(d["frames"], 52)
    jaw = v[:, face.FACE_NAMES.index("jawOpen")]
    assert jaw[35:55].mean() > 0.2 and jaw[5:25].max() < 0.02


def test_auto_range_weak_blinks():
    """MediaPipe даёт моргание до 0.3 — после подстройки пик доходит до закрытого глаза, открытый глаз остаётся 0"""
    F = 600
    v = np.zeros((F, 52), np.float32)
    b = face.FACE_NAMES.index("eyeBlinkLeft")
    v[:, b] = 0.08
    for s in range(20, F, 60):
        v[s:s + 4, b] = [0.18, 0.3, 0.28, 0.15]
    v[:, face.FACE_NAMES.index("jawOpen")] = np.abs(np.sin(np.arange(F) / 7)) * 0.15
    v[:, face.FACE_NAMES.index("eyeLookInLeft")] = 0.2
    out, g = face.auto_range(v, np.ones(F, bool))
    assert out[21, b] > 0.9 and out[100, b] < 0.01
    assert out[:, face.FACE_NAMES.index("jawOpen")].max() > 0.55                  # усиление не больше чем в 4 раза
    assert np.allclose(out[:, face.FACE_NAMES.index("eyeLookInLeft")], 0.2)      # взгляд не усиливается
    assert "browInnerUp" not in g                                                # пустое выражение не трогаем
