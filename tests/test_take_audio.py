"""Звук дубля: хлопок в звуке и сведение ладоней в движении дают сдвиг; итоговый wav начинается с кадра 0."""
import json
import os

import numpy as np

import take_audio as ta

FPS, NF = 30.0, 150


def make(tmp_path, clap_frame=45, audio_clap_s=2.30, voice_s=3.0):
    rec = tmp_path
    od = rec / "multi_actor" / "actor_0" / "output_data"
    od.mkdir(parents=True)
    t = np.arange(NF)
    # ладони сходятся к кадру clap_frame с 400 мм
    gap = np.clip(np.abs(t - clap_frame) * 40.0, 30, 400)
    lh = np.zeros((NF, 21, 3)); rh = np.zeros((NF, 21, 3))
    lh[..., 0] = -gap[:, None] / 2; rh[..., 0] = gap[:, None] / 2
    np.save(od / "mediapipe_left_hand_3d_xyz.npy", lh); np.save(od / "mediapipe_right_hand_3d_xyz.npy", rh)
    (rec / "multi_actor" / "report.json").write_text(json.dumps({"fps": FPS, "frames": NF}), encoding="utf-8")
    sr = ta.SR
    x = np.random.default_rng(0).normal(0, 0.003, int(sr * 8)).astype(np.float32)
    c = int(audio_clap_s * sr)
    x[c:c + 600] += np.exp(-np.arange(600) / 120) * 0.8 * np.sign(np.sin(np.arange(600)))
    v = int(voice_s * sr)
    x[v:v + sr // 2] += 0.2 * np.sin(2 * np.pi * 220 * np.arange(sr // 2) / sr)   # «голос» после хлопка
    ta.write_wav(str(rec / "voice.wav"), x)
    return str(rec)


def test_clap_aligns(tmp_path):
    rec = make(tmp_path)
    info = ta.attach(rec)
    assert info["ok"] and "хлопок" in info["method"], info
    assert abs(info["offset_s"] - (45 / FPS - 2.30)) < 0.01, info
    y = ta.read_audio(info["out"])
    assert abs(len(y) / ta.SR - NF / FPS) < 0.01
    # хлопок в итоговом звуке — ровно на кадре 45
    n = int(0.005 * ta.SR)
    env = np.abs(y)
    assert abs(np.argmax(env) / ta.SR - 45 / FPS) < 0.01


def test_no_audio(tmp_path):
    (tmp_path / "multi_actor").mkdir()
    (tmp_path / "multi_actor" / "report.json").write_text(json.dumps({"fps": FPS, "frames": NF}), encoding="utf-8")
    old = ta.POOL
    ta.POOL = str(tmp_path / "nopool")
    try:
        assert not ta.attach(str(tmp_path))["ok"]
    finally:
        ta.POOL = old


def test_trimmed_take(tmp_path):
    rec = make(tmp_path)
    rp = tmp_path / "multi_actor" / "report.json"
    r = json.loads(rp.read_text(encoding="utf-8")); r["trim"] = [30, 120]; r["frames"] = 91
    rp.write_text(json.dumps(r), encoding="utf-8")
    info = ta.attach(rec)
    y = ta.read_audio(info["out"])
    assert abs(len(y) / ta.SR - 91 / FPS) < 0.01
    assert abs(np.argmax(np.abs(y)) / ta.SR - (45 - 30) / FPS) < 0.01   # хлопок — на 15-м кадре обрезанного дубля
