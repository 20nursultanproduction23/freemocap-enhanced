"""Планы камеры: начало — общий, удар — наезд, речь — через плечо/крупно, без дыр и слишком коротких."""
import numpy as np

import shots


def test_plan_covers_and_marks():
    fps, F = 30, 600
    mouth0 = np.full(F, 20.0); mouth1 = np.full(F, 20.0)
    t = np.arange(F)
    mouth1[300:420] = 20 + 15 * np.abs(np.sin(t[300:420] * 0.9))      # говорит актёр 2
    audio = np.full(F, 0.001); audio[300:420] = 0.05
    who = shots.speaker_track([mouth0, mouth1], audio, fps)
    assert (who[320:400] == 1).mean() > 0.9 and (who[:280] == -1).all()
    plan = shots.plan(F, fps, 2, [{"frame": 150, "attacker": 0, "victim": 1}], who)
    assert plan[0]["type"] == "wide" and plan[0]["start"] == 0
    assert abs(plan[-1]["end"] - F / fps) < 1e-6
    for a, b in zip(plan[:-1], plan[1:]):
        assert abs(a["end"] - b["start"]) < 1e-6
    hit = [p for p in plan if p["type"] == "hit"]
    assert len(hit) == 1 and hit[0]["start"] <= 5.0 <= hit[0]["end"] and hit[0]["subject"] == 1
    talk = [p for p in plan if p["type"] in ("ots", "close")]
    assert talk and all(p["subject"] == 1 for p in talk)
    assert all(p["end"] - p["start"] >= shots.MIN_SHOT - 1e-6 for p in plan if p["type"] != "hit")
