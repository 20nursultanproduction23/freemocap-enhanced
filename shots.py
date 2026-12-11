"""
Планы камеры для кат-сцены сами: общий, двое, через плечо, крупно на говорящего, наезд на удар.

Кто говорит: звук дубля громкий И у этого актёра двигается рот (точки губ), заметно сильнее, чем у других.
Пишет multi_actor/unity/shots.json — MocapCutscene ставит по нему одну камеру с планами (их можно править
в инспекторе: тип, время, кто в кадре).
"""
import json
import os

import numpy as np

MIN_SHOT = 1.0       # с
HIT_BEFORE, HIT_AFTER = 0.5, 0.9


def _runs(m):
    out, f0 = [], None
    for f, x in enumerate(np.append(m, False)):
        if x and f0 is None:
            f0 = f
        elif not x and f0 is not None:
            out.append((f0, f - 1))
            f0 = None
    return out


def _smooth(x, k):
    if k < 1:
        return x
    w = np.ones(2 * k + 1) / (2 * k + 1)
    return np.convolve(np.pad(x, k, mode="edge"), w, mode="valid")


def speaker_track(mouths, audio_rms, fps):
    """mouths — список (F,) раскрытие рта (мм) по актёрам, audio_rms (F,) или None -> (F,) номер говорящего или -1"""
    F = min(len(m) for m in mouths)
    k = max(1, int(round(0.25 * fps)))
    act = []
    for m in mouths:
        m = np.asarray(m[:F], float)
        m = np.where(np.isfinite(m), m, np.nanmedian(m) if np.isfinite(m).any() else 0.0)
        act.append(_smooth(np.abs(np.diff(m, prepend=m[0])) * fps, k))   # как быстро рот открывается-закрывается
    act = np.array(act)
    if audio_rms is not None:
        a = _smooth(np.asarray(audio_rms[:F], float), k)
        loud = a > max(2.5 * np.percentile(a, 20), 1e-3)
    else:
        loud = np.zeros(F, bool)
    who = np.full(F, -1)
    if len(mouths) == 0 or not loud.any():
        return who
    best = act.argmax(0)
    top = act.max(0)
    other = (act.sum(0) - top) / max(1, len(mouths) - 1)
    ok = loud & (top > 1.5 * other + 5.0)
    who[ok] = best[ok]
    # короткие паузы внутри фразы не рвут план
    gap = int(round(0.3 * fps))
    for s in range(len(mouths)):
        r = _runs(who == s)
        for (a0, b0), (a1, b1) in zip(r[:-1], r[1:]):
            if a1 - b0 - 1 <= gap and (who[b0 + 1:a1] == -1).all():
                who[b0 + 1:a1] = s
    return who


def plan(F, fps, n_actors, hits=(), speaker=None, present=None):
    """-> [{"start", "end" (с), "type", "subject", "other"}]
    present — по актёрам (F,) bool «в кадре»: пустую комнату снимаем общим планом, одного — средним,
    «двое» — только из тех, кто уже вошёл."""
    lab = np.array(["" for _ in range(F)], dtype=object)
    subj = np.zeros(F, int)
    oth = np.full(F, 1 if n_actors > 1 else 0)
    for h in hits:
        a = max(0, int(round(h["frame"] - HIT_BEFORE * fps)))
        b = min(F - 1, int(round(h["frame"] + HIT_AFTER * fps)))
        lab[a:b + 1] = "hit"
        subj[a:b + 1], oth[a:b + 1] = h["victim"], h["attacker"]
    if speaker is not None:
        for s in range(n_actors):
            for a, b in _runs((speaker[:F] == s) & (lab == "")):
                if (b - a + 1) / fps < 0.8:
                    continue
                o = (s + 1) % n_actors if n_actors > 1 else s
                if n_actors > 1 and (b - a + 1) / fps > 3.0:
                    m = (a + b) // 2
                    lab[a:m], lab[m:b + 1] = "ots", "close"
                else:
                    lab[a:b + 1] = "ots" if n_actors > 1 else "close"
                subj[a:b + 1], oth[a:b + 1] = s, o
    # остальное: в начале общий, дальше «двое»/средний и общий по очереди
    if present is None:
        present = [np.ones(F, bool)] * n_actors
    who_in = [tuple(i for i in range(n_actors) if present[i][f]) for f in range(F)]
    free = []
    for a, b in _runs(lab == ""):                       # куски, где состав в кадре не меняется
        s0 = a
        for f in range(a + 1, b + 2):
            if f > b or who_in[f] != who_in[s0]:
                free.append((s0, f - 1))
                s0 = f
    first = True
    for a, b in free:
        f = a
        here = who_in[a]
        if len(here) >= 2:
            subj[a:b + 1], oth[a:b + 1] = here[0], here[1]
        elif len(here) == 1:
            subj[a:b + 1], oth[a:b + 1] = here[0], here[0]
        cycle = ["wide", "two" if len(here) > 1 else ("medium" if here else "wide")]
        prev = who_in[a - 1] if a > 0 else here
        k = 1 if (not first and set(here) - set(prev)) else 0     # кто-то вошёл — сразу ближе, на вошедшего
        new = [i for i in here if i not in prev]
        if new and len(here) >= 2:
            subj[a:b + 1], oth[a:b + 1] = new[0], [i for i in here if i != new[0]][0]
        elif new:
            subj[a:b + 1], oth[a:b + 1] = new[0], new[0]
        while f <= b:
            ln = int(round((2.5 if first else 4.0) * fps))
            e = min(b, f + ln - 1)
            if b - e < MIN_SHOT * fps:
                e = b
            lab[f:e + 1] = "wide" if first else cycle[k % 2]
            first = False
            k += 1
            f = e + 1
    shots = []
    f = 0
    while f < F:
        e = f
        while e + 1 < F and lab[e + 1] == lab[f] and subj[e + 1] == subj[f]:
            e += 1
        shots.append({"start": round(f / fps, 3), "end": round((e + 1) / fps, 3), "type": str(lab[f]),
                      "subject": int(subj[f]), "other": int(oth[f])})
        f = e + 1
    # слишком короткие — в соседний
    out = []
    for s in shots:
        if out and s["end"] - s["start"] < MIN_SHOT and s["type"] != "hit":
            out[-1]["end"] = s["end"]
        else:
            out.append(s)
    return out


def make(multi):
    """-> путь shots.json или None"""
    ud = os.path.join(multi, "unity")
    rp = os.path.join(multi, "report.json")
    if not os.path.isdir(ud) or not os.path.isfile(rp):
        return None
    rep = json.load(open(rp, encoding="utf-8"))
    fps = float(rep.get("fps") or 30)
    F = int(rep.get("frames") or 0)
    na = len(rep.get("actors", []))
    if F < 2 or na < 1:
        return None
    mouths = []
    for i in range(na):
        p = os.path.join(multi, f"actor_{i}", "output_data", "raw_triangulated_133.npy")
        if os.path.isfile(p):
            r = np.load(p)[:F]
            mouths.append(np.linalg.norm(r[:, 23 + 62] - r[:, 23 + 66], axis=-1))
        else:
            mouths.append(np.full(F, np.nan))
    rms = None
    wav = os.path.join(ud, "take_audio.wav")
    if os.path.isfile(wav):
        try:
            import take_audio
            y = take_audio.read_audio(wav)
            hop = take_audio.SR / fps
            rms = np.array([np.sqrt(np.mean(y[int(i * hop):int((i + 1) * hop)] ** 2)) if int(i * hop) < len(y) else 0.0
                            for i in range(F)])
        except Exception:
            rms = None
    who = speaker_track(mouths, rms, fps)
    present = []
    for i in range(na):
        pp = os.path.join(multi, f"actor_{i}", "output_data", "presence.npy")
        present.append(np.load(pp)[:F] if os.path.isfile(pp) else np.ones(F, bool))
    for i in range(na):                                 # говорит тот, кто в кадре
        who[(who == i) & ~present[i][:len(who)]] = -1
    hp = os.path.join(multi, "hits.json")
    hits = json.load(open(hp, encoding="utf-8")).get("hits", []) if os.path.isfile(hp) else []
    shots = plan(F, fps, na, hits, who, present)
    out = os.path.join(ud, "shots.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"fps": fps, "shots": shots}, fh, ensure_ascii=False, indent=1)
    if os.path.isfile(hp):
        import shutil
        shutil.copy2(hp, os.path.join(ud, "hits.json"))
    return out
