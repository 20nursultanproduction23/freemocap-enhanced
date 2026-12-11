"""Проверка лица на настоящем видео со звуком: сессия face_capture + звук того же видео.
python real_face_check.py <сессия> <видео>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import face, take_audio

sess, video = sys.argv[1], sys.argv[2]
s = face.load_session(sess)
t = (s["ns"] - s["ns"][0]) / 1e9
fps = 1 / np.median(np.diff(t))
v, ok = s["values"], s["found"]
N = len(v)
J = face.FACE_NAMES.index
print(f"кадров {N}, {fps:.2f} к/с, лицо найдено {100 * ok.mean():.1f}%")
print("спокойное лицо (вычтено):", {face.FACE_NAMES[k]: round(float(s['neutral'][k]), 2) for k in np.argsort(-s['neutral'])[:5]} if s["neutral"] is not None else None)
# моргания
for side in ("Left", "Right"):
    b = v[:, J("eyeBlink" + side)]
    on = (b > 0.5) & ok
    n = int(((~on[:-1]) & on[1:]).sum())
    print(f"моргания {side}: {n} за {N / fps:.0f} с = {n / (N / fps) * 60:.0f} в минуту; закрыт {100 * on.mean():.1f}% времени")
both = ((v[:, J("eyeBlinkLeft")] > 0.5) == (v[:, J("eyeBlinkRight")] > 0.5))[ok].mean()
print(f"левый и правый глаз моргают вместе: {100 * both:.0f}% кадров")
# рот и звук
y = take_audio.read_audio(video)
vm, loud = face.voice_mouth(y, take_audio.SR, fps, N)
jaw = v[:, J("jawOpen")] + 0.5 * v[:, J("mouthLowerDownLeft")] + 0.5 * v[:, J("mouthLowerDownRight")]
vj = vm[:, J("jawOpen")]
def sm(x, k=3):
    return np.convolve(x, np.ones(k) / k, "same")
m = ok.copy()
best = None
for lag in range(-6, 7):
    a, b = sm(jaw), np.roll(sm(vj), lag)
    c = np.corrcoef(a[m], b[m])[0, 1]
    if best is None or c > best[1]:
        best = (lag, c)
print(f"рот по видео и рот по голосу: совпадение {best[1]:.2f} (сдвиг {best[0]} кадров = {best[0] / fps * 1000:.0f} мс)")
talk = loud & ok
print(f"рот по видео: в речи {jaw[talk].mean():.3f}, в паузах {jaw[ok & ~loud].mean():.3f}; по голосу: в речи {vj[talk].mean():.3f}, в паузах {vj[ok & ~loud].mean():.3f}")
print(f"звук: речь {100 * loud.mean():.0f}% времени")
