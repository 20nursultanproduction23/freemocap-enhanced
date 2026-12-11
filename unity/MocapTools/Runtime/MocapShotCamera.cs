// Камера кат-сцены по планам (их составила программа мокапа: shots.json). Каждый план — время, тип и кто в кадре.
// Планы можно править прямо здесь в инспекторе. Камера считает своё место от костей героев в каждый кадр,
// и в игре, и при прокрутке шкалы Timeline в редакторе. Камера всё время с одной стороны от линии между двумя
// героями (правило 180°) — «Сторона» её меняет.
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Playables;
using UnityEngine.Rendering;

[ExecuteAlways]
[RequireComponent(typeof(Camera))]
public class MocapShotCamera : MonoBehaviour
{
    public enum ShotType { Общий, Двое, Средний, ЧерезПлечо, Крупно, Удар }

    [System.Serializable]
    public class Shot
    {
        public float start, end;
        public ShotType type;
        [Tooltip("Номер героя в кадре (0 — Актёр 1)")] public int subject;
        [Tooltip("Второй герой: из-за чьего плеча / кто бьёт")] public int other = 1;
        [Tooltip("Линия между героями на этот план (ставится при сборке; ноль — считать каждый кадр). " +
                 "Пока план идёт, камера не облетает героев, даже если они ходят друг вокруг друга")]
        public Vector3 axis;
    }

    public PlayableDirector director;
    public Animator[] actors = new Animator[0];
    public List<Shot> shots = new List<Shot>();
    [Tooltip("Сторона камеры относительно линии между героями")] public bool otherSide;

    Camera cam;

    void OnEnable()
    {
        cam = GetComponent<Camera>();
        Camera.onPreCull += PreCull;
        RenderPipelineManager.beginCameraRendering += BeginCam;
    }

    void OnDisable()
    {
        Camera.onPreCull -= PreCull;
        RenderPipelineManager.beginCameraRendering -= BeginCam;
    }

    void LateUpdate() => Apply();
    void PreCull(Camera c) { if (c == cam) Apply(); }
    void BeginCam(ScriptableRenderContext _, Camera c) { if (c == cam) Apply(); }

    public double Time => director != null ? director.time : 0;

    public Shot Current(double t)
    {
        for (int i = 0; i < shots.Count; i++)
            if (t >= shots[i].start && t < shots[i].end) return shots[i];
        return shots.Count > 0 ? shots[shots.Count - 1] : null;
    }

    Vector3 Bone(int a, HumanBodyBones b, HumanBodyBones fallback = HumanBodyBones.Hips)
    {
        if (a < 0 || a >= actors.Length || actors[a] == null) return Vector3.zero;
        var t = actors[a].GetBoneTransform(b) ?? actors[a].GetBoneTransform(fallback);
        return t != null ? t.position : actors[a].transform.position;
    }

    Vector3 Chest(int a) => Bone(a, HumanBodyBones.Chest, HumanBodyBones.Spine);
    Vector3 Head(int a) => Bone(a, HumanBodyBones.Head, HumanBodyBones.Neck);

    Vector3 Facing(int a)
    {
        var r = Bone(a, HumanBodyBones.RightUpperArm) - Bone(a, HumanBodyBones.LeftUpperArm);
        r.y = 0;
        var f = Vector3.Cross(r, Vector3.up);
        return f.sqrMagnitude > 1e-6f ? f.normalized : Vector3.forward;
    }

    static Vector3 Flat(Vector3 v) { v.y = 0; return v; }

    /// <summary>Поставить камеру на момент t (с). Возвращает false, если планов нет.</summary>
    public bool Apply(double t)
    {
        if (cam == null) cam = GetComponent<Camera>();
        var s = Current(t);
        if (s == null || actors.Length == 0) return false;
        int a = Mathf.Clamp(s.subject, 0, actors.Length - 1), b = Mathf.Clamp(s.other, 0, actors.Length - 1);
        // линия между героями (у одиночного — поперёк его взгляда), камера с одной стороны от неё
        Vector3 axis = Flat(s.axis);
        if (axis.sqrMagnitude < 1e-4f && actors.Length > 1) axis = Flat(Bone(1, HumanBodyBones.Hips) - Bone(0, HumanBodyBones.Hips));
        if (axis.sqrMagnitude < 1e-4f) axis = Vector3.Cross(Facing(0), Vector3.up);   // одиночный: камера спереди
        var n = Vector3.Cross(Vector3.up, axis.normalized) * (otherSide ? -1 : 1);
        Vector3 pos, look; float fov;
        var up = Vector3.up;
        switch (s.type)
        {
            case ShotType.Общий:
            {
                Vector3 c = Vector3.zero; float spread = 1f;
                for (int i = 0; i < actors.Length; i++) c += Bone(i, HumanBodyBones.Hips);
                c /= actors.Length;
                for (int i = 0; i < actors.Length; i++)
                    for (int j = i + 1; j < actors.Length; j++)
                        spread = Mathf.Max(spread, Vector3.Distance(Bone(i, HumanBodyBones.Hips), Bone(j, HumanBodyBones.Hips)));
                pos = c + n * (3.5f + spread * 1.2f) + up * 0.8f;
                look = c; fov = 45; break;
            }
            case ShotType.Двое:
            {
                var c = (Chest(a) + Chest(b)) / 2; float spread = Mathf.Max(0.6f, Flat(Chest(a) - Chest(b)).magnitude);
                pos = c + n * (1.8f + spread * 0.9f) + up * 0.1f;
                look = c; fov = 35; break;
            }
            case ShotType.Средний:
                pos = Chest(a) + (Facing(a) * 0.7f + n * 0.7f).normalized * 2.2f + up * 0.1f;
                look = Chest(a) + up * 0.15f; fov = 35; break;
            case ShotType.ЧерезПлечо:
            {
                var dir = Flat(Head(a) - Head(b));
                dir = dir.sqrMagnitude > 1e-4f ? dir.normalized : Facing(b);
                pos = Head(b) - dir * 0.8f + n * 0.45f + up * 0.08f;
                look = Head(a) - up * 0.05f; fov = 32; break;
            }
            case ShotType.Крупно:
                pos = Head(a) + (Facing(a) * 0.85f + n * 0.35f).normalized * 1.3f + up * 0.02f;
                look = Head(a) - up * 0.04f; fov = 28; break;
            default: // Удар: наезд на того, кого бьют
            {
                float u = Mathf.Clamp01((float)((t - s.start) / Mathf.Max(0.1f, s.end - s.start)));
                var c = Vector3.Lerp(Chest(b), Chest(a), 0.65f);
                pos = c + n * (2.6f - 0.8f * u) + up * 0.25f;
                look = c; fov = Mathf.Lerp(40, 30, u); break;
            }
        }
        transform.position = pos;
        transform.rotation = Quaternion.LookRotation(look - pos, Vector3.up);
        cam.fieldOfView = fov;
        return true;
    }

    void Apply() { if (director != null) Apply(director.time); }
}
