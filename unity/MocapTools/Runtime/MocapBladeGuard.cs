// Клинки не проходят друг сквозь друга: после анимации каждого кадра оружие в руках героев чуть поворачивается
// вокруг рукояти, если его клинок пересёкся с другим. Длина и направление клинка берутся из самой модели оружия
// (самая длинная сторона её рамки, от рукояти). Рука героя не меняется — только наклон оружия в ладони.
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

[ExecuteAlways]
public class MocapBladeGuard : MonoBehaviour
{
    [Tooltip("Оружие в руках (заполняется само при сборке кат-сцены)")] public List<Transform> weapons = new List<Transform>();
    [Tooltip("Толщина клинка, м")] public float thickness = 0.03f;
    [Tooltip("Сколько градусов можно довернуть за кадр, не больше")] public float maxAngle = 35f;

    readonly Dictionary<Transform, (Vector3 p, Quaternion r)> baseRot = new Dictionary<Transform, (Vector3, Quaternion)>();
    readonly Dictionary<Transform, (Vector3 a, Vector3 b)> bladeLocal = new Dictionary<Transform, (Vector3, Vector3)>();
    public int LastFixes { get; private set; }

    void OnEnable()
    {
        Camera.onPreCull += PreCull;
        RenderPipelineManager.beginContextRendering += Begin;
    }

    void OnDisable()
    {
        Camera.onPreCull -= PreCull;
        RenderPipelineManager.beginContextRendering -= Begin;
        Restore();
    }

    void PreCull(Camera c) => Solve();
    void Begin(ScriptableRenderContext c, List<Camera> cams) => Solve();
    void LateUpdate() => Solve();

    void Restore()
    {
        foreach (var kv in baseRot)
            if (kv.Key != null) { kv.Key.localPosition = kv.Value.p; kv.Key.localRotation = kv.Value.r; }
    }

    (Vector3 a, Vector3 b) Blade(Transform w)
    {
        if (!bladeLocal.TryGetValue(w, out var seg))
        {
            var mf = w.GetComponentsInChildren<MeshFilter>();
            var bounds = new Bounds(Vector3.zero, Vector3.zero);
            bool any = false;
            foreach (var m in mf)
            {
                if (m.sharedMesh == null) continue;
                var bb = m.sharedMesh.bounds;
                for (int i = 0; i < 8; i++)
                {
                    var c = bb.center + Vector3.Scale(bb.extents, new Vector3((i & 1) * 2 - 1, (i & 2) - 1, (i & 4) / 2 - 1));
                    var p = w.InverseTransformPoint(m.transform.TransformPoint(c));
                    if (!any) { bounds = new Bounds(p, Vector3.zero); any = true; } else bounds.Encapsulate(p);
                }
            }
            if (!any) bounds = new Bounds(new Vector3(0, 0, 0.45f), new Vector3(0.05f, 0.05f, 0.9f));
            var s = bounds.size;
            int ax = s.x >= s.y && s.x >= s.z ? 0 : (s.y >= s.z ? 1 : 2);
            Vector3 lo = bounds.center, hi = bounds.center;
            lo[ax] = bounds.min[ax]; hi[ax] = bounds.max[ax];
            // рукоять — у начала координат оружия (так его кладут в ладонь); клинок — от неё к дальнему концу
            seg = lo.sqrMagnitude <= hi.sqrMagnitude ? (lo, hi) : (hi, lo);
            bladeLocal[w] = seg;
        }
        return seg;
    }

    static void Closest(Vector3 p1, Vector3 q1, Vector3 p2, Vector3 q2, out Vector3 c1, out Vector3 c2)
    {
        Vector3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
        float a = Vector3.Dot(d1, d1), e = Vector3.Dot(d2, d2), f = Vector3.Dot(d2, r);
        float s, t;
        float c = Vector3.Dot(d1, r), b = Vector3.Dot(d1, d2), den = a * e - b * b;
        s = den > 1e-8f ? Mathf.Clamp01((b * f - c * e) / den) : 0;
        t = e > 1e-8f ? (b * s + f) / e : 0;
        if (t < 0) { t = 0; s = a > 1e-8f ? Mathf.Clamp01(-c / a) : 0; }
        else if (t > 1) { t = 1; s = a > 1e-8f ? Mathf.Clamp01((b - c) / a) : 0; }
        c1 = p1 + d1 * s; c2 = p2 + d2 * t;
    }

    /// <summary>Развести клинки в текущей позе. Возвращает, сколько пар пришлось развести.</summary>
    public int Solve()
    {
        weapons.RemoveAll(w => w == null);
        foreach (var w in weapons)
            if (!baseRot.ContainsKey(w)) baseRot[w] = (w.localPosition, w.localRotation);
        Restore();
        int fixes = 0;
        for (int iter = 0; iter < 3; iter++)
            for (int i = 0; i < weapons.Count; i++)
                for (int j = i + 1; j < weapons.Count; j++)
                {
                    var wi = weapons[i]; var wj = weapons[j];
                    var si = Blade(wi); var sj = Blade(wj);
                    Vector3 pi = wi.TransformPoint(si.a), qi = wi.TransformPoint(si.b);
                    Vector3 pj = wj.TransformPoint(sj.a), qj = wj.TransformPoint(sj.b);
                    Closest(pi, qi, pj, qj, out var ci, out var cj);
                    var gap = cj - ci;
                    float d = gap.magnitude;
                    if (d >= thickness) continue;
                    var push = d > 1e-5f ? gap / d : Vector3.Cross(qi - pi, qj - pj).normalized;
                    if (push.sqrMagnitude < 0.5f) push = Vector3.up;
                    float need = thickness - d;
                    if (iter == 0) fixes++;
                    // каждый клинок поворачиваем вокруг своей рукояти на половину нужного сдвига в точке встречи
                    Turn(wi, pi, ci, -push * need * 0.5f);
                    Turn(wj, pj, cj, push * need * 0.5f);
                }
        LastFixes = fixes;
        return fixes;
    }

    void Turn(Transform w, Vector3 grip, Vector3 at, Vector3 shift)
    {
        var arm = at - grip;
        if (arm.magnitude < 0.05f) return;
        var to = arm + shift;
        var q = Quaternion.FromToRotation(arm, to);
        q.ToAngleAxis(out float ang, out var axis);
        if (ang > 180) ang -= 360;
        q = Quaternion.AngleAxis(Mathf.Clamp(ang, -maxAngle, maxAngle), axis);
        w.rotation = q * w.rotation;
        w.position = grip + q * (w.position - grip);
    }
}
