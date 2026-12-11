// Мимика героя из мокапа: 52 выражения ARKit с телефона на голове (face_actor_N.json), по времени шкалы.
// Ищет у героя формы лица с такими именами (регистр, «_L/_R», «Left/Right», приставки вида «blendShape1.» —
// неважно) и выставляет их вес каждый кадр — в игре и при прокрутке шкалы в редакторе.
// Глаза — отдельно, костями: LeftEye / RightEye (места Humanoid или по имени) поворачиваются по взгляду актёра,
// моргание — веком-костью (LeftEyelid / RightEyelid), сплющиванием глаза или сменой картинки глаза.
// Кость глаза в покое должна смотреть прямо вперёд, центр кости — в середине глаза.
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Playables;
using UnityEngine.Rendering;

[ExecuteAlways]
public class MocapFace : MonoBehaviour
{
    public PlayableDirector director;
    [Tooltip("face_actor_N.json из выгрузки дубля")] public TextAsset data;
    [Tooltip("Где искать формы лица (пусто — во всём герое)")] public SkinnedMeshRenderer[] targets = new SkinnedMeshRenderer[0];
    [Range(0, 2)] public float strength = 1f;

    public enum Blink { Нет, ВекоКостью, СплющитьГлаз, СменаКартинки }

    [Header("Глаза")]
    public bool eyes = true;
    [Tooltip("Пусто — найдутся сами: места LeftEye/RightEye у Humanoid или кости с такими именами")]
    public Transform leftEye, rightEye;
    [Tooltip("Насколько далеко глаз уходит в сторону, вверх и вниз, градусы")]
    public float lookSide = 30f, lookUp = 20f, lookDown = 25f;
    public Blink blink = Blink.СплющитьГлаз;
    [Tooltip("ВекоКостью: кости век (пусто — LeftEyelid/RightEyelid) и угол закрытия (знак — куда опускается)")]
    public Transform leftLid, rightLid;
    public float lidAngle = 40f;
    [Tooltip("СплющитьГлаз: высота закрытого глаза от обычной")]
    [Range(0, 1)] public float squashClosed = 0.08f;
    [Tooltip("СменаКартинки: что рисует глаз (пусто — первый рисунок внутри кости глаза) и картинки: открыт, полуприкрыт, закрыт")]
    public Renderer leftPicture, rightPicture;
    public Texture[] pictures = new Texture[3];
    [Tooltip("Если левый и правый глаз перепутаны (зависит от того, как стоял телефон)")]
    public bool swapSides;

    // покой глаз — из исходной модели героя (не из текущей позы)
    [SerializeField, HideInInspector] Quaternion restL, restR, restLidL, restLidR;
    [SerializeField, HideInInspector] Vector3 scaleL, scaleR, upL, upR, sideL, sideR, lidSideL, lidSideR;
    [SerializeField, HideInInspector] int squashAxisL = 1, squashAxisR = 1;
    [SerializeField, HideInInspector] bool eyesReady;
    int[] eyeSrc;
    MaterialPropertyBlock mpb;
    public bool EyesFound => eyesReady && (leftEye != null || rightEye != null);

    [System.Serializable] class J { public float fps; public string[] names; public int frames; public float[] values; }

    J d;
    TextAsset loaded;
    readonly List<(SkinnedMeshRenderer r, int shape, int src)> links = new List<(SkinnedMeshRenderer, int, int)>();
    public int Linked => links.Count;

    void OnEnable()
    {
        Camera.onPreCull += PreCull;
        RenderPipelineManager.beginContextRendering += Begin;
    }

    void OnDisable()
    {
        Camera.onPreCull -= PreCull;
        RenderPipelineManager.beginContextRendering -= Begin;
    }

    void PreCull(Camera c) => Apply();
    void Begin(ScriptableRenderContext c, List<Camera> cams) => Apply();
    void LateUpdate() => Apply();

    public static string Key(string n)
    {
        int dot = n.LastIndexOf('.');
        if (dot >= 0) n = n.Substring(dot + 1);
        var s = new System.Text.StringBuilder();
        foreach (var ch in n.ToLowerInvariant()) if (char.IsLetterOrDigit(ch)) s.Append(ch);
        var k = s.ToString();
        if (k.EndsWith("left")) k = k.Substring(0, k.Length - 4) + "l";
        else if (k.EndsWith("right")) k = k.Substring(0, k.Length - 5) + "r";
        if (k.EndsWith("morph")) k = k.Substring(0, k.Length - 5);
        return k;
    }

    public void Link()
    {
        links.Clear();
        loaded = data;
        d = data != null ? JsonUtility.FromJson<J>(data.text) : null;
        if (d?.names == null) return;
        var idx = new Dictionary<string, int>();
        for (int i = 0; i < d.names.Length; i++) idx[Key(d.names[i])] = i;
        string[] en = { "eyeLookOutLeft", "eyeLookInLeft", "eyeLookUpLeft", "eyeLookDownLeft", "eyeBlinkLeft", "eyeSquintLeft", "eyeWideLeft",
                        "eyeLookOutRight", "eyeLookInRight", "eyeLookUpRight", "eyeLookDownRight", "eyeBlinkRight", "eyeSquintRight", "eyeWideRight" };
        eyeSrc = new int[en.Length];
        for (int i = 0; i < en.Length; i++) eyeSrc[i] = idx.TryGetValue(Key(en[i]), out int k) ? k : -1;
        if (!eyesReady) FindEyes();
        var rs = targets != null && targets.Length > 0 ? targets : GetComponentsInChildren<SkinnedMeshRenderer>(true);
        foreach (var r in rs)
        {
            var m = r != null ? r.sharedMesh : null;
            if (m == null) continue;
            for (int s = 0; s < m.blendShapeCount; s++)
                if (idx.TryGetValue(Key(m.GetBlendShapeName(s)), out int src)) links.Add((r, s, src));
        }
    }

    static string Plain(string n)
    {
        var s = new System.Text.StringBuilder();
        foreach (var ch in n.ToLowerInvariant()) if (char.IsLetterOrDigit(ch)) s.Append(ch);
        return s.ToString();
    }

    Transform ByName(params string[] names)
    {
        foreach (var t in GetComponentsInChildren<Transform>(true))
        {
            int c = t.name.LastIndexOf(':');
            var n = Plain(c >= 0 ? t.name.Substring(c + 1) : t.name);
            foreach (var w in names) if (n == w) return t;
        }
        return null;
    }

    /// найти кости глаз и век и запомнить их покой; вызывать в позе модели (в редакторе берётся исходная модель)
    public void FindEyes()
    {
        var an = GetComponent<Animator>();
        if (leftEye == null && an != null && an.isHuman) leftEye = an.GetBoneTransform(HumanBodyBones.LeftEye);
        if (rightEye == null && an != null && an.isHuman) rightEye = an.GetBoneTransform(HumanBodyBones.RightEye);
        if (leftEye == null) leftEye = ByName("lefteye", "eyel", "leye", "eyeleft");
        if (rightEye == null) rightEye = ByName("righteye", "eyer", "reye", "eyeright");
        if (leftLid == null) leftLid = ByName("lefteyelid", "eyelidl", "lidl", "eyelidleft", "lefteyelidupper", "eyeliduppl");
        if (rightLid == null) rightLid = ByName("righteyelid", "eyelidr", "lidr", "eyelidright", "righteyelidupper", "eyeliduppr");
        Rest(leftEye, out restL, out scaleL, out upL, out sideL, out squashAxisL);
        Rest(rightEye, out restR, out scaleR, out upR, out sideR, out squashAxisR);
        Rest(leftLid, out restLidL, out _, out _, out lidSideL, out _);
        Rest(rightLid, out restLidR, out _, out _, out lidSideR, out _);
        if (leftPicture == null && leftEye != null) leftPicture = leftEye.GetComponentInChildren<Renderer>(true);
        if (rightPicture == null && rightEye != null) rightPicture = rightEye.GetComponentInChildren<Renderer>(true);
        eyesReady = true;
    }

    void Rest(Transform b, out Quaternion rot, out Vector3 scale, out Vector3 up, out Vector3 side, out int squash)
    {
        rot = Quaternion.identity; scale = Vector3.one; up = Vector3.up; side = Vector3.right; squash = 1;
        if (b == null || b.parent == null) return;
        Transform src = b, root = transform;
#if UNITY_EDITOR
        // исходная модель (FBX/префаб) — всегда в позе покоя, в отличие от героя на шкале
        var o = UnityEditor.PrefabUtility.GetCorrespondingObjectFromOriginalSource(b);
        if (o != null && o.parent != null) { src = o; root = o.root; }
#endif
        rot = src.localRotation;
        scale = src.localScale;
        var pinv = Quaternion.Inverse(src.parent.rotation);
        up = (pinv * root.up).normalized;                                // вверх героя — в осях родителя глаза
        side = (pinv * Vector3.Cross(root.up, root.forward)).normalized;  // вправо героя
        var upInEye = Quaternion.Inverse(rot) * up;                      // какая ось самого глаза смотрит вверх
        var a = new Vector3(Mathf.Abs(upInEye.x), Mathf.Abs(upInEye.y), Mathf.Abs(upInEye.z));
        squash = a.x > a.y && a.x > a.z ? 0 : (a.y > a.z ? 1 : 2);
    }

    float E(int a, int b, float w, int i)
    {
        int s = eyeSrc[i];
        if (s < 0) return 0f;
        int n = d.names.Length;
        return d.values[a * n + s] * (1 - w) + d.values[b * n + s] * w;
    }

    void ApplyEyes(int a, int b, float w)
    {
        if (!eyes || eyeSrc == null || !eyesReady) return;
        for (int side = 0; side < 2; side++)
        {
            bool left = (side == 0) != swapSides;                 // какой глаз актёра ведёт этот глаз героя
            int o = left ? 0 : 7;
            float outV = E(a, b, w, o), inV = E(a, b, w, o + 1), upV = E(a, b, w, o + 2), downV = E(a, b, w, o + 3);
            float close = Mathf.Clamp01(E(a, b, w, o + 4) + 0.3f * E(a, b, w, o + 5));
            float wide = E(a, b, w, o + 6);
            // плюс — вправо героя: у левого глаза это «к носу», у правого — «наружу»
            float yaw = (side == 0 ? (inV - outV) : (outV - inV)) * lookSide;
            float pitch = downV * lookDown - upV * lookUp;          // вокруг оси «вправо»: плюс — вниз
            var eye = side == 0 ? leftEye : rightEye;
            if (eye != null)
            {
                var up = side == 0 ? upL : upR; var sd = side == 0 ? sideL : sideR;
                eye.localRotation = Quaternion.AngleAxis(yaw, up) * Quaternion.AngleAxis(pitch, sd) * (side == 0 ? restL : restR);
                var sc = side == 0 ? scaleL : scaleR;
                if (blink == Blink.СплющитьГлаз)
                {
                    int ax = side == 0 ? squashAxisL : squashAxisR;
                    sc[ax] *= Mathf.Lerp(1f, squashClosed, close) * (1f + 0.12f * wide * (1 - close));
                }
                eye.localScale = sc;
            }
            var lid = side == 0 ? leftLid : rightLid;
            if (lid != null && blink == Blink.ВекоКостью)
                lid.localRotation = Quaternion.AngleAxis(lidAngle * close, side == 0 ? lidSideL : lidSideR) * (side == 0 ? restLidL : restLidR);
            var pic = side == 0 ? leftPicture : rightPicture;
            if (pic != null && blink == Blink.СменаКартинки && pictures != null && pictures.Length > 0)
            {
                int k = close < 0.33f ? 0 : (close < 0.75f ? 1 : 2);
                k = Mathf.Min(k, pictures.Length - 1);
                while (k > 0 && pictures[k] == null) k--;
                if (pictures[k] == null) continue;
                if (mpb == null) mpb = new MaterialPropertyBlock();
                pic.GetPropertyBlock(mpb);
                var m = pic.sharedMaterial;
                if (m == null || m.HasProperty("_BaseMap")) mpb.SetTexture("_BaseMap", pictures[k]);
                if (m == null || m.HasProperty("_MainTex")) mpb.SetTexture("_MainTex", pictures[k]);
                pic.SetPropertyBlock(mpb);
            }
        }
    }

    public void Apply(double t)
    {
        if (d == null || loaded != data) Link();
        if (d == null || d.frames < 1) return;
        int n = d.names.Length;
        double f = t * d.fps;
        int a = Mathf.Clamp((int)System.Math.Floor(f), 0, d.frames - 1), b = Mathf.Min(a + 1, d.frames - 1);
        float w = Mathf.Clamp01((float)(f - a));
        foreach (var (r, s, src) in links)
        {
            float v = d.values[a * n + src] * (1 - w) + d.values[b * n + src] * w;
            r.SetBlendShapeWeight(s, Mathf.Clamp(v * strength, 0, 1.5f) * 100f);
        }
        ApplyEyes(a, b, w);
    }

    void Apply() { if (director != null) Apply(director.time); }
}
