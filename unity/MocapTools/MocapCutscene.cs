// Кат-сцена из мокапа одной кнопкой: Tools → Мокап → Собрать кат-сцену.
// Выбираете папку дубля (где actor_0_humanoid.fbx, actor_1_humanoid.fbx, props.fbx, take_audio.wav) и героев
// (любые модели с Humanoid-аватаром). Инструмент создаёт объект сцены с PlayableDirector и шкалу Timeline:
// по дорожке на каждого героя с его движением, дорожку предметов (оружие кладётся дочерним к Prop_N) и звук.
// Все стоят на своих местах относительно друг друга, как в съёмке. Дальше — только камеры.
// Нужен пакет Timeline (com.unity.timeline). Без него инструмент просто подскажет, что его поставить.
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
#if MOCAP_TIMELINE
using UnityEngine.Playables;
using UnityEngine.Timeline;
#endif

public class MocapCutscene : EditorWindow
{
    [System.Serializable]
    class Slot { public string fbx; public GameObject hero; }

    DefaultAsset folder;
    List<Slot> slots = new List<Slot>();
    GameObject weapon;
    GameObject testHead;
    bool autoCameras = true;
    Vector2 scroll;
    string status = "";

    [MenuItem("Tools/Мокап/Собрать кат-сцену")]
    static void Open() => GetWindow<MocapCutscene>("Кат-сцена из мокапа");

    void OnGUI()
    {
#if !MOCAP_TIMELINE
        EditorGUILayout.HelpBox("Нужен пакет Timeline: Window → Package Manager → Unity Registry → Timeline → Install " +
                                "(он встроен в редактор, скачивать ничего не надо).", MessageType.Warning);
        return;
#else
        EditorGUI.BeginChangeCheck();
        folder = (DefaultAsset)EditorGUILayout.ObjectField("Папка дубля", folder, typeof(DefaultAsset), false);
        if (EditorGUI.EndChangeCheck()) Scan();
        if (folder == null) { EditorGUILayout.HelpBox("Перетащите сюда папку из Assets, куда положили выгрузку дубля (multi_actor/unity).", MessageType.Info); return; }
        scroll = EditorGUILayout.BeginScrollView(scroll);
        for (int i = 0; i < slots.Count; i++)
            slots[i].hero = (GameObject)EditorGUILayout.ObjectField($"Актёр {i + 1} → герой", slots[i].hero, typeof(GameObject), false);
        if (File.Exists(Path.Combine(FolderPath(), "props.fbx")))
            weapon = (GameObject)EditorGUILayout.ObjectField("Оружие в руку (Prop)", weapon, typeof(GameObject), false);
        if (Directory.GetFiles(FolderPath(), "face_actor_*.json").Length > 0)
            testHead = (GameObject)EditorGUILayout.ObjectField(new GUIContent("Пробная голова",
                "Пока у героев нет мимики: голова с 52 выражениями (FaceCapHead.fbx) ставится на голову героя"),
                testHead, typeof(GameObject), false);
        if (File.Exists(Path.Combine(FolderPath(), "shots.json")))
            autoCameras = EditorGUILayout.Toggle("Камера по планам", autoCameras);
        EditorGUILayout.EndScrollView();
        GUI.enabled = slots.Count > 0;
        if (GUILayout.Button("Собрать кат-сцену", GUILayout.Height(32)))
        {
            var go = Build(FolderPath(), slots.Select(s => s.hero).ToArray(), weapon, autoCameras, testHead);
            status = go != null ? "Готово: " + go.name : "Не получилось — см. консоль";
            if (go != null) { Selection.activeGameObject = go; EditorGUIUtility.PingObject(go); }
        }
        GUI.enabled = true;
        if (status != "") EditorGUILayout.HelpBox(status, MessageType.None);
#endif
    }

    string FolderPath() => AssetDatabase.GetAssetPath(folder);

    void Scan()
    {
        slots.Clear();
        if (folder == null) return;
        foreach (var f in Directory.GetFiles(FolderPath(), "actor_*_humanoid.fbx").OrderBy(p => p))
            slots.Add(new Slot { fbx = f.Replace('\\', '/') });
    }

#if MOCAP_TIMELINE
    // весь дубль — самый длинный клип файла (остальные — игровые куски из нарезки)
    static AnimationClip ClipOf(string path) =>
        AssetDatabase.LoadAllAssetsAtPath(path).OfType<AnimationClip>().Where(c => !c.name.StartsWith("__preview__"))
            .OrderByDescending(c => c.length).FirstOrDefault();

    [System.Serializable] class JHit { public int frame; public float time; public int attacker; public int victim; public string by; public string part; public float speed; }
    [System.Serializable] class JHits { public float fps; public JHit[] hits; }
    [System.Serializable] class JShot { public float start; public float end; public string type; public int subject; public int other; }
    [System.Serializable] class JShots { public float fps; public JShot[] shots; }

    [System.Serializable] class PresJ { public float fps; public PresA[] actors; }
    [System.Serializable] class PresA { public float[] runs; }

    // presence.json: когда каждый актёр на самом деле в кадре; вне этого герой выключен (дорожка «в кадре»)
    static int AddPresence(string folder, PlayableDirector director, TimelineAsset timeline, List<GameObject> heroes, double length)
    {
        string p = Path.Combine(folder, "presence.json");
        if (!File.Exists(p)) return 0;
        var j = JsonUtility.FromJson<PresJ>(File.ReadAllText(p));
        int n = 0;
        for (int i = 0; i < heroes.Count && j.actors != null && i < j.actors.Length; i++)
        {
            var r = j.actors[i].runs;
            if (r == null || r.Length < 2) continue;
            bool whole = r.Length == 2 && r[0] <= 0.05 && r[1] >= length - 0.1;
            if (whole) continue;
            var tr = timeline.CreateTrack<ActivationTrack>(null, $"Актёр {i + 1}: в кадре");
            tr.postPlaybackState = ActivationTrack.PostPlaybackState.LeaveAsIs;
            for (int k = 0; k + 1 < r.Length; k += 2)
            {
                var c = tr.CreateDefaultClip();
                c.start = r[k];
                c.duration = System.Math.Max(1.0 / System.Math.Max(1, j.fps), r[k + 1] - r[k]);
                c.displayName = "в кадре";
            }
            director.SetGenericBinding(tr, heroes[i]);
            n++;
        }
        return n;
    }

    // мимика: face_actor_N.json -> MocapFace на героя N (если у героя есть формы лица или дана пробная голова)
    static int AddFaces(string folder, GameObject root, PlayableDirector director, GameObject testHead)
    {
        var heroes = root.GetComponentsInChildren<Animator>().Where(a => a.isHuman).ToArray();
        int n = 0;
        foreach (var p in Directory.GetFiles(folder, "face_actor_*.json"))
        {
            string path = p.Replace('\\', '/');
            if (!int.TryParse(Path.GetFileNameWithoutExtension(path).Substring("face_actor_".Length), out int a) || a >= heroes.Length) continue;
            var hero = heroes[a];
            var json = AssetDatabase.LoadAssetAtPath<TextAsset>(path);
            if (json == null) continue;
            if (testHead != null)
            {
                var head = hero.GetBoneTransform(HumanBodyBones.Head);
                if (head != null)
                {
                    var h = (GameObject)PrefabUtility.InstantiatePrefab(testHead, head);
                    if (h == null) h = Object.Instantiate(testHead, head);
                    h.name = "Пробная голова";
                    // ставим в позе первого кадра: низ шеи — у основания головы героя, лицом туда, куда смотрит грудь
                    director.time = 0; director.Evaluate();
                    var r = hero.GetBoneTransform(HumanBodyBones.RightUpperArm).position - hero.GetBoneTransform(HumanBodyBones.LeftUpperArm).position;
                    r.y = 0;
                    var fwd = r.sqrMagnitude > 1e-6f ? Vector3.Cross(r, Vector3.up).normalized : hero.transform.forward;
                    h.transform.rotation = Quaternion.LookRotation(fwd, Vector3.up);
                    h.transform.position = head.position - Vector3.up * 0.08f;
                }
            }
            var mf = hero.gameObject.AddComponent<MocapFace>();
            mf.director = director;
            mf.data = json;
            mf.Link();
            if (mf.Linked == 0 && !mf.EyesFound)
                Debug.LogWarning($"Актёр {a + 1}: у героя «{hero.name}» нет ни форм лица с именами ARKit, ни костей глаз " +
                                 "(LeftEye/RightEye) — мимика ждёт, пока они появятся (или укажите пробную голову)");
            else if (!mf.EyesFound)
                Debug.Log($"Актёр {a + 1}: костей глаз нет — глаза не двигаются (нужны LeftEye/RightEye)");
            n++;
        }
        return n;
    }

    // метки «Удар» на шкале: реакцию (звук, искры, отлёт) вешают на SignalReceiver объекта кат-сцены
    static int AddHits(string folder, GameObject root, TimelineAsset timeline)
    {
        string path = folder + "/hits.json";
        if (!File.Exists(path)) return 0;
        var data = JsonUtility.FromJson<JHits>(File.ReadAllText(path));
        if (data?.hits == null || data.hits.Length == 0) return 0;
        string sigPath = folder + "/Удар.signal";
        var sig = AssetDatabase.LoadAssetAtPath<SignalAsset>(sigPath);
        if (sig == null) { sig = ScriptableObject.CreateInstance<SignalAsset>(); AssetDatabase.CreateAsset(sig, sigPath); }
        timeline.CreateMarkerTrack();
        foreach (var h in data.hits)
        {
            var m = timeline.markerTrack.CreateMarker<SignalEmitter>(h.time);
            m.asset = sig;
            m.name = $"Удар: актёр {h.attacker + 1} → актёр {h.victim + 1}, {h.by} в {h.part} ({h.speed:F1} м/с)";
            m.retroactive = false; m.emitOnce = false;
        }
        if (root.GetComponent<SignalReceiver>() == null) root.AddComponent<SignalReceiver>();
        return data.hits.Length;
    }

    static int AddCamera(string folder, GameObject root, PlayableDirector director)
    {
        string path = folder + "/shots.json";
        if (!File.Exists(path)) return 0;
        var data = JsonUtility.FromJson<JShots>(File.ReadAllText(path));
        if (data?.shots == null || data.shots.Length == 0) return 0;
        var go = new GameObject("Камера кат-сцены");
        go.transform.SetParent(root.transform, false);
        var cam = go.AddComponent<Camera>();
        cam.nearClipPlane = 0.05f;
        var sc = go.AddComponent<MocapShotCamera>();
        sc.director = director;
        sc.actors = root.GetComponentsInChildren<Animator>().Where(a => a.isHuman).ToArray();
        foreach (var s in data.shots)
            sc.shots.Add(new MocapShotCamera.Shot
            {
                start = s.start, end = s.end, subject = s.subject, other = s.other,
                type = s.type switch
                {
                    "wide" => MocapShotCamera.ShotType.Общий, "two" => MocapShotCamera.ShotType.Двое,
                    "medium" => MocapShotCamera.ShotType.Средний, "ots" => MocapShotCamera.ShotType.ЧерезПлечо,
                    "close" => MocapShotCamera.ShotType.Крупно, _ => MocapShotCamera.ShotType.Удар,
                },
            });
        FixAxes(sc, folder);
        return data.shots.Length;
    }

    // на каждый план — своя неподвижная линия между героями (среднее за план), чтобы камера не кружила
    static void FixAxes(MocapShotCamera sc, string folder)
    {
        var actors = Directory.GetFiles(folder, "actor_*_humanoid.fbx").Select(p => p.Replace('\\', '/')).OrderBy(p => p).ToArray();
        if (actors.Length == 0) return;
        var tmp = new List<GameObject>();
        try
        {
            var skel = actors.Select(a => { var g = Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(a)); tmp.Add(g); return g; }).ToArray();
            var clips = actors.Select(ClipOf).ToArray();
            AnimationMode.StartAnimationMode();
            foreach (var s in sc.shots)
            {
                var sum = Vector3.zero;
                for (int k = 0; k < 5; k++)
                {
                    float t = Mathf.Lerp(s.start, s.end, (k + 0.5f) / 5);
                    AnimationMode.BeginSampling();
                    for (int a = 0; a < skel.Length; a++) AnimationMode.SampleAnimationClip(skel[a], clips[a], Mathf.Min(t, clips[a].length));
                    AnimationMode.EndSampling();
                    Vector3 Hip(int i) => skel[i].GetComponent<Animator>().GetBoneTransform(HumanBodyBones.Hips).position;
                    Vector3 d;
                    if (skel.Length > 1) d = Hip(1) - Hip(0);
                    else
                    {
                        var an = skel[0].GetComponent<Animator>();
                        var r = an.GetBoneTransform(HumanBodyBones.RightUpperArm).position - an.GetBoneTransform(HumanBodyBones.LeftUpperArm).position;
                        d = -r;  // у одиночного — вдоль плеч справа налево: камера спереди
                    }
                    d.y = 0;
                    if (d.sqrMagnitude > 1e-6f) sum += d.normalized;
                }
                s.axis = sum.sqrMagnitude > 1e-6f ? sum.normalized : Vector3.zero;
            }
            AnimationMode.StopAnimationMode();
        }
        finally { foreach (var g in tmp) Object.DestroyImmediate(g); }
    }

    struct Grip { public int actor; public HumanBodyBones bone; public Vector3 pos; public Quaternion rot; }

    /// <summary>Чей и какой рукой держится каждый предмет (больше половины времени ближе 25 см к ладони),
    /// и как он лежит в ладони — по самому мокапу.</summary>
    static Dictionary<string, Grip> FindGrips(string[] actors, string propsPath, AnimationClip pclip)
    {
        var res = new Dictionary<string, Grip>();
        var tmp = new List<GameObject>();
        try
        {
            var skel = actors.Select(a => { var g = Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(a)); tmp.Add(g); return g; }).ToArray();
            var clips = actors.Select(ClipOf).ToArray();
            var pr = Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(propsPath)); tmp.Add(pr);
            var items = pr.GetComponentsInChildren<Transform>().Where(t => t.name.StartsWith("Prop_")).ToArray();
            var bones = new[] { HumanBodyBones.RightHand, HumanBodyBones.LeftHand };
            var votes = items.ToDictionary(t => t.name, t => new Dictionary<(int, int), List<(Vector3, Quaternion)>>());
            const int N = 60;
            AnimationMode.StartAnimationMode();
            for (int s = 0; s < N; s++)
            {
                float t = pclip.length * (s + 0.5f) / N;
                AnimationMode.BeginSampling();
                for (int a = 0; a < skel.Length; a++) AnimationMode.SampleAnimationClip(skel[a], clips[a], t);
                AnimationMode.SampleAnimationClip(pr, pclip, t);
                AnimationMode.EndSampling();
                foreach (var it in items)
                {
                    float best = 0.25f; (int, int) who = (-1, -1); Transform hb = null;
                    for (int a = 0; a < skel.Length; a++)
                        for (int b = 0; b < 2; b++)
                        {
                            var h = skel[a].GetComponent<Animator>().GetBoneTransform(bones[b]);
                            if (h == null) continue;
                            float d = Vector3.Distance(h.position, it.position);
                            if (d < best) { best = d; who = (a, b); hb = h; }
                        }
                    if (hb == null) continue;
                    if (!votes[it.name].TryGetValue(who, out var l)) votes[it.name][who] = l = new List<(Vector3, Quaternion)>();
                    l.Add((hb.InverseTransformPoint(it.position) * hb.lossyScale.x, Quaternion.Inverse(hb.rotation) * it.rotation));
                }
            }
            AnimationMode.StopAnimationMode();
            foreach (var kv in votes)
            {
                if (kv.Value.Count == 0) continue;
                var top = kv.Value.OrderByDescending(x => x.Value.Count).First();
                if (top.Value.Count < N / 2) continue;
                var pos = top.Value.Aggregate(Vector3.zero, (acc, x) => acc + x.Item1) / top.Value.Count;
                var q0 = top.Value[0].Item2; var sum = Vector4.zero;
                foreach (var (_, q) in top.Value)
                {
                    var qq = Quaternion.Dot(q, q0) < 0 ? new Quaternion(-q.x, -q.y, -q.z, -q.w) : q;
                    sum += new Vector4(qq.x, qq.y, qq.z, qq.w);
                }
                sum.Normalize();
                res[kv.Key] = new Grip { actor = top.Key.Item1, bone = bones[top.Key.Item2], pos = pos,
                                         rot = new Quaternion(sum.x, sum.y, sum.z, sum.w) };
                Debug.Log($"{kv.Key}: в руке актёра {top.Key.Item1 + 1} ({(top.Key.Item2 == 0 ? "правая" : "левая")}), " +
                          $"{100 * top.Value.Count / N}% времени");
            }
        }
        finally { foreach (var g in tmp) Object.DestroyImmediate(g); }
        return res;
    }

    /// <summary>Собрать сцену. heroes[i] — модель для actor_i (null — взять сам скелет мокапа).</summary>
    public static GameObject Build(string takeFolder, GameObject[] heroes, GameObject weapon, bool cameras = true,
                                   GameObject testHead = null)
    {
        takeFolder = takeFolder.Replace('\\', '/').TrimEnd('/');
        var actors = Directory.GetFiles(takeFolder, "actor_*_humanoid.fbx").Select(p => p.Replace('\\', '/')).OrderBy(p => p).ToArray();
        if (actors.Length == 0) { Debug.LogError("В папке нет actor_*_humanoid.fbx: " + takeFolder); return null; }
        string take = Path.GetFileName(Path.GetDirectoryName(takeFolder + "/")) ;
        if (take == "unity") take = Path.GetFileName(Path.GetDirectoryName(Path.GetDirectoryName(takeFolder + "/")));
        var root = new GameObject("Cutscene_" + take);
        Undo.RegisterCreatedObjectUndo(root, "Mocap cutscene");
        var director = root.AddComponent<PlayableDirector>();
        var timeline = ScriptableObject.CreateInstance<TimelineAsset>();
        string tlPath = AssetDatabase.GenerateUniqueAssetPath(takeFolder + "/" + take + "_cutscene.playable");
        AssetDatabase.CreateAsset(timeline, tlPath);
        director.playableAsset = timeline;
        director.extrapolationMode = DirectorWrapMode.Hold;
        double length = 0;
        var heroObjs = new List<GameObject>();

        for (int i = 0; i < actors.Length; i++)
        {
            var clip = ClipOf(actors[i]);
            var src = (heroes != null && i < heroes.Length && heroes[i] != null) ? heroes[i] : AssetDatabase.LoadAssetAtPath<GameObject>(actors[i]);
            var hero = (GameObject)PrefabUtility.InstantiatePrefab(src, root.transform);
            hero.name = $"Актёр {i + 1} ({src.name})";
            hero.transform.localPosition = Vector3.zero; hero.transform.localRotation = Quaternion.identity;
            var anim = hero.GetComponent<Animator>();
            if (anim == null) anim = hero.AddComponent<Animator>();   // «??» с объектами Unity не работает
            anim.applyRootMotion = true;
            anim.cullingMode = AnimatorCullingMode.AlwaysAnimate;
            var track = timeline.CreateTrack<AnimationTrack>(null, $"Актёр {i + 1}");
            track.trackOffset = TrackOffset.ApplySceneOffsets;     // мокап уже в общей сцене — ничего не сдвигать
            var tc = track.CreateClip(clip);
            tc.displayName = Path.GetFileNameWithoutExtension(actors[i]);
            var pa = (AnimationPlayableAsset)tc.asset;
            pa.removeStartOffset = false;                           // стартовая точка из съёмки, не в ноль
            director.SetGenericBinding(track, anim);
            length = System.Math.Max(length, tc.end);
            heroObjs.Add(hero);
        }
        int nHidden = AddPresence(takeFolder, director, timeline, heroObjs, length);

        string propsPath = takeFolder + "/props.fbx";
        if (File.Exists(propsPath))
        {
            var pclip = ClipOf(propsPath);
            var props = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(propsPath), root.transform);
            props.name = "Предметы";
            var anim = props.GetComponent<Animator>();
            if (anim == null) anim = props.AddComponent<Animator>();
            var track = timeline.CreateTrack<AnimationTrack>(null, "Предметы");
            track.trackOffset = TrackOffset.ApplySceneOffsets;
            var tc = track.CreateClip(pclip);
            ((AnimationPlayableAsset)tc.asset).removeStartOffset = false;
            director.SetGenericBinding(track, anim);
            if (weapon != null)
            {
                var held = new List<Transform>();
                var heroAnims = root.GetComponentsInChildren<Animator>().Where(a => a.isHuman).ToArray();
                var grips = FindGrips(actors, propsPath, pclip);
                foreach (var p in props.GetComponentsInChildren<Transform>().Where(t => t.name.StartsWith("Prop_")))
                {
                    // предмет в руке — кладём в руку героя (у героя другие руки, чем у актёра; так оружие не «отстаёт»
                    // от ладони), лежащий — оставляем на месте из съёмки
                    Transform parent = p;
                    Vector3 lp = Vector3.zero; Quaternion lr = Quaternion.identity;
                    if (grips.TryGetValue(p.name, out var g) && g.actor < heroAnims.Length)
                    {
                        var hand = heroAnims[g.actor].GetBoneTransform(g.bone);
                        if (hand != null) { parent = hand; lp = g.pos; lr = g.rot; }
                    }
                    var w = (GameObject)PrefabUtility.InstantiatePrefab(weapon, parent);
                    if (w == null) w = Object.Instantiate(weapon, parent);
                    w.name = weapon.name + "_" + p.name;
                    w.transform.localPosition = lp; w.transform.localRotation = lr;
                    if (parent != p) held.Add(w.transform);
                }
                if (held.Count >= 2)
                {
                    var guard = root.AddComponent<MocapBladeGuard>();
                    guard.weapons = held;
                }
            }
            length = System.Math.Max(length, tc.end);
        }

        string wav = takeFolder + "/take_audio.wav";
        var audio = AssetDatabase.LoadAssetAtPath<AudioClip>(wav);
        if (audio != null)
        {
            var src = root.AddComponent<AudioSource>();
            src.playOnAwake = false;
            var track = timeline.CreateTrack<AudioTrack>(null, "Звук дубля");
            var tc = track.CreateClip(audio);
            tc.start = 0;
            director.SetGenericBinding(track, src);
        }
        int nFaces = AddFaces(takeFolder, root, director, testHead);
        int nHits = AddHits(takeFolder, root, timeline);
        int nShots = cameras ? AddCamera(takeFolder, root, director) : 0;
        timeline.durationMode = TimelineAsset.DurationMode.BasedOnClips;
        EditorUtility.SetDirty(timeline);
        AssetDatabase.SaveAssets();
        Debug.Log($"Кат-сцена «{root.name}»: актёров {actors.Length} (входят/выходят: {nHidden}), предметы {(File.Exists(propsPath) ? "да" : "нет")}, " +
                  $"звук {(audio != null ? "да" : "нет")}, лица {nFaces}, удары {nHits}, планы камеры {nShots}, длина {length:F1} с, шкала {tlPath}");
        return root;
    }
#endif
}
